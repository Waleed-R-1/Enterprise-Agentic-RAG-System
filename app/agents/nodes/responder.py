
import re

import logfire

from app.agents.state import AgentState
from app.gateway.cilent import get_langchain_llm, invoke_with_cache_policy
from app.diagnostics import log_backend_failure

llm = get_langchain_llm(feature="responder", max_tokens=500)
_DETAILED_REQUEST = re.compile(
    r"\b(detailed|in[- ]depth|long explanation|complete tutorial|full tutorial|"
    r"comprehensive|step[- ]by[- ]step|detailed notes|full guide)\b",
    re.IGNORECASE,
)
_SIMPLE_QUESTION = re.compile(r"^\s*(what is|who is|define|what does .+ mean)\b", re.IGNORECASE)
_COMPLEX_QUESTION = re.compile(
    r"\b(compare|comparison|architecture|design|troubleshoot|trade[- ]offs|"
    r"pros and cons|multiple|analy[sz]e|debug|migration plan)\b",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"[.!?](?:[\"')\]]*)?(?=\s|$)")
_OUT_OF_SCOPE_ANSWER = (
    "I don't have verified information about that topic. My focus is Kubernetes, "
    "Intel hardware, and enterprise networking."
)
_NO_EVIDENCE_ANSWER = (
    "I couldn't find enough supporting information in the knowledge base to answer "
    "that reliably. Try a more specific question about Kubernetes, Intel hardware, "
    "or enterprise networking."
)


def _response_token_budget(user_message: str) -> int:
    if _DETAILED_REQUEST.search(user_message):
        return 1800
    if len(user_message.split()) <= 12 and _SIMPLE_QUESTION.search(user_message):
        return 180
    if _COMPLEX_QUESTION.search(user_message):
        return 500
    return 350


def _response_text(response) -> str:
    content = response.content
    finish_reason = response.response_metadata.get("finish_reason")
    if finish_reason not in ("length", "max_tokens"):
        return content

    sentence_ends = list(_SENTENCE_END.finditer(content))
    if sentence_ends:
        logfire.warning("Response reached token limit; returning complete sentences only.")
        return content[: sentence_ends[-1].end()].rstrip()

    raise RuntimeError("Response reached token limit before completing a sentence")


def generate_node(state: AgentState):

    query = state["current_query"]
    if query == "OUT_OF_SCOPE":
        logfire.info("Returning out-of-scope response without retrieval")
        return {
            "final_answer": _OUT_OF_SCOPE_ANSWER,
            "status": "out_of_scope",
            "plan": state["plan"] + ["Retrieval: Skipped"],
            "messages": [{"role": "assistant", "content": _OUT_OF_SCOPE_ANSWER}],
        }

    history_str = ""

    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    user_msg = state["messages"][-1]["content"] if state["messages"] else ""
    if query != "CONVERSATIONAL" and not state.get("documents"):
        logfire.info("No supporting documents found; returning safe no-evidence response")
        return {
            "final_answer": _NO_EVIDENCE_ANSWER,
            "status": "no_evidence",
            "plan": state["plan"] + ["No supporting context found"],
            "messages": [{"role": "assistant", "content": _NO_EVIDENCE_ANSWER}],
        }

    token_budget = _response_token_budget(user_msg)
    response_policy = """
    Response policy:
    - Answer only what the user asked, in simple, direct language.
    - For simple questions, use 3-5 sentences.
    - For technical explanations, target about 5-10 lines.
    - For complex questions, keep the default response to at most 10-15 lines.
    - Do not add unnecessary sections, tables, examples, or related topics.
    - Include an example only when it materially improves understanding.
    - Avoid repeating information, and end with a complete sentence.
    - Follow an explicit request for detailed notes, a full tutorial, or a long explanation.
    """

    if query == "CONVERSATIONAL":

        logfire.info("Generating conversational response using memory.")

        prompt = f"""
        {response_policy}

        You are a friendly and helpful Enterprise AI Assistant.

        Answer the user's latest message using the conversation history.

        CONVERSATION HISTORY:
        {history_str}

        LATEST MESSAGE:
        "{user_msg}"
        """

    else:

        logfire.info("Generating technical RAG response.")

        max_context_chars = 25000
        full_context = ""

        for doc in state["documents"]:
            if len(full_context) + len(doc) < max_context_chars:
                full_context += doc + "\n\n"
            else:
                logfire.warning("Context truncated.")
                break

        prompt = f"""
        {response_policy}

        You are a Senior Technical Architect.

        Answer the question using the technical context provided.

        TECHNICAL CONTEXT:
        {full_context}

        CONVERSATION HISTORY:
        {history_str}

        USER QUESTION:
        "{user_msg}"
        """

    # LLM Synthesis
    
    with logfire.span("LLM Synthesis"):
        try:
            response = invoke_with_cache_policy(
                llm.bind(max_tokens=token_budget),
                prompt,
                "responder",
            )
            content = _response_text(response)

            logfire.info("Response generated through LiteLLM.")

            return {
                "final_answer": content,
                "status": "Response generated.",
                "plan": state["plan"] + ["LLM Response Generated"],
                "messages": [
                    {"role": "assistant", "content": content}
                ]
            }

        except Exception as exc:
            log_backend_failure("responder", exc)
            raise
