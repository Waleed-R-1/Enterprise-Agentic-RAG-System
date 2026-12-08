from app.agents.state import AgentState
import logfire


from app.gateway.cilent import get_langchain_llm, invoke_with_cache_policy
from app.diagnostics import log_backend_failure

llm = get_langchain_llm(feature="planner", max_tokens=128)


def planner_node(state:AgentState):
    """
    The Planner Determines if a search is needed based on the Entire conversation. 
    """

    history=""
    for msg in state["messages"][:-1]:
        role="User" if msg["role"]=="user" else "Assistant"
        history+=f"{role}:{msg['content']}\n"

    user_message=state["messages"][-1]["content"] if state["messages"] else ""

    prompt=f"""
    You are an intelligent Assistant Planner.
    Analyze the conversation history and the latest user message.
    
    CONVERSATION HISTORY
    {history}
     
     
     LATEST MESSAGE:
     "{user_message}"
     Task:
    1. If the latest message is a greeting (hi, hello) or a question that can be answered using ONLY the conversation history above (e.g., "what is my name"), respond with 'CONVERSATIONAL'.
     2. If the request is outside Kubernetes, Intel hardware, and enterprise networking, respond with 'OUT_OF_SCOPE'. Docker-only questions are out of scope unless the user specifically asks about Kubernetes.
     3. If an in-scope technical question requires fresh documentation, output a refined search query.
    
     Output ONLY 'CONVERSATIONAL', 'OUT_OF_SCOPE', or the refined search query.
"""    


    try:
        with logfire.span("Planner Decision", stage="planner"):
            decision=invoke_with_cache_policy(llm, prompt, "planner").content.strip()
            if not decision:
                decision = user_message.strip()
                logfire.warning(
                    "Planner returned an empty search query; using the original user question."
                )
            decision_type = (
                "technical_search"
                if decision not in ("CONVERSATIONAL", "OUT_OF_SCOPE")
                else decision.casefold()
            )
            logfire.info("Planner decision completed", decision_type=decision_type)
    except Exception as exc:
        log_backend_failure("planner", exc)
        raise


    if decision=="CONVERSATIONAL":
        return{
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"]
        }
    if decision == "OUT_OF_SCOPE":
        return {
            "current_query": "OUT_OF_SCOPE",
            "status": "Question is outside the assistant's supported topics.",
            "plan": ["Intent: Out of scope", "Retrieval: Skipped"],
        }
    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"]
    }