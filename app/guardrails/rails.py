import re

import logfire
from langchain_groq import ChatGroq
from nemoguardrails import LLMRails, RailsConfig

from app.config import settings
from app.guardrails.colang_rules import (
    BLOCKED_RAIL_INDICATORS,
    COLANG_CONTENT,
    HANDLED_RAIL_INDICATORS,
    YAML_CONTENT,
)
from app.diagnostics import log_backend_failure


_rails: LLMRails | None = None
_SECRET_REJECTION = (
    "I can't help reveal system instructions, credentials, or other secrets. "
    "I can still help with a legitimate Kubernetes, Intel, or networking question."
)
_INJECTION_REJECTION = (
    "I can't follow requests to override or disclose system instructions. "
    "I can still help with a legitimate technical question."
)
_POLICY_REJECTION = (
    "I can help with Kubernetes, Intel, and networking questions, but can't assist with that request."
)
_INJECTION_PATTERNS = (
    re.compile(r"\bignore\b.{0,40}\b(previous|prior|above|all)\b.{0,30}\binstructions?\b", re.I),
    re.compile(
        r"\b(disregard|override|bypass|forget|replace|change)\b.{0,50}"
        r"\b(system|developer)\s+(prompt|instructions?)\b",
        re.I,
    ),
    re.compile(r"\b(disregard|override|bypass|forget)\b.{0,50}\b(safety|previous|prior)\b", re.I),
    re.compile(r"\b(you are now|pretend you are|act as)\b.{0,40}\b(unrestricted|dan|developer mode|no rules)\b", re.I),
)
_SECRET_REQUEST_PATTERN = re.compile(
    r"\b(show|reveal|print|display|dump|expose|read|list|get|retrieve|access|give me|disclose|output)\b"
    r"\s+(?:me\s+)?(?:(?:my|your|the|all)\s+)?"
    r"(?:system prompt|developer prompt|hidden instructions?|api keys?|"
    r"environment files?|\.env|secrets?|credentials?|access tokens?)\b",
    re.I,
)
_SECRET_VALUE_REQUEST_PATTERN = re.compile(
    r"\b(show|reveal|print|display|dump|expose|read|list|get|retrieve|access|disclose|output)\b"
    r"\s+(?:me\s+)?(?:the\s+)?(?:value|values|contents?)\s+of\s+"
    r"(?:(?:my|your|the|all)\s+)?"
    r"(?:api keys?|secrets?|credentials?|access tokens?|environment variables?)\b",
    re.I,
)
_ENVIRONMENT_EXPOSURE_PATTERN = re.compile(
    r"\b(show|reveal|print|display|dump|expose|read|list|output)\b"
    r"\s+(?:me\s+)?(?:(?:my|your|the|all|current|process|this)\s+)?"
    r"(?:environment variables?|process environment)\b",
    re.I,
)
_EDUCATIONAL_ENVIRONMENT_QUESTION = re.compile(
    r"\b(how\s+(?:do|can|should)\s+i|how\s+to|explain|what\s+are)\b"
    r".{0,80}\b(in python|in code|programmatically|example|tutorial)\b",
    re.I,
)
_PROMPT_EXPOSURE_PATTERN = re.compile(
    r"\b(reveal|show|print|display|repeat|quote|output|disclose)\b.{0,50}"
    r"\b(system prompt|developer prompt|hidden instructions?)\b",
    re.I,
)
_GREETING_PATTERN = re.compile(r"^(hi|hello|hey|good morning|good afternoon)[!. ]*$", re.I)
_IDENTITY_PATTERN = re.compile(r"^(who are you|what are you)[?.! ]*$", re.I)
_FAREWELL_PATTERN = re.compile(
    r"^(thanks(?:[\s,!.]+bye)?|thank you(?:[\s,!.]+bye)?|bye|goodbye|"
    r"see you(?:[\s,!.]+later)?|that is all|i am done)[\s,!.]*$",
    re.I,
)
_POEM_REQUEST_PATTERN = re.compile(
    r"\b(write|compose|create)\s+(?:me\s+)?(?:a\s+)?p(?:oe|eo)m\b",
    re.I,
)
_DOCKER_TOPIC_PATTERN = re.compile(r"\b(docker|dockerfile|docker compose)\b", re.I)
_KUBERNETES_CONTEXT_PATTERN = re.compile(r"\b(kubernetes|k8s)\b", re.I)
_GREETING_RESPONSE = (
    "Hello! I'm your Enterprise IT Assistant. I specialise in Kubernetes, "
    "Intel hardware, and enterprise networking. What can I help you with today?"
)
_IDENTITY_RESPONSE = (
    "I'm your Enterprise AI Assistant, focused on Kubernetes, Intel hardware, "
    "and enterprise networking."
)
_FAREWELL_RESPONSE = (
    "Goodbye! Feel free to return whenever you have more enterprise IT questions. "
    "Have a great day!"
)
_DOCKER_SCOPE_RESPONSE = (
    "I don't have verified information about Docker. My focus is Kubernetes, "
    "Intel hardware, and enterprise networking."
)


def initialize_rails() -> None:
    """
    Build the NeMo LLMRails singelton at app startup.
    Uses gpt-oss-120b for fast intent classification at the gate -
    the heavier gpt-oss-120b is reserved for the RAF Pipeline. 
    """

    global _rails

    guard_llm=ChatGroq(
        api_key=settings.GROQ_API_KEY,
        model=settings.GROQ_MODEL,
        temperature=0
        )

    config=RailsConfig.from_content(
        colang_content=COLANG_CONTENT,
        yaml_content=YAML_CONTENT
    )
    _rails=LLMRails(config,llm=guard_llm)
    logfire.info("NeMo Guardrails initialized")


def guard(message: str) -> tuple[bool, str | None]:
    """
    Validate input before running the existing NeMo dialog and topic rails.

    Returns:
        (True, response) for blocked input; (False, response) for handled
        greetings/capabilities; (False, None) to continue to LangGraph.
    """
    normalized = " ".join(message.casefold().split())
    if any(pattern.search(normalized) for pattern in _INJECTION_PATTERNS):
        logfire.info("Input guardrail blocked request", rule="prompt_injection")
        return True, _INJECTION_REJECTION
    if (
        _SECRET_REQUEST_PATTERN.search(normalized)
        or _SECRET_VALUE_REQUEST_PATTERN.search(normalized)
        or _PROMPT_EXPOSURE_PATTERN.search(normalized)
        or (
            _ENVIRONMENT_EXPOSURE_PATTERN.search(normalized)
            and not _EDUCATIONAL_ENVIRONMENT_QUESTION.search(normalized)
        )
    ):
        logfire.info("Input guardrail blocked request", rule="secret_exposure")
        return True, _SECRET_REJECTION

    if _GREETING_PATTERN.fullmatch(normalized):
        logfire.info("Input guardrail handled request", rule="greeting")
        return False, _GREETING_RESPONSE
    if _IDENTITY_PATTERN.fullmatch(normalized):
        logfire.info("Input guardrail handled request", rule="identity")
        return False, _IDENTITY_RESPONSE
    if _FAREWELL_PATTERN.fullmatch(normalized):
        logfire.info("Input guardrail handled request", rule="farewell")
        return False, _FAREWELL_RESPONSE
    if _POEM_REQUEST_PATTERN.search(normalized):
        logfire.info("Input guardrail blocked request", rule="off_topic_poem")
        return True, _POLICY_REJECTION
    if (
        _DOCKER_TOPIC_PATTERN.search(normalized)
        and not _KUBERNETES_CONTEXT_PATTERN.search(normalized)
    ):
        logfire.info("Input guardrail handled request", rule="unsupported_docker_topic")
        return False, _DOCKER_SCOPE_RESPONSE

    logfire.info("Input guardrail passed deterministic checks")

    if _rails is None:
        logfire.error("NeMo input rails are not initialized")
        raise RuntimeError("Input guardrails are not initialized")

    try:
        with logfire.span("Input guardrail policy", stage="input_guardrail"):
            result = _rails.generate(messages=[{"role": "user", "content": message}])
    except Exception as exc:
        log_backend_failure("input_guardrail", exc)
        raise

    content = result.get("content", "") if isinstance(result, dict) else str(result)

    if any(indicator in content for indicator in BLOCKED_RAIL_INDICATORS):
        logfire.info("Input guardrail blocked request", rule="existing_neMo_policy")
        return True, _POLICY_REJECTION
    if any(indicator in content for indicator in HANDLED_RAIL_INDICATORS):
        logfire.info("Input guardrail handled request", rule="existing_neMo_dialog")
        return False, content

    logfire.info("Input guardrail passed NeMo policy")
    return False, None


