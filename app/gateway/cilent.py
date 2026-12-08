
import re

import logfire
from langchain_openai import ChatOpenAI

from app.config import settings

LITELLM_BASE_URL = "http://localhost:4000/v1"
_SENSITIVE_INPUT_PATTERNS = (
    re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    re.compile(r"(?<!\d)(?:\+?\d[\d(). -]{7,}\d)(?!\d)"),
    re.compile(r"\b(?:password|api[_ -]?key|secret|token)\s*[:=]\s*\S+", re.IGNORECASE),
    re.compile(r"\bbearer\s+[A-Za-z0-9._~+/-]+=*", re.IGNORECASE),
)


def get_langchain_llm(feature: str = "rag", max_tokens: int = 400) -> ChatOpenAI:
    """
    Returns a LiteLLM-backed LangChain model.

    LiteLLM handles:
    - Model routing
    - Automatic fallback
    - Retries
    - Response caching
    """

    logfire.info(f"Initializing LiteLLM client for {feature}")

    return ChatOpenAI(
        api_key=settings.LITELLM_MASTER_KEY,
        base_url=LITELLM_BASE_URL,
        model="rag-primary",
        temperature=0,
        max_tokens=max_tokens,
        max_retries=0,
        timeout=60,
        include_response_headers=True,
    )


def invoke_with_cache_policy(llm: ChatOpenAI, prompt: str, stage: str):
    sensitive_input = any(pattern.search(prompt) for pattern in _SENSITIVE_INPUT_PATTERNS)
    request_llm = (
        llm.bind(extra_body={"cache": {"no-cache": True}})
        if sensitive_input
        else llm
    )
    response = request_llm.invoke(prompt)

    if sensitive_input:
        cache_status = "bypassed_sensitive_input"
    else:
        headers = response.response_metadata.get("headers", {})
        response_cost = headers.get("x-litellm-response-cost")
        if response_cost == "0.0":
            cache_status = "hit"
        elif response_cost not in (None, ""):
            cache_status = "miss"
        else:
            cache_status = "unknown"

    logfire.info("LiteLLM response cache result", stage=stage, cache_status=cache_status)
    return response
