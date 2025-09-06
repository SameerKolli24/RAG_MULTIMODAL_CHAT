# ragkit/retry_utils.py
from typing import Any, List, Callable
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from .config import settings
from .logging_utils import jlog

# OpenAI exception classes vary by version; guard-import and fall back to Exception.
try:
    from openai import APIError, RateLimitError, APITimeoutError  # type: ignore
    _RETRY_EXC = (APIError, RateLimitError, APITimeoutError, TimeoutError)
except Exception:
    _RETRY_EXC = (Exception,)

def _retry_policy():
    return retry(
        reraise=True,
        stop=stop_after_attempt(settings.llm_max_retries),
        wait=wait_exponential(multiplier=0.5, min=1, max=20),
        retry=retry_if_exception_type(_RETRY_EXC),
        before_sleep=lambda r: jlog("retrying", attempt=r.attempt_number, err=str(r.outcome.exception()) if r.outcome else None),
    )

@_retry_policy()
def safe_llm_invoke(model, messages: Any, timeout: int | None = None):
    """LLM/vision invocation with retries + timeout."""
    to = settings.llm_timeout_sec if timeout is None else timeout
    return model.invoke(messages, config={"timeout": to})

@_retry_policy()
def safe_embed_batch(embeddings, texts: List[str], timeout: int | None = None):
    """Embedding call with retries + timeout."""
    to = settings.embed_timeout_sec if timeout is None else timeout
    # Many embeddings ignore timeout via config; pass via constructor at callsite too.
    return embeddings.embed_documents(texts)
