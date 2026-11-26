"""Gemini client with model fallback + retry-on-transient-error + token tracking.

Tries each model in GEMINI_MODELS order. For each model:
- Retries with exponential backoff on transient errors (5xx, timeouts).
- Falls through to the next model immediately on quota (429) or permanent
  client errors - retrying won't help there.

If all models fail and a `fallback_value` was provided, returns it instead
of raising. This lets callers (e.g. a deterministic planner) stay resilient
to Gemini outages without crashing the whole pipeline.

Token tracking: every successful generate_with_fallback() call accumulates
prompt_tokens, candidates_tokens, and total_tokens into a per-request
_token_ledger. Call reset_token_ledger() at the start of each pipeline run
and get_token_summary() at the end to retrieve totals.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from google import genai
from google.genai.errors import APIError, ClientError, ServerError
from config import GEMINI_API_KEY, GEMINI_MODELS

_client = None


def _get_client():
    """Create the Gemini client on first use, so modules that import this one
    (for example the backtest with --skip-llm) work without an API key."""
    global _client
    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client
logger = logging.getLogger(__name__)

# Track the last model used - readable by orchestrator after each call
last_used_model: str = ""

# Retry config
PER_MODEL_ATTEMPTS = 3       # 1 initial try + up to 2 retries per model
BASE_BACKOFF_SECONDS = 1.5   # 1.5s, 3s, 6s exponential backoff

# Sampling temperature. None = Gemini's default (the live app's behavior).
# The backtest sets this to 0 so repeated runs give near-identical answers.
DEFAULT_TEMPERATURE: Optional[float] = None


# ----------------------------------------------------------------------
# Token ledger
# ----------------------------------------------------------------------

@dataclass
class _TokenLedger:
    prompt_tokens: int = 0
    candidates_tokens: int = 0
    total_tokens: int = 0
    call_count: int = 0
    calls: list = field(default_factory=list)   # per-call breakdown

_token_ledger = _TokenLedger()


def reset_token_ledger() -> None:
    """Call once at the start of each pipeline run to zero out counters."""
    global _token_ledger
    _token_ledger = _TokenLedger()


def get_token_summary() -> dict:
    """Return accumulated token usage for the current pipeline run."""
    return {
        "prompt_tokens":     _token_ledger.prompt_tokens,
        "candidates_tokens": _token_ledger.candidates_tokens,
        "total_tokens":      _token_ledger.total_tokens,
        "call_count":        _token_ledger.call_count,
        "calls":             list(_token_ledger.calls),
    }


def _record_usage(model_name: str, usage) -> None:
    """Extract token counts from Gemini usage_metadata and add to ledger."""
    if usage is None:
        return
    pt  = getattr(usage, "prompt_token_count",     0) or 0
    ct  = getattr(usage, "candidates_token_count", 0) or 0
    tot = getattr(usage, "total_token_count",       0) or 0

    # Fallback: some SDK versions use different attribute names
    if tot == 0:
        tot = pt + ct

    _token_ledger.prompt_tokens     += pt
    _token_ledger.candidates_tokens += ct
    _token_ledger.total_tokens      += tot
    _token_ledger.call_count        += 1
    _token_ledger.calls.append({
        "model":             model_name,
        "prompt_tokens":     pt,
        "candidates_tokens": ct,
        "total_tokens":      tot,
    })
    logger.info(
        f"[token-tracker] model={model_name} "
        f"prompt={pt} candidates={ct} total={tot} | "
        f"run_total={_token_ledger.total_tokens} ({_token_ledger.call_count} calls)"
    )


# ----------------------------------------------------------------------
# Error classification
# ----------------------------------------------------------------------

def _is_transient(err: Exception) -> bool:
    """Whether this error is worth retrying the SAME model for."""
    if isinstance(err, ServerError):
        return True
    if isinstance(err, ClientError):
        return False
    if isinstance(err, APIError):
        return getattr(err, "code", 0) >= 500
    return True


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------

def generate_with_fallback(
    prompt: str,
    system_instruction: Optional[str] = None,
    fallback_value: Optional[str] = None,
) -> str:
    """Call Gemini with automatic model fallback, per-model retry, and token tracking.

    Args:
        prompt: The user prompt.
        system_instruction: Optional system instruction.
        fallback_value: If provided, returned instead of raising when all
            models/retries are exhausted.

    Returns:
        The model's response text, or `fallback_value` if all attempts fail.

    Raises:
        RuntimeError: If all models fail and no fallback_value was given.
    """
    last_error = None

    for model_name in GEMINI_MODELS:
        for attempt in range(1, PER_MODEL_ATTEMPTS + 1):
            try:
                config = {}
                if system_instruction:
                    config["system_instruction"] = system_instruction
                if DEFAULT_TEMPERATURE is not None:
                    config["temperature"] = DEFAULT_TEMPERATURE

                response = _get_client().models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config if config else None,
                )

                if attempt > 1:
                    logger.info(f"Success with model: {model_name} (retry {attempt - 1})")
                else:
                    logger.info(f"Success with model: {model_name}")

                global last_used_model
                last_used_model = model_name

                # Record token usage (non-fatal if metadata missing)
                try:
                    _record_usage(model_name, getattr(response, "usage_metadata", None))
                except Exception as te:
                    logger.debug(f"[token-tracker] Failed to record usage: {te}")

                return response.text

            except Exception as e:
                last_error = e
                transient = _is_transient(e)

                if transient and attempt < PER_MODEL_ATTEMPTS:
                    delay = BASE_BACKOFF_SECONDS * (2 ** (attempt - 1))
                    logger.warning(
                        f"Model {model_name} attempt {attempt} failed (transient): {e}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
                    continue

                reason = "transient, retries exhausted" if transient else "non-transient (quota/auth/bad request)"
                logger.warning(
                    f"Model {model_name} failed ({reason}): {e}. Trying next model..."
                )
                break

    msg = f"All Gemini models failed. Last error: {last_error}"
    if fallback_value is not None:
        logger.error(f"{msg}. Using fallback_value.")
        return fallback_value
    raise RuntimeError(msg)