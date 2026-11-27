"""Run the analyst layer for one backtest case, separating failures from abstentions.

The live app swallows Gemini errors and carries on with no overrides, which is
the right choice for a product. In a backtest it would be wrong: an API error
would be counted as "the LLM chose not to override", biasing the results
toward the baseline. Here an API error raises, and a reply that cannot be
parsed is recorded with its own status, so both can be reported and excluded.

The prompts come from agent.assumption_analyst, so they are identical to the
ones the live app sends.
"""

import json
from typing import Callable

from agent.assumption_analyst import (
    PROPOSABLE_KEYS,
    build_propose_prompt,
    build_summarize_prompt,
    clean_json_text,
)

MIN_MDNA_CHARS = 500


def run_analyst(label: str, sector: str, mdna: str, ratios: dict,
                generate: Callable[[str], str], prompt_variant: str = "original",
                signals: dict = None) -> dict:
    """Return {"status", "signals", "proposals"}.

    prompt_variant chooses the proposal prompt ("original" or "fixed"). Pass
    signals from an earlier run to skip the summary call, so two prompt
    variants are compared on exactly the same MD&A summary.

    status is one of:
      ok                    - both calls succeeded and parsed
      no_mdna               - MD&A missing or too short; the app would skip the LLM too
      parse_error_signals   - the summary reply was not valid JSON
      parse_error_proposals - the proposal reply was not valid JSON
    API failures raise, so the case can be retried later instead of being
    recorded as an abstention.
    """
    if not mdna or len(mdna.strip()) < MIN_MDNA_CHARS:
        return {"status": "no_mdna", "signals": {}, "proposals": {}}

    if signals is None:
        raw = generate(build_summarize_prompt(label, sector, mdna, None))
        try:
            signals = json.loads(clean_json_text(raw))
            if not isinstance(signals, dict):
                raise ValueError("signals is not an object")
        except (json.JSONDecodeError, ValueError):
            return {"status": "parse_error_signals", "signals": {}, "proposals": {}, "raw": raw[:2000]}

    raw = generate(build_propose_prompt(label, sector, ratios, signals, prompt_variant))
    try:
        proposals = json.loads(clean_json_text(raw)).get("proposals", {})
        if not isinstance(proposals, dict):
            raise ValueError("proposals is not an object")
    except (json.JSONDecodeError, ValueError, AttributeError):
        return {"status": "parse_error_proposals", "signals": signals, "proposals": {}, "raw": raw[:2000]}

    proposals = {k: v for k, v in proposals.items() if k in PROPOSABLE_KEYS and isinstance(v, dict)}
    return {"status": "ok", "signals": signals, "proposals": proposals}


def gemini_generator(model: str, temperature: float = 0.0) -> Callable[[str], str]:
    """A generate() function pinned to one Gemini model.

    The app falls back across several models; in a backtest that would mix
    models across cases, so the backtest uses exactly one.
    """
    import agent.gemini_client as gc

    gc.GEMINI_MODELS = [model]
    gc.DEFAULT_TEMPERATURE = temperature

    def generate(prompt: str) -> str:
        return gc.generate_with_fallback(prompt)  # no fallback_value: errors raise

    return generate
