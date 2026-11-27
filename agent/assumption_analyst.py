"""Gemini-driven assumption setter.

Reads 10-K MD&A (and optionally earnings call transcript) to propose
forward-looking adjustments to ratio-derived DCF assumptions.

Two-step chain:
  1. summarize_forward_signals() - compress long-form text into structured
     forward signals (guidance, segment drivers, margin commentary, risks).
  2. propose_assumptions() - reason over signals + computed ratios, return
     per-key proposed values with confidence.

Merge: apply_proposals() overrides the ratio-derived assumption dict only
where Gemini returned confidence == 'high'. All proposals are clipped to
RATIO_BOUNDS (from three_statement_model) before being accepted.

Failure mode: any parse/API failure returns the input assumptions unchanged.
The pipeline never crashes because the analyst layer misbehaved.

VERSION: analyst-v1-2026-04
"""

import json
import logging
from typing import Optional

from agent.gemini_client import generate_with_fallback
from models.three_statement_model import RATIO_BOUNDS, _clip_ratio
from config import MIN_OVERRIDE_CONFIDENCE

logger = logging.getLogger(__name__)

# Keys the analyst is allowed to propose. Anything outside this set is ignored
# even if Gemini returns it - prevents prompt drift from injecting new keys.
PROPOSABLE_KEYS = {
    "revenue_growth_high",
    "revenue_growth_terminal",
    "gross_margin_terminal",
    "operating_margin_terminal",
    "net_margin_terminal",
}

# Map assumption key → RATIO_BOUNDS key for clipping.
# Terminal margins share bounds with their non-terminal counterparts.
BOUNDS_KEY_MAP = {
    "revenue_growth_high": None,       # bounded by HARD_GROWTH_CEILING in orch
    "revenue_growth_terminal": None,   # no explicit bound; sanity-checked below
    "gross_margin_terminal": "gross_margin",
    "operating_margin_terminal": "operating_margin",
    "net_margin_terminal": "net_margin",
}

CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}


# ----------------------------------------------------------------------
# Step 1: summarize 10-K MD&A (and optional transcript) into forward signals
# ----------------------------------------------------------------------

SUMMARIZE_PROMPT = """You are a senior equity analyst extracting forward-looking signals from a 10-K MD&A{transcript_clause}.

Your job: produce a COMPACT structured summary that a DCF model can use. Focus exclusively on forward-looking content. Ignore backward-looking recaps unless they set up guidance.

Company: {ticker} ({sector})

MD&A section:
---
{mdna}
---
{transcript_block}

Return ONLY this JSON (no preamble, no markdown fences):
{{
  "revenue_guidance": "e.g. 'mgmt guides 25-30% next year, moderating from 60%+ recent' or 'no explicit guidance'",
  "segment_drivers": ["short bullets on what's growing/shrinking and why"],
  "margin_commentary": "e.g. 'gross margin expected to expand on mix shift to services' or 'flat'",
  "capex_plans": "material capex changes or 'in line with history'",
  "key_risks": ["short bullets on material forward risks"],
  "management_tone": "bullish | neutral | cautious"
}}

Rules:
- If the text is silent on a field, say so explicitly ('not discussed', 'no explicit guidance').
- Do NOT invent numbers. Only cite figures management actually stated.
- Keep each field under 300 characters.
"""


# ----------------------------------------------------------------------
# Prompt builders. Shared by the live pipeline and the backtest so both
# send Gemini exactly the same prompts.
# ----------------------------------------------------------------------

# Ratios the analyst sees - keeps the prompt focused.
ANALYST_RATIO_KEYS = {
    "revenue_growth_cagr", "revenue_growth_last", "revenue_growth_avg",
    "gross_margin_last", "gross_margin_avg",
    "operating_margin_last", "operating_margin_avg",
    "net_margin_last", "net_margin_avg",
}


def clean_json_text(raw: str) -> str:
    """Strip markdown fences Gemini sometimes wraps around JSON."""
    return (raw or "").strip().replace("```json", "").replace("```", "").strip()


def build_summarize_prompt(
    ticker: str, sector: str, mdna_text: str, call_transcript: Optional[str] = None
) -> str:
    transcript_clause = " and earnings call transcript" if call_transcript else ""
    transcript_block = (
        f"\nEarnings call transcript:\n---\n{call_transcript}\n---\n"
        if call_transcript else ""
    )
    return SUMMARIZE_PROMPT.format(
        ticker=ticker,
        sector=sector or "Unknown",
        mdna=mdna_text,
        transcript_clause=transcript_clause,
        transcript_block=transcript_block,
    )


def build_propose_prompt(ticker: str, sector: str, ratios: dict, forward_signals: dict,
                         variant: str = "original") -> str:
    """variant: "original" (the live app's prompt) or "fixed" (no example values)."""
    relevant_ratios = {k: v for k, v in ratios.items() if k in ANALYST_RATIO_KEYS}
    template = PROPOSE_PROMPT if variant == "original" else PROMPT_VARIANTS[variant]
    return template.format(
        ticker=ticker,
        sector=sector or "Unknown",
        ratios_json=json.dumps(relevant_ratios, indent=2, default=str),
        signals_json=json.dumps(forward_signals, indent=2, default=str),
    )


def summarize_forward_signals(
    ticker: str,
    sector: str,
    mdna_text: str,
    call_transcript: Optional[str] = None,
) -> dict:
    """Compress MD&A + optional transcript into structured forward signals.

    Returns empty dict on any failure - caller treats this as 'no signals'.
    """
    if not mdna_text or len(mdna_text.strip()) < 500:
        logger.info("[analyst-v1] MD&A too short or missing; skipping summarization.")
        return {}

    prompt = build_summarize_prompt(ticker, sector, mdna_text, call_transcript)
    raw = generate_with_fallback(prompt, fallback_value="{}")
    cleaned = clean_json_text(raw)

    try:
        signals = json.loads(cleaned)
        logger.info(f"[analyst-v1] Forward signals extracted: tone={signals.get('management_tone')}")
        return signals
    except json.JSONDecodeError as e:
        logger.warning(f"[analyst-v1] Failed to parse forward signals: {e}. Raw: {cleaned[:200]}")
        return {}


# ----------------------------------------------------------------------
# Step 2: propose adjusted assumptions with per-key confidence
# ----------------------------------------------------------------------

PROPOSE_PROMPT = """You are a senior equity analyst setting DCF assumptions.

You have two inputs:
  (A) Ratios computed from the last 4 years of historical financials.
  (B) Forward-looking signals extracted from the latest 10-K MD&A.

Your job: propose adjusted forward-looking assumptions ONLY where the forward signals justify deviating from historical ratios. When signals are silent or ambiguous, mark confidence as 'low' - this tells the system to keep the historical ratio.

Company: {ticker} ({sector})

(A) Historical ratios (4-year recency-weighted):
{ratios_json}

(B) Forward signals from MD&A:
{signals_json}

Return ONLY this JSON (no preamble, no markdown fences):
{{
  "proposals": {{
    "revenue_growth_high": {{
      "value": 0.28,
      "confidence": "high | medium | low",
      "reasoning": "one sentence grounded in signal (A) or (B)"
    }},
    "revenue_growth_terminal": {{ ... }},
    "gross_margin_terminal": {{ ... }},
    "operating_margin_terminal": {{ ... }},
    "net_margin_terminal": {{ ... }}
  }}
}}

Rules:
- All values are decimals (0.28 = 28%, NOT 28).
- revenue_growth_high: near-term (Y1) growth. Cap at 0.40.
- revenue_growth_terminal: long-run growth. Keep between 0.02 and 0.05.
- Margins are terminal (Y5) values. Reasonable bands: gross 0.10-0.85, operating -0.10-0.60, net -0.10-0.55.
- Use 'high' ONLY when management explicitly guides a number or the MD&A is unambiguous about direction AND magnitude.
- Use 'medium' for clear directional signals without specific numbers.
- Use 'low' when signals are silent, generic, or contradict the ratio - this means 'keep the historical ratio'.
- Every proposal needs reasoning. If you write generic reasoning like 'historical trend continues', set confidence to 'low'.
"""


# ----------------------------------------------------------------------
# Prompt variant without an example value.
# The original prompt shows "value": 0.28 in its JSON template and
# "0.28 = 28%" in its rules. In backtesting, Gemini proposed exactly 0.28
# near-term growth for unrelated companies (an anchoring effect). This
# variant is identical except that both example numbers are removed, so the
# backtest can measure how much the example steers the answers.
# The live app still uses the original prompt.
# ----------------------------------------------------------------------
_ANCHOR_EDITS = [
    ('"value": 0.28,', '"value": <decimal>,'),
    ("- All values are decimals (0.28 = 28%, NOT 28).",
     "- All values are decimal fractions, not percentages (write p% as p/100)."),
]
PROPOSE_PROMPT_NO_ANCHOR = PROPOSE_PROMPT
for _old, _new in _ANCHOR_EDITS:
    assert _old in PROPOSE_PROMPT_NO_ANCHOR, f"prompt changed; update _ANCHOR_EDITS ({_old})"
    PROPOSE_PROMPT_NO_ANCHOR = PROPOSE_PROMPT_NO_ANCHOR.replace(_old, _new)

PROMPT_VARIANTS = {"original": PROPOSE_PROMPT, "fixed": PROPOSE_PROMPT_NO_ANCHOR}


def propose_assumptions(
    ticker: str,
    sector: str,
    ratios: dict,
    forward_signals: dict,
) -> dict:
    """Ask Gemini to propose per-key assumption overrides.

    Returns dict like:
      {"revenue_growth_high": {"value": 0.28, "confidence": "high", "reasoning": "..."}}

    Returns empty dict on any failure.
    """
    if not forward_signals:
        logger.info("[analyst-v1] No forward signals; skipping proposals.")
        return {}

    prompt = build_propose_prompt(ticker, sector, ratios, forward_signals)
    raw = generate_with_fallback(prompt, fallback_value='{"proposals": {}}')
    cleaned = clean_json_text(raw)

    try:
        parsed = json.loads(cleaned)
        proposals = parsed.get("proposals", {})
        # Filter to known keys only - prevents prompt drift.
        proposals = {k: v for k, v in proposals.items() if k in PROPOSABLE_KEYS}
        logger.info(f"[analyst-v1] Got {len(proposals)} proposals: "
                    f"{[(k, v.get('confidence')) for k, v in proposals.items()]}")
        return proposals
    except (json.JSONDecodeError, AttributeError) as e:
        logger.warning(f"[analyst-v1] Failed to parse proposals: {e}. Raw: {cleaned[:200]}")
        return {}


# ----------------------------------------------------------------------
# Step 3: merge proposals into ratio-derived assumptions
# ----------------------------------------------------------------------

def meets_threshold(confidence: str, min_confidence: str = None) -> bool:
    """True if a proposal's confidence is at or above the threshold (config by default)."""
    threshold = (min_confidence or MIN_OVERRIDE_CONFIDENCE).lower()
    return CONFIDENCE_RANK.get(str(confidence).lower(), 0) >= CONFIDENCE_RANK.get(threshold, 2)


def applied_keys_from_trace(trace: dict) -> set:
    """Keys the analyst layer actually applied, for reports.

    Uses the recorded list when present. Older saved traces (e.g. the demo
    cache) lack it, so fall back to the threshold that run used.
    """
    if not trace:
        return set()
    if "applied_keys" in trace:
        return set(trace["applied_keys"])
    threshold = trace.get("min_confidence_used")
    return {k for k, p in (trace.get("proposals") or {}).items()
            if isinstance(p, dict) and p.get("value") is not None
            and meets_threshold(p.get("confidence", "low"), threshold)}


def apply_proposals(
    assumptions: dict,
    proposals: dict,
    min_confidence: str = None,
    applied_keys: list = None,
) -> dict:
    """Override assumption keys where Gemini returned sufficient confidence.

    - Only keys in PROPOSABLE_KEYS are considered.
    - Only proposals with confidence >= min_confidence are applied.
    - All applied values are clipped to RATIO_BOUNDS where a mapping exists.
    - The original assumptions dict is NOT mutated.

    Logs every decision (applied / rejected / clipped) for debuggability.
    If applied_keys is a list, the keys actually applied are appended to it,
    so reports show exactly what changed.
    """
    min_confidence = min_confidence or MIN_OVERRIDE_CONFIDENCE
    min_rank = CONFIDENCE_RANK.get(min_confidence.lower(), 2)

    merged = dict(assumptions)
    applied_count = 0

    for key, proposal in proposals.items():
        if not isinstance(proposal, dict) or key not in PROPOSABLE_KEYS:
            continue

        raw_value = proposal.get("value")
        confidence = str(proposal.get("confidence", "low")).lower()
        reasoning = proposal.get("reasoning", "")

        if raw_value is None:
            continue

        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            logger.warning(f"[analyst-v1] {key}: non-numeric value {raw_value!r}; rejecting.")
            continue

        conf_rank = CONFIDENCE_RANK.get(confidence, 0)
        original = merged.get(key)

        if conf_rank < min_rank:
            logger.info(
                f"[analyst-v1] {key}: REJECTED (confidence={confidence} < {min_confidence}). "
                f"Kept ratio value={original}. Reasoning was: {reasoning}"
            )
            continue

        # Clip to RATIO_BOUNDS if a mapping exists.
        bounds_key = BOUNDS_KEY_MAP.get(key)
        if bounds_key:
            clipped = _clip_ratio(bounds_key, value)
            if clipped != value:
                logger.info(f"[analyst-v1] {key}: clipped {value} → {clipped}")
            value = clipped

        merged[key] = value
        applied_count += 1
        if applied_keys is not None:
            applied_keys.append(key)
        logger.info(
            f"[analyst-v1] {key}: OVERRIDE applied. "
            f"ratio={original} → gemini={value} (confidence={confidence}). "
            f"Reasoning: {reasoning}"
        )

    logger.info(f"[analyst-v1] Applied {applied_count}/{len(proposals)} proposals.")
    return merged


# ----------------------------------------------------------------------
# Earnings call transcript fetch via FMP
# ----------------------------------------------------------------------

def fetch_earnings_call_transcript(ticker: str) -> Optional[str]:
    """Fetch the most recent earnings call transcript from FMP API.

    Returns the transcript as plain text (speaker: content lines),
    or None if unavailable / API key missing.

    FMP endpoint: /stable/earning_call_transcript?symbol={ticker}&limit=1
    """
    import os
    import requests

    api_key = os.getenv("FMP_API_KEY", "")
    if not api_key:
        logger.info("[analyst-v1] FMP_API_KEY not set; skipping earnings call transcript.")
        return None

    url = f"https://financialmodelingprep.com/stable/earning_call_transcript"
    params = {"symbol": ticker, "limit": 1, "apikey": api_key}

    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        if not data or not isinstance(data, list):
            logger.info(f"[analyst-v1] No earnings call transcript found for {ticker}.")
            return None

        entry = data[0]
        date   = entry.get("date", "")
        quarter = entry.get("quarter", "")
        year    = entry.get("year", "")
        content = entry.get("content", "")

        if not content or len(content.strip()) < 200:
            logger.info(f"[analyst-v1] Earnings call transcript for {ticker} too short; skipping.")
            return None

        # Trim to 8000 chars — enough for forward guidance without blowing the prompt
        content_trimmed = content[:8000]
        header = f"Earnings Call Transcript — {ticker} Q{quarter} {year} ({date})\n\n"
        transcript = header + content_trimmed

        logger.info(
            f"[analyst-v1] Earnings call transcript fetched for {ticker}: "
            f"Q{quarter} {year}, {len(content_trimmed)} chars."
        )
        return transcript

    except requests.exceptions.RequestException as e:
        logger.warning(f"[analyst-v1] Failed to fetch earnings call transcript for {ticker}: {e}")
        return None
    except (ValueError, KeyError, IndexError) as e:
        logger.warning(f"[analyst-v1] Failed to parse earnings call transcript for {ticker}: {e}")
        return None


# ----------------------------------------------------------------------
# Top-level entry point
# ----------------------------------------------------------------------

def analyze_and_adjust_assumptions(
    ticker: str,
    sector: str,
    mdna_text: str,
    ratios: dict,
    ratio_derived_assumptions: dict,
    min_confidence: str = None,
) -> tuple[dict, dict]:
    """Orchestrates the full analyst flow. Call this from BUILD_PROJECTIONS.

    Args:
        min_confidence: Override the config-level MIN_OVERRIDE_CONFIDENCE
            (normally leave as None so config.py is the single setting).

    Returns:
        (adjusted_assumptions, analyst_trace)
        where analyst_trace contains signals + proposals + decisions for the report.
    """
    effective_confidence = min_confidence or MIN_OVERRIDE_CONFIDENCE
    transcript = fetch_earnings_call_transcript(ticker)
    signals = summarize_forward_signals(ticker, sector, mdna_text, transcript)
    proposals = propose_assumptions(ticker, sector, ratios, signals)
    applied_keys = []
    adjusted = apply_proposals(ratio_derived_assumptions, proposals,
                               min_confidence=effective_confidence, applied_keys=applied_keys)

    trace = {
        "forward_signals": signals,
        "proposals": proposals,
        "min_confidence_used": effective_confidence,
        # Recorded by apply_proposals itself, so the count and the report's
        # "applied" marks match what actually changed (a proposal with a
        # missing or non-numeric value is not counted).
        "applied_keys": applied_keys,
        "applied_override_count": len(applied_keys),
    }
    return adjusted, trace