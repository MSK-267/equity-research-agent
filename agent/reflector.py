"""Reflector: uses Gemini to sanity-check intermediate outputs."""

import json
from agent.gemini_client import generate_with_fallback

REFLECT_PROMPT = """You are a senior equity research analyst reviewing intermediate results.
Check for red flags: unrealistic margins, impossible growth rates, negative enterprise value,
valuation outliers, or data quality issues.

Company: {ticker} ({company_name})
Sector: {sector}

Data to review:
{data_json}

Respond with ONLY a JSON object:
{{
  "is_valid": true/false,
  "issues": ["list of issues found, empty if valid"],
  "suggested_adjustments": {{"key": "new_value"}}
}}
"""


def reflect_on_output(ticker: str, company_name: str, sector: str, data: dict) -> dict:
    """Ask Gemini to sanity-check a piece of analysis."""
    prompt = REFLECT_PROMPT.format(
        ticker=ticker,
        company_name=company_name,
        sector=sector,
        data_json=json.dumps(data, indent=2, default=str),
    )
    text = generate_with_fallback(prompt).strip().replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"is_valid": True, "issues": [], "suggested_adjustments": {}}