"""Gemini-powered planner: given current state, decide next action."""

import json
from agent.gemini_client import generate_with_fallback

PLAN_PROMPT = """You are a senior equity research analyst AI. Given the current state of
an equity research analysis, decide what the NEXT action should be.

Current state:
{state_json}

Available actions:
1. FETCH_FINANCIALS - pull income statement, balance sheet, cash flow via yfinance
2. FETCH_10K - pull latest 10-K filing text from SEC EDGAR
3. FETCH_MACRO - pull macro indicators from FRED
4. IDENTIFY_PEERS - use Gemini to identify 4-6 comparable companies given sector/industry
5. FETCH_COMPS - pull peer company multiples
6. BUILD_PROJECTIONS - build 3-statement forward projections
7. RUN_DCF - run DCF valuation
8. COMPUTE_COMPS_VALUATION - compute implied valuation from comps
9. GENERATE_REPORT - synthesize everything into final report
10. DONE - analysis is complete

Respond with ONLY a JSON object:
{{"action": "<ACTION_NAME>", "reason": "<one sentence why>"}}
"""


def get_next_action(state: dict) -> dict:
    """Ask Gemini what to do next given current analysis state."""
    prompt = PLAN_PROMPT.format(state_json=json.dumps(state, indent=2, default=str))
    text = generate_with_fallback(prompt).strip()

    # Parse JSON from response (strip markdown fences if present)
    text = text.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"action": "FETCH_FINANCIALS", "reason": "Fallback: start with financials"}