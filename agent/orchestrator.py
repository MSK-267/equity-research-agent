"""Orchestrator: deterministic pipeline with Gemini-driven analyst layer.

VERSION: v4-deterministic-2026-04
  - Deterministic step order (no planner Gemini calls - saves ~10 API calls)
  - Reflector logs issues but no longer mutates assumptions
  - Analyst layer is the sole LLM-driven override path
  - MD&A wiring fixed (reads data["filing_10k_excerpt"])
  - Confidence threshold for analyst proposals comes from config.MIN_OVERRIDE_CONFIDENCE
"""

import json
import logging
import pandas as pd
import agent.gemini_client as _gc

from config import DEFAULT_DISCOUNT_RATE, DEFAULT_TERMINAL_GROWTH_RATE, MIN_OVERRIDE_CONFIDENCE
from agent.gemini_client import generate_with_fallback, last_used_model as _lum
from agent.reflector import reflect_on_output
from tools.yfinance_tool import get_all_statements, get_company_info
from tools.sec_edgar import get_10k_text, extract_mdna
from tools.fred_tool import get_macro_snapshot, get_risk_free_rate
from models.three_statement_model import (
    compute_historical_ratios, project_income_statement, project_free_cash_flow, latest_value,
)
from models.dcf import run_dcf
from models.monte_carlo import load_default_cases, run_monte_carlo_dcf
from models.comps import get_comps_table, compute_implied_valuation
from report.generator import generate_report
from agent.assumption_analyst import analyze_and_adjust_assumptions, applied_keys_from_trace as _applied_keys
from models.assumptions import (  # noqa: F401  (re-exported for backward compatibility)
    HARD_GROWTH_CEILING, MARGIN_PEAK_MULTIPLE, build_base_assumptions,
    _cap_forward_growth, _capped_margin, _choose_growth_high,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Deterministic pipeline - no Gemini planner calls needed.
# IDENTIFY_PEERS is the only step that uses Gemini for a decision.
PIPELINE = [
    "FETCH_FINANCIALS",
    "FETCH_10K",
    "FETCH_MACRO",
    "IDENTIFY_PEERS",
    "FETCH_COMPS",
    "BUILD_PROJECTIONS",
    "RUN_DCF",
    "COMPUTE_COMPS_VALUATION",
    "GENERATE_REPORT",
]

# Steps that must succeed - pipeline aborts if these fail
CRITICAL_STEPS = {"FETCH_FINANCIALS", "BUILD_PROJECTIONS", "RUN_DCF"}


def identify_peers_via_gemini(company_name: str, sector: str, industry: str) -> list[str]:
    """Ask Gemini to suggest 4-6 comparable public company tickers."""
    prompt = (
        f"List 5 publicly traded comparable companies to {company_name} "
        f"(sector: {sector}, industry: {industry}). "
        f"Return ONLY a JSON array of ticker symbols, e.g. [\"MSFT\", \"GOOG\"]"
    )
    text = generate_with_fallback(prompt).strip().replace("```json", "").replace("```", "").strip()
    try:
        tickers = json.loads(text)
        return [t for t in tickers if isinstance(t, str)][:6]
    except json.JSONDecodeError:
        return []


def _compute_dcf_gap(data: dict) -> str:
    """Compute and return a sentence explaining the DCF-vs-market gap."""
    dcf = data.get("dcf", {})
    info = data.get("info", {})
    base = dcf.get("base_price")
    price = info.get("current_price")

    if not base or not price or base <= 0 or price <= 0:
        return ""

    gap_pct = (price - base) / base * 100
    wacc = dcf.get("wacc", 0.10)
    tg = dcf.get("terminal_growth", 0.025)

    if gap_pct > 5:
        # Back-solve implied terminal growth rate: TV = FCF_last * (1+tg) / (wacc - tg)
        # If we scale TV by (1 + gap_pct/100), implied_tg solves for the new terminal growth
        implied_tg = (wacc * (1 + gap_pct / 100) * tg + wacc * gap_pct / 100) / (1 + gap_pct / 100 + gap_pct / 100)
        implied_tg = min(max(implied_tg, tg), wacc - 0.01)  # sanity clamp
        return (
            f"Our DCF base case of ${base:,.2f} is {gap_pct:.0f}% below the current market price "
            f"of ${price:,.2f}. This gap quantifies the growth premium embedded in the market price - "
            f"implying either a terminal growth rate above our {tg:.1%} assumption, a WACC below our "
            f"{wacc:.2%}, or sustained near-term growth exceeding our projections. "
            f"The market is pricing in expectations that extend beyond what historical ratios can justify."
        )
    elif gap_pct < -5:
        return (
            f"Our DCF base case of ${base:,.2f} is {abs(gap_pct):.0f}% above the current market price "
            f"of ${price:,.2f}, suggesting the stock may be undervalued relative to our modeled cash flows, "
            f"or that the market is pricing in risks not captured in historical ratios."
        )
    return (
        f"Our DCF base case of ${base:,.2f} is closely aligned with the current market price of ${price:,.2f}."
    )


def _format_analyst_trace(analyst_trace: dict) -> str:
    """Format analyst trace into markdown for the report."""
    if not analyst_trace:
        return ""

    signals = analyst_trace.get("forward_signals", {})
    proposals = analyst_trace.get("proposals", {})
    applied = analyst_trace.get("applied_override_count", 0)
    tone = signals.get("management_tone", "not assessed")
    confidence_used = analyst_trace.get("min_confidence_used", MIN_OVERRIDE_CONFIDENCE)
    applied_keys = _applied_keys(analyst_trace)

    lines = [
        "## AI Analyst Layer",
        f"**Management Tone:** {tone.title()}  |  "
        f"**Overrides Applied:** {applied}/5  |  "
        f"**Confidence Threshold:** {confidence_used}",
        "",
    ]

    if signals:
        if signals.get("revenue_guidance") and signals["revenue_guidance"] != "not discussed":
            lines.append(f"**Revenue Guidance:** {signals['revenue_guidance']}")
        if signals.get("margin_commentary") and signals["margin_commentary"] not in ("not discussed", "flat"):
            lines.append(f"**Margin Commentary:** {signals['margin_commentary']}")
        if signals.get("key_risks"):
            risks = signals["key_risks"]
            if isinstance(risks, list) and risks:
                lines.append(f"**Key Risks:** {' • '.join(risks[:3])}")
        lines.append("")

    if proposals:
        lines.append("**Assumption Overrides:**")
        for key, proposal in proposals.items():
            if not isinstance(proposal, dict):
                continue
            conf = proposal.get("confidence", "low")
            val = proposal.get("value")
            reasoning = proposal.get("reasoning", "")
            applied_marker = "✓" if key in applied_keys else "✗"
            val_str = f"{val:.1%}" if val is not None else "-"
            lines.append(f"- {applied_marker} **{key}** → {val_str} ({conf}) - {reasoning}")

    return "\n".join(lines)


def _fallback_report(data: dict) -> str:
    """Generate a basic markdown report without LLM when Gemini is unavailable."""
    info = data.get("info", {})
    dcf = data.get("dcf", {})
    assumptions = data.get("assumptions", {})
    comps_val = data.get("comps_valuation", {})
    analyst_trace = data.get("analyst_trace", {})

    name = info.get("name", data.get("ticker", "Unknown"))
    ticker = data.get("ticker", "")
    sector = info.get("sector", "Unknown")
    price = info.get("current_price") or info.get("previous_close") or "N/A"

    base = dcf.get("base_price")
    bull = dcf.get("bull_price")
    bear = dcf.get("bear_price")

    def fmt(v):
        return f"${v:,.2f}" if v is not None else "N/A"

    gap_sentence = _compute_dcf_gap(data)
    analyst_section = _format_analyst_trace(analyst_trace)

    lines = [
        f"# Equity Research Report: {name} ({ticker})",
        f"**Sector:** {sector} | **Current Price:** {fmt(price) if isinstance(price, (int, float)) else price}",
        "",
        "## Valuation Summary (DCF)",
        f"| Scenario | Implied Price |",
        f"|----------|--------------|",
        f"| Bear     | {fmt(bear)}  |",
        f"| Base     | {fmt(base)}  |",
        f"| Bull     | {fmt(bull)}  |",
        "",
        f"**WACC:** {dcf.get('wacc', 0):.2%} | "
        f"**Terminal Growth:** {dcf.get('terminal_growth', 0):.2%} | "
        f"**Shares (projected):** {dcf.get('shares_projected', 0)/1e9:.2f}B",
        "",
    ]

    if gap_sentence:
        lines += ["## Market Implied Premium", gap_sentence, ""]

    mc = dcf.get("monte_carlo")
    if mc:
        prob = mc.get("prob_above_market")
        lines += [
            "## Monte Carlo Valuation",
            f"**Median fair value:** {fmt(mc['median'])} | "
            f"**80% interval:** {fmt(mc['p10'])} to {fmt(mc['p90'])} | "
            f"**50% interval:** {fmt(mc['p25'])} to {fmt(mc['p75'])}"
            + (f" | **Probability above market price:** {prob:.0%}" if prob is not None else ""),
            "",
            f"{mc['n_sims']:,} draws. Revenue and net-margin paths resample the model's actual forecast "
            f"errors from {mc['calibration_cases']} past cases ({mc['calibration_companies']} companies); "
            f"WACC varies by ±{mc['wacc_sd']:.0%} (1 SD) and terminal growth over "
            f"{mc['terminal_growth_range'][0]:.1%} to {mc['terminal_growth_range'][1]:.1%}.",
            "",
        ]

    lines += [
        "## Key Assumptions",
        f"- Revenue Growth (Y1): {assumptions.get('revenue_growth_high', 0):.1%}",
        f"- Revenue Growth (Terminal): {assumptions.get('revenue_growth_terminal', 0):.1%}",
        f"- Gross Margin: {assumptions.get('gross_margin', 0):.1%}",
        f"- Operating Margin: {assumptions.get('operating_margin', 0):.1%}",
        f"- Net Margin: {assumptions.get('net_margin', 0):.1%}",
        "",
    ]

    if analyst_section:
        lines += [analyst_section, ""]

    lines += ["## Comparable Company Valuation"]
    for key, label in [
        ("ev_ebitda_implied_price", "EV/EBITDA"),
        ("ev_revenue_implied_price", "EV/Revenue"),
        ("pe_implied_price", "P/E"),
    ]:
        val = comps_val.get(key)
        if val is not None:
            lines.append(f"- {label} Implied Price: {fmt(val)}")

    lines.append("")
    lines.append("*Report generated without LLM narrative due to API unavailability.*")
    return "\n".join(lines)


def run_analysis(ticker: str, progress_callback=None) -> dict:
    """Execute the full agentic equity research pipeline."""
    logger.info(f"[orch-v4] run_analysis start: ticker={ticker}")
    ticker = ticker.upper().strip()

    # Reset token ledger for this run
    from agent.gemini_client import reset_token_ledger, get_token_summary
    reset_token_ledger()

    state = {
        "ticker": ticker,
        "completed_steps": [],
        "has_financials": False,
        "has_10k": False,
        "has_macro": False,
        "has_peers": False,
        "has_comps": False,
        "has_projections": False,
        "has_dcf": False,
        "has_comps_valuation": False,
        "has_report": False,
    }
    data = {"ticker": ticker}

    for step, action in enumerate(PIPELINE, start=1):
        reason = f"Deterministic pipeline step {step}/{len(PIPELINE)}"

        logger.info(f"Step {step}: {action} - {reason}")
        # Announce the step when it starts, without a model: which model
        # answers is only known once the step's Gemini calls have run. The
        # old code attached the *previous* call's model here, so every LLM
        # tag was shifted by one step.
        _gc.last_used_model = ""
        if progress_callback:
            progress_callback(step, action, reason, None)

        try:
            if action == "FETCH_FINANCIALS":
                statements = get_all_statements(ticker)
                data["info"] = statements["info"]
                data["income_statement"] = statements["income_statement"]
                data["balance_sheet"] = statements["balance_sheet"]
                data["cash_flow"] = statements["cash_flow"]
                state["has_financials"] = True
                state["company_name"] = data["info"]["name"]
                state["sector"] = data["info"]["sector"]

            elif action == "FETCH_10K":
                text = get_10k_text(ticker)
                # Extract MD&A (Item 7) specifically for the analyst layer
                mdna = extract_mdna(text) if text else None
                data["filing_10k_mdna"] = mdna or ""
                # Keep a short excerpt for the report generator (not the full 300K)
                data["filing_10k_excerpt"] = text[:20_000] if text else "Not found"
                state["has_10k"] = True

                mdna_len = len(mdna) if mdna else 0
                total_len = len(text) if text else 0
                logger.info(
                    f"[orch-v4] 10K fetched: total={total_len} chars, "
                    f"MD&A extracted={mdna_len} chars"
                )
                if text and mdna_len == 0:
                    # Diagnostic: why didn't extraction work?
                    text_lower = text.lower()
                    for probe in ["item 7", "item7", "management's discussion",
                                  "management\u2019s discussion", "md&a"]:
                        idx = text_lower.find(probe)
                        if idx != -1:
                            logger.info(f"[orch-v4] 10K probe: '{probe}' found at char {idx}")
                            logger.info(f"[orch-v4] 10K context: ...{text[max(0,idx-20):idx+80]}...")
                            break
                    else:
                        logger.warning("[orch-v4] 10K probe: no Item 7 markers found at all")
                        logger.info(f"[orch-v4] 10K starts with: {text[:300]}")

            elif action == "FETCH_MACRO":
                data["macro"] = get_macro_snapshot()
                data["risk_free_rate"] = get_risk_free_rate()
                state["has_macro"] = True

            elif action == "IDENTIFY_PEERS":
                info = data.get("info", get_company_info(ticker))
                peers = identify_peers_via_gemini(
                    info["name"], info["sector"], info["industry"]
                )
                data["peer_tickers"] = peers
                state["has_peers"] = True
                state["peer_tickers"] = peers

            elif action == "FETCH_COMPS":
                peers = data.get("peer_tickers", [])
                if peers:
                    data["comps_table"] = get_comps_table(peers)
                    state["has_comps"] = True

            elif action == "BUILD_PROJECTIONS":
                logger.info("[orch-v4] BUILD_PROJECTIONS entered")
                income = data["income_statement"]
                balance = data["balance_sheet"]
                cash_flow = data["cash_flow"]
                ratios = compute_historical_ratios(income, balance, cash_flow)
                data["historical_ratios"] = ratios

                info = data.get("info", {})

                last_hist_rev = latest_value(income, "Total Revenue", default=None)

                assumptions, growth_high_source = build_base_assumptions(
                    ratios,
                    forward_growth=info.get("revenueGrowth"),
                    last_historical_revenue=last_hist_rev,
                )

                logger.info(f"[orch-v4] ASSUMPTIONS: {assumptions}")
                data["assumptions"] = assumptions

                proj_income = project_income_statement(income, assumptions)
                proj_fcf = project_free_cash_flow(proj_income, assumptions)
                data["projected_income"] = proj_income
                data["projected_fcf"] = proj_fcf
                state["has_projections"] = True

                # Reflect - log-only, no assumption mutation (unreliable as numerical checker)
                reflection = reflect_on_output(
                    ticker,
                    data["info"]["name"],
                    data["info"]["sector"],
                    {
                        "assumptions": assumptions,
                        "projected_revenue_y5": float(proj_income["Total Revenue"].iloc[-1]),
                        "projected_fcf_y5": float(proj_fcf["Free Cash Flow"].iloc[-1]),
                    },
                )
                data["projection_reflection"] = reflection
                if not reflection.get("is_valid", True):
                    logger.warning(f"[orch-v4] Reflection flagged issues (log-only, not applied): {reflection['issues']}")

                # Analyst layer - the sole LLM-driven override path
                mdna_text = data.get("filing_10k_mdna", "") or data.get("filing_10k_excerpt", "")
                sector_for_analyst = state.get("sector", data.get("info", {}).get("sector", ""))

                assumptions, analyst_trace = analyze_and_adjust_assumptions(
                    ticker=ticker,
                    sector=sector_for_analyst,
                    mdna_text=mdna_text,
                    ratios=ratios,
                    ratio_derived_assumptions=assumptions,
                )
                data["analyst_trace"] = analyst_trace

                # If analyst changed anything, re-project
                if analyst_trace.get("applied_override_count", 0) > 0:
                    logger.info(f"[orch-v4] Analyst applied {analyst_trace['applied_override_count']} overrides; re-projecting.")
                    data["assumptions"] = assumptions
                    proj_income = project_income_statement(income, assumptions)
                    proj_fcf = project_free_cash_flow(proj_income, assumptions)
                    data["projected_income"] = proj_income
                    data["projected_fcf"] = proj_fcf

            elif action == "RUN_DCF":
                info = data["info"]
                rfr = data.get("risk_free_rate") or 0.04
                beta = float(info.get("beta") or 1.0)
                equity_risk_premium = 0.055
                tax_rate = data.get("assumptions", {}).get("tax_rate", 0.21)

                cost_of_equity = rfr + beta * equity_risk_premium

                bs = data["balance_sheet"]
                income = data["income_statement"]
                total_debt = 0
                try:
                    total_debt = latest_value(bs, "Total Debt", default=0.0)
                except Exception:
                    total_debt = 0

                cost_of_debt_pretax = rfr + 0.01
                try:
                    interest_col = None
                    for candidate in ["Interest Expense", "Interest Expense Non Operating"]:
                        if candidate in income.columns:
                            interest_col = candidate
                            break
                    if interest_col and total_debt > 0:
                        interest = abs(latest_value(income, interest_col, default=0.0))
                        if interest > 0:
                            cost_of_debt_pretax = interest / total_debt
                except Exception:
                    pass
                cost_of_debt = cost_of_debt_pretax * (1 - tax_rate)

                market_cap = info.get("market_cap", 0) or 0
                if market_cap == 0:
                    price = info.get("current_price", 0) or info.get("previous_close", 0) or 0
                    shares_temp = info.get("shares_outstanding") or 1
                    market_cap = price * shares_temp

                total_capital = market_cap + total_debt
                if total_capital > 0:
                    weight_equity = market_cap / total_capital
                    weight_debt = total_debt / total_capital
                else:
                    weight_equity = 1.0
                    weight_debt = 0.0

                wacc = (weight_equity * cost_of_equity) + (weight_debt * cost_of_debt)
                wacc = max(wacc, 0.06)

                shares = info.get("shares_outstanding") or 1

                ratios = data.get("historical_ratios", {})
                annual_buyback = ratios.get("annual_buyback_avg", 0)
                if annual_buyback > 0 and market_cap > 0:
                    data["annual_share_reduction"] = min(annual_buyback / market_cap, 0.06)
                else:
                    data["annual_share_reduction"] = 0.0

                bs = data["balance_sheet"]
                try:
                    total_debt = latest_value(bs, "Total Debt", default=0.0)

                    if "Cash Cash Equivalents And Short Term Investments" in bs.columns:
                        liquid_assets = latest_value(bs, "Cash Cash Equivalents And Short Term Investments", default=0.0)
                    else:
                        liquid_assets = (latest_value(bs, "Cash And Cash Equivalents", default=0.0)
                                         + latest_value(bs, "Other Short Term Investments", default=0.0))
                    net_debt = total_debt - liquid_assets
                except Exception:
                    net_debt = 0

                dcf_result = run_dcf(
                    data["projected_fcf"],
                    wacc=wacc,
                    shares_outstanding=shares,
                    net_debt=net_debt,
                    annual_share_reduction=data.get("annual_share_reduction", 0.0),
                )

                # Monte Carlo around the same inputs, calibrated on the
                # backtest's measured forecast errors (skipped if no file).
                mc_cases = load_default_cases()
                if mc_cases is not None:
                    try:
                        dcf_result["monte_carlo"] = run_monte_carlo_dcf(
                            data["projected_income"], data["assumptions"],
                            wacc=wacc, terminal_growth=dcf_result["terminal_growth"],
                            shares_outstanding=shares, net_debt=net_debt,
                            annual_share_reduction=data.get("annual_share_reduction", 0.0),
                            cases=mc_cases,
                            market_price=info.get("current_price") or info.get("regularMarketPrice"),
                        )
                    except Exception as e:  # never let the simulation break a valuation
                        logger.warning(f"[monte-carlo] skipped: {e}")
                data["dcf"] = dcf_result
                state["has_dcf"] = True

            elif action == "COMPUTE_COMPS_VALUATION":
                comps_df = data.get("comps_table")
                info = data["info"]
                income = data["income_statement"]
                shares = info.get("shares_outstanding") or 1

                last_rev = latest_value(income, "Total Revenue")
                last_ni = latest_value(income, "Net Income")
                last_ebitda = latest_value(income, "EBITDA")

                if comps_df is not None and not comps_df.empty:
                    comps_val = compute_implied_valuation(
                        comps_df, last_ebitda, last_rev, last_ni, shares
                    )
                else:
                    logger.warning("[orch-v4] No comps data available for implied valuation")
                    comps_val = {}
                data["comps_valuation"] = comps_val
                state["has_comps_valuation"] = True

            elif action == "GENERATE_REPORT":
                # Pre-compute gap analysis and analyst trace for both LLM and fallback
                data["dcf_gap_analysis"] = _compute_dcf_gap(data)
                data["analyst_trace_formatted"] = _format_analyst_trace(data.get("analyst_trace", {}))
                try:
                    report_md = generate_report(data)
                except Exception as report_err:
                    logger.warning(f"[orch-v4] LLM report generation failed: {report_err}. Using fallback.")
                    report_md = _fallback_report(data)
                data["report"] = report_md
                state["has_report"] = True

            state["completed_steps"].append(action)

        except Exception as e:
            import traceback
            logger.error(f"Error in {action}: {e}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            state["completed_steps"].append(f"{action}_FAILED: {str(e)[:100]}")

            if action in CRITICAL_STEPS:
                logger.error(f"[orch-v4] Critical step {action} failed - aborting pipeline.")
                data["error"] = f"Pipeline aborted: {action} failed - {str(e)[:200]}"
                break

        # Re-announce the step with the model that actually answered it, if
        # the step called Gemini. The frontend replaces the step's entry.
        if progress_callback and _gc.last_used_model:
            progress_callback(step, action, reason, _gc.last_used_model)

    # Attach token usage summary for this full pipeline run
    data["token_usage"] = get_token_summary()
    logger.info(
        f"[orch-v4] Pipeline complete. Token usage: "
        f"{data['token_usage']['total_tokens']} total tokens "
        f"across {data['token_usage']['call_count']} Gemini calls."
    )

    return data