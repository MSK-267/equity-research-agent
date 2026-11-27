"""Three-statement financial model: projects income statement, balance sheet, cash flow.

VERSION: v3-twostage-fix-2026-04
"""

import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# Sanity bounds - ratios outside these ranges almost always indicate a
# data-quality problem (wrong column picked up, sign error, temporary
# spike). We clip to the bound and log a warning so the DCF doesn't
# produce a catastrophic result silently.
# ----------------------------------------------------------------------
RATIO_BOUNDS = {
    "nwc_pct_revenue":     (-0.25, 0.30),   # operating NWC as % of revenue
    "da_pct_revenue":      (0.00,  0.15),
    "capex_pct_revenue":   (0.00,  0.25),
    "gross_margin":        (-0.20, 0.90),
    "operating_margin":    (-0.30, 0.70),
    "net_margin":          (-0.30, 0.60),
    "ebitda_margin":       (-0.20, 0.75),
}


def _recency_weighted_mean(series: pd.Series) -> float:
    """Compute a weighted mean that favours recent data points.

    Weights: most recent gets n, next gets n-1, … oldest gets 1.
    For 4 years of data the weights are [1, 2, 3, 4] (oldest→newest).
    """
    n = len(series)
    if n == 0:
        return np.nan
    weights = np.arange(1, n + 1, dtype=float)
    return float(np.average(series.values, weights=weights))


def _cagr_rate(start: float, end: float, periods: int) -> float:
    """Calculate CAGR given start/end values and number of periods."""
    if start <= 0 or end <= 0 or periods <= 0:
        return np.nan
    return (end / start) ** (1 / periods) - 1


def _clip_ratio(name: str, value: float) -> float:
    """Clip a ratio to its sanity bounds and warn if it gets clipped."""
    if value is None or pd.isna(value):
        return value
    bounds = RATIO_BOUNDS.get(name)
    if not bounds:
        return value
    lo, hi = bounds
    if value < lo:
        logger.warning(f"[ratios-v3] {name}={value:.4f} below lower bound {lo}; clipping.")
        return lo
    if value > hi:
        logger.warning(f"[ratios-v3] {name}={value:.4f} above upper bound {hi}; clipping.")
        return hi
    return value


def _first_present_column(df: pd.DataFrame, candidates: list) -> str:
    """Return the first column from candidates that exists in df, else None."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def latest_value(df: pd.DataFrame, column: str, default=0.0):
    """Most recent non-missing value of a statement line, whatever the row order.

    Statement rows are fiscal periods. FMP returns them oldest-first and the
    yfinance fallback newest-first, so reading iloc[0] or iloc[-1] directly
    picks the wrong year for one of the two sources. Sorting by date first
    makes "latest" mean latest for both.
    """
    if df is None or column not in getattr(df, "columns", []):
        return default
    series = df[column].dropna()
    if series.empty:
        return default
    return float(series.sort_index().iloc[-1])


def compute_historical_ratios(income: pd.DataFrame, balance: pd.DataFrame, cash_flow: pd.DataFrame = None) -> dict:
    """Derive key ratios from historical statements to use as projection assumptions.

    Margins use most-recent-year values (they're sticky); growth uses CAGR (smoothed);
    structural ratios (D&A, CapEx, NWC level) use recency-weighted averages.
    All ratios are clipped to sensible bounds (see RATIO_BOUNDS).
    """
    logger.info("[ratios-v3] compute_historical_ratios called")
    ratios = {}

    # Revenue growth - CAGR instead of YoY average.
    if "Total Revenue" in income.columns:
        rev = income["Total Revenue"].dropna().sort_index()
        if len(rev) >= 2:
            periods = len(rev) - 1
            cagr = _cagr_rate(float(rev.iloc[0]), float(rev.iloc[-1]), periods)
            growths = rev.pct_change().dropna()
            ratios["revenue_growth_avg"] = cagr if pd.notna(cagr) else _recency_weighted_mean(growths)
            ratios["revenue_growth_cagr"] = cagr
            ratios["revenue_growth_yoy_weighted"] = _recency_weighted_mean(growths)
            ratios["revenue_growth_last"] = float(growths.iloc[-1])

    # Margins - keep both _avg and _last. Orchestrator decides blending.
    for margin_name, numerator in [
        ("gross_margin", "Gross Profit"),
        ("operating_margin", "Operating Income"),
        ("net_margin", "Net Income"),
    ]:
        if numerator in income.columns and "Total Revenue" in income.columns:
            margin = (income[numerator] / income["Total Revenue"]).dropna().sort_index()
            if len(margin) > 0:
                ratios[f"{margin_name}_avg"] = _clip_ratio(margin_name, _recency_weighted_mean(margin))
                ratios[f"{margin_name}_last"] = _clip_ratio(margin_name, float(margin.iloc[-1]))

    # EBITDA margin
    if "EBITDA" in income.columns and "Total Revenue" in income.columns:
        ebitda_m = (income["EBITDA"] / income["Total Revenue"]).dropna().sort_index()
        if len(ebitda_m) > 0:
            ratios["ebitda_margin_avg"] = _clip_ratio("ebitda_margin", _recency_weighted_mean(ebitda_m))
            ratios["ebitda_margin_last"] = _clip_ratio("ebitda_margin", float(ebitda_m.iloc[-1]))

    # D&A / CapEx from cash flow statement.
    if cash_flow is not None and "Total Revenue" in income.columns:
        rev_sorted = income["Total Revenue"].dropna().sort_index()

        da_col = _first_present_column(cash_flow, ["Depreciation And Amortization", "Depreciation & Amortization"])
        if da_col:
            da = cash_flow[da_col].dropna().sort_index()
            common = rev_sorted.index.intersection(da.index)
            if len(common) > 0:
                da_pct = (da.loc[common].abs() / rev_sorted.loc[common]).dropna().sort_index()
                ratios["da_pct_revenue_avg"] = _clip_ratio("da_pct_revenue", _recency_weighted_mean(da_pct))
                ratios["da_pct_revenue_last"] = _clip_ratio("da_pct_revenue", float(da_pct.iloc[-1]))

        capex_col = _first_present_column(cash_flow, ["Capital Expenditure", "Capital Expenditures"])
        if capex_col:
            capex = cash_flow[capex_col].dropna().sort_index()
            common = rev_sorted.index.intersection(capex.index)
            if len(common) > 0:
                capex_pct = (capex.loc[common].abs() / rev_sorted.loc[common]).dropna().sort_index()
                ratios["capex_pct_revenue_avg"] = _clip_ratio("capex_pct_revenue", _recency_weighted_mean(capex_pct))
                ratios["capex_pct_revenue_last"] = _clip_ratio("capex_pct_revenue", float(capex_pct.iloc[-1]))

        # Share buybacks - used to project declining share count
        buyback_col = _first_present_column(cash_flow, ["Repurchase Of Capital Stock", "Common Stock Repurchased"])
        if buyback_col:
            buybacks = cash_flow[buyback_col].dropna().sort_index().abs()
            if len(buybacks) > 0:
                ratios["annual_buyback_avg"] = float(buybacks.mean())
                ratios["annual_buyback_last"] = float(buybacks.iloc[-1])

    # Operating NWC as LEVEL - exclude cash, ST investments, current debt.
    if balance is not None and "Total Revenue" in income.columns:
        rev_sorted = income["Total Revenue"].dropna().sort_index()

        ca_col = _first_present_column(balance, ["Current Assets", "Total Current Assets"])
        cl_col = _first_present_column(balance, ["Current Liabilities", "Total Current Liabilities"])
        cash_col = _first_present_column(balance, ["Cash And Cash Equivalents", "Cash Financial", "Cash"])
        st_inv_col = _first_present_column(balance, ["Other Short Term Investments", "Short Term Investments"])
        cur_debt_col = _first_present_column(balance, [
            "Current Debt And Capital Lease Obligation",
            "Current Debt",
            "Short Long Term Debt",
            "Commercial Paper",
        ])

        nwc_series = None

        if ca_col and cl_col:
            ca = balance[ca_col].fillna(0)
            cl = balance[cl_col].fillna(0)
            cash = balance[cash_col].fillna(0) if cash_col else pd.Series(0, index=ca.index)
            st_inv = balance[st_inv_col].fillna(0) if st_inv_col else pd.Series(0, index=ca.index)
            cur_debt = balance[cur_debt_col].fillna(0) if cur_debt_col else pd.Series(0, index=cl.index)

            op_ca = ca - cash - st_inv
            op_cl = cl - cur_debt
            common = op_ca.index.intersection(op_cl.index)
            if len(common) > 0:
                nwc_series = (op_ca.loc[common] - op_cl.loc[common]).sort_index()
        else:
            # Fallback: AR + Inv − AP (operating-NWC by construction)
            ar_col = _first_present_column(balance, ["Accounts Receivable", "Receivables"])
            inv_col = _first_present_column(balance, ["Inventory"])
            ap_col = _first_present_column(balance, ["Accounts Payable", "Payables"])
            if ar_col and ap_col:
                ar = balance[ar_col].fillna(0)
                inv = balance[inv_col].fillna(0) if inv_col else pd.Series(0, index=ar.index)
                ap = balance[ap_col].fillna(0)
                common = ar.index.intersection(ap.index)
                if len(common) > 0:
                    nwc_series = (ar.loc[common] + inv.loc[common] - ap.loc[common]).sort_index()

        if nwc_series is not None and len(nwc_series) > 0:
            common = rev_sorted.index.intersection(nwc_series.index)
            if len(common) > 0:
                nwc_pct = (nwc_series.loc[common] / rev_sorted.loc[common]).dropna().sort_index()
                if len(nwc_pct) > 0:
                    ratios["nwc_pct_revenue_avg"] = _clip_ratio(
                        "nwc_pct_revenue", _recency_weighted_mean(nwc_pct)
                    )
                    ratios["nwc_pct_revenue_last"] = _clip_ratio(
                        "nwc_pct_revenue", float(nwc_pct.iloc[-1])
                    )

    return ratios


def project_income_statement(
    historical_income: pd.DataFrame,
    assumptions: dict,
    years: int = 5,
) -> pd.DataFrame:
    """Project income statement forward using assumptions dict.

    Supports two-stage growth (revenue_growth_high → revenue_growth_terminal)
    and margin expansion (starting margin → *_margin_terminal) via linear
    interpolation across the projection period.

    assumptions keys:
        revenue_growth: float - fallback flat growth rate
        revenue_growth_high: float - near-term growth
        revenue_growth_terminal: float - long-run growth
        gross_margin / operating_margin / net_margin: starting margins
        *_margin_terminal: optional terminal margins
        tax_rate: float (default 0.21)
    """
    hist = historical_income.sort_index()
    last_rev = float(hist["Total Revenue"].iloc[-1])

    gross_margin = assumptions.get("gross_margin", 0.40)
    op_margin = assumptions.get("operating_margin", 0.20)
    net_margin = assumptions.get("net_margin", 0.12)
    tax_rate = assumptions.get("tax_rate", 0.21)

    gross_margin_terminal = assumptions.get("gross_margin_terminal") or gross_margin
    op_margin_terminal = assumptions.get("operating_margin_terminal") or op_margin
    net_margin_terminal = assumptions.get("net_margin_terminal") or net_margin

    growth_high = assumptions.get("revenue_growth_high", None)
    growth_terminal = assumptions.get("revenue_growth_terminal", 0.03)
    growth_flat = assumptions.get("revenue_growth", 0.05)

    projections = []
    rev = last_rev
    for i in range(1, years + 1):
        t = (i - 1) / (years - 1) if years > 1 else 0.0

        if growth_high is not None and years > 1:
            rev_growth = growth_high * (1 - t) + growth_terminal * t
        else:
            rev_growth = growth_flat

        gm = gross_margin * (1 - t) + gross_margin_terminal * t
        om = op_margin * (1 - t) + op_margin_terminal * t
        nm = net_margin * (1 - t) + net_margin_terminal * t

        rev *= (1 + rev_growth)
        proj = {
            "Year": f"Proj Y{i}",
            "Total Revenue": rev,
            "Revenue Growth": rev_growth,
            "Gross Profit": rev * gm,
            "Gross Margin": gm,
            "Operating Income": rev * om,
            "Operating Margin": om,
            "Pre-Tax Income": rev * om,
            "Tax Provision": rev * om * tax_rate,
            "Net Income": rev * nm,
            "Net Margin": nm,
        }
        projections.append(proj)

    return pd.DataFrame(projections).set_index("Year")


def project_free_cash_flow(
    projected_income: pd.DataFrame,
    assumptions: dict,
) -> pd.DataFrame:
    """Estimate FCF from projected income statement.

    Uses Net Income (not NOPAT) so non-operating income flows through.

    NWC handling:
        Preferred: pass `nwc_pct_revenue` (NWC level as % of revenue) and
            `last_historical_revenue`. FCF change = nwc_pct × ΔRevenue.
        Fallback: pass `nwc_change_pct_revenue` (legacy flow-based).

    assumptions keys:
        da_pct_revenue, capex_pct_revenue: float
        nwc_pct_revenue, last_historical_revenue: preferred NWC level model
        nwc_change_pct_revenue: legacy fallback
    """
    da_pct = assumptions.get("da_pct_revenue", 0.03)
    capex_pct = assumptions.get("capex_pct_revenue", 0.04)

    nwc_level_pct = assumptions.get("nwc_pct_revenue", None)
    last_hist_rev = assumptions.get("last_historical_revenue", None)
    legacy_nwc_pct = assumptions.get("nwc_change_pct_revenue", 0.01)

    use_level_model = nwc_level_pct is not None and last_hist_rev is not None

    rows = []
    prev_rev = last_hist_rev if use_level_model else None

    for idx, row in projected_income.iterrows():
        rev = row["Total Revenue"]
        net_income = row["Net Income"]
        da = rev * da_pct
        capex = rev * capex_pct

        if use_level_model:
            delta_rev = rev - prev_rev
            nwc_change = nwc_level_pct * delta_rev
            prev_rev = rev
        else:
            nwc_change = rev * legacy_nwc_pct

        fcf = net_income + da - capex - nwc_change
        rows.append({
            "Year": idx,
            "Net Income": net_income,
            "D&A": da,
            "CapEx": -capex,
            "NWC Change": -nwc_change,
            "Free Cash Flow": fcf,
        })

    return pd.DataFrame(rows).set_index("Year")