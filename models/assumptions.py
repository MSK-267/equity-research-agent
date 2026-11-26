"""Ratio-derived projection assumptions (the "baseline" before any LLM input).

This logic used to live inside the orchestrator's BUILD_PROJECTIONS step. It
lives here so that the live app and the backtest build assumptions in exactly
the same way: any difference the backtest measures then comes from the LLM
analyst layer, not from two copies of the baseline drifting apart.
"""

import logging

import pandas as pd

from config import DEFAULT_TERMINAL_GROWTH_RATE

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# Guardrails on projection assumptions.
# The "forward" growth figure is the most recent year's YoY growth, not a
# multi-year forward estimate. For boom-stocks (NVDA during AI, energy firms
# during oil spikes) this can be 100%+ and would drive revenue to trillions
# by Y5 if left unchecked.
# ----------------------------------------------------------------------
HARD_GROWTH_CEILING = 0.40  # 40% absolute ceiling on near-term growth
MARGIN_PEAK_MULTIPLE = 1.2  # cap _last at _avg x 1.2 to tame cyclical peaks


def _cap_forward_growth(raw_forward: float, cagr: float) -> float:
    """Cap a forward revenue growth estimate.

    Rules:
        1. Never exceed HARD_GROWTH_CEILING (40%).
        2. Never exceed max(CAGR x 2, CAGR + 10%) - if the forward estimate
           is wildly above historical trend, it's a temporary spike.
    """
    if raw_forward is None or not pd.notna(raw_forward) or raw_forward <= 0:
        return None
    relative_ceiling = None
    if cagr is not None and pd.notna(cagr):
        relative_ceiling = max(cagr * 2, cagr + 0.10)
    capped = raw_forward
    if relative_ceiling is not None:
        capped = min(capped, relative_ceiling)
    capped = min(capped, HARD_GROWTH_CEILING)
    return capped


def _capped_margin(ratios: dict, name: str, default: float) -> float:
    """Return a margin assumption, capping _last at _avg x MARGIN_PEAK_MULTIPLE.

    If both _last and _avg exist, returns min(_last, _avg x 1.2).
    This uses recent cost structure for stable firms (AAPL), but caps
    cyclical peaks for firms like NVDA or XOM. Asymmetric: we cap the
    upside but don't floor the downside, because peaks mean-revert more
    reliably than troughs in a 4-year observation window.
    """
    last = ratios.get(f"{name}_last")
    avg = ratios.get(f"{name}_avg")
    last_ok = last is not None and pd.notna(last)
    avg_ok = avg is not None and pd.notna(avg)

    if last_ok and avg_ok:
        cap = avg * MARGIN_PEAK_MULTIPLE
        result = min(last, cap)
        if last > cap:
            logger.info(
                f"[assumptions] {name}: _last={last:.4f} exceeds _avgx{MARGIN_PEAK_MULTIPLE} "
                f"({cap:.4f}); capping to avoid locking in a cyclical peak."
            )
        return float(result)
    if last_ok:
        return float(last)
    if avg_ok:
        return float(avg)
    return default


def _choose_growth_high(
    fwd_growth_capped: float,
    fwd_growth_raw: float,
    hist_last: float,
    cagr: float,
    base_growth: float,
) -> tuple:
    """Pick the near-term growth rate for the two-stage fade.

    Priority:
      1. Capped forward estimate (if positive)
      2. Last-year historical growth (capped at HARD_GROWTH_CEILING, if positive)
      3. Base growth (already capped CAGR) - last resort

    Always returns a (value, source_label) tuple; value is never None.
    """
    if fwd_growth_capped is not None and fwd_growth_capped > 0:
        return fwd_growth_capped, "forward_estimate"

    if hist_last is not None and pd.notna(hist_last) and hist_last > 0:
        return min(hist_last, HARD_GROWTH_CEILING), "historical_last_year"

    return base_growth, "base_growth_fallback"


def build_base_assumptions(
    ratios: dict,
    forward_growth: float = None,
    last_historical_revenue: float = None,
) -> tuple[dict, str]:
    """Build the ratio-derived assumption dict used before the LLM analyst layer.

    Args:
        ratios: output of compute_historical_ratios().
        forward_growth: the data provider's "revenueGrowth" figure (most
            recent YoY growth). None if unavailable.
        last_historical_revenue: most recent fiscal year's revenue, used by
            the NWC level model in project_free_cash_flow().

    Returns:
        (assumptions, growth_high_source)
    """
    cagr = ratios.get("revenue_growth_cagr")
    base_growth = ratios.get("revenue_growth_avg", 0.05)
    if base_growth is not None and pd.notna(base_growth) and base_growth > HARD_GROWTH_CEILING:
        logger.info(
            f"[assumptions] base revenue_growth (CAGR) {base_growth:.4f} "
            f"exceeds hard ceiling; capping to {HARD_GROWTH_CEILING}"
        )
        base_growth = HARD_GROWTH_CEILING

    gm = _capped_margin(ratios, "gross_margin", 0.40)
    om = _capped_margin(ratios, "operating_margin", 0.20)
    nm = _capped_margin(ratios, "net_margin", 0.12)

    fwd_growth_capped = _cap_forward_growth(forward_growth, cagr)
    growth_high, source = _choose_growth_high(
        fwd_growth_capped=fwd_growth_capped,
        fwd_growth_raw=forward_growth,
        hist_last=ratios.get("revenue_growth_last"),
        cagr=cagr,
        base_growth=base_growth,
    )
    if forward_growth is not None and fwd_growth_capped is not None and \
            abs(forward_growth - fwd_growth_capped) > 1e-6:
        logger.info(
            f"[assumptions] forward growth capped: raw={forward_growth:.4f} "
            f"-> used={fwd_growth_capped:.4f} (CAGR={cagr})"
        )
    logger.info(f"[assumptions] revenue_growth_high = {growth_high:.4f} (source: {source})")

    assumptions = {
        "revenue_growth": base_growth,
        # Two-stage fade
        "revenue_growth_high": growth_high,
        "revenue_growth_terminal": DEFAULT_TERMINAL_GROWTH_RATE,
        # Margins - peak-capped
        "gross_margin": gm,
        "operating_margin": om,
        "net_margin": nm,
        "tax_rate": 0.21,
        # Structural ratios - recency-weighted avg
        "da_pct_revenue": ratios.get("da_pct_revenue_avg", 0.03),
        "capex_pct_revenue": ratios.get("capex_pct_revenue_avg", 0.04),
        # NWC level-based model
        "nwc_pct_revenue": ratios.get("nwc_pct_revenue_avg"),
        "last_historical_revenue": last_historical_revenue,
    }
    return assumptions, source
