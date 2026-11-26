"""Discounted Cash Flow valuation."""

import pandas as pd
from config import DEFAULT_TERMINAL_GROWTH_RATE, DEFAULT_DISCOUNT_RATE


def run_dcf(
    fcf_projections: pd.DataFrame,
    wacc: float = DEFAULT_DISCOUNT_RATE,
    terminal_growth: float = DEFAULT_TERMINAL_GROWTH_RATE,
    shares_outstanding: float = 1.0,
    net_debt: float = 0.0,
    annual_share_reduction: float = 0.0,
) -> dict:
    """Run a DCF on projected free cash flows.

    Args:
        annual_share_reduction: annual % decrease in share count from buybacks
            (e.g. 0.03 means shares decline 3% per year)

    Returns dict with enterprise value, equity value, and implied share price
    for base / bull / bear cases.
    """
    fcfs = fcf_projections["Free Cash Flow"].values
    n = len(fcfs)

    # Project shares outstanding at end of projection period
    future_shares = shares_outstanding * (1 - annual_share_reduction) ** n

    # Discount projected FCFs
    discount_factors = [(1 + wacc) ** i for i in range(1, n + 1)]
    pv_fcfs = [fcf / df for fcf, df in zip(fcfs, discount_factors)]

    # Terminal value (Gordon growth)
    terminal_fcf = fcfs[-1] * (1 + terminal_growth)
    terminal_value = terminal_fcf / (wacc - terminal_growth)
    pv_terminal = terminal_value / discount_factors[-1]

    enterprise_value = sum(pv_fcfs) + pv_terminal
    equity_value = enterprise_value - net_debt
    implied_price = equity_value / future_shares if future_shares else 0

    # Bull / Bear scenarios
    # Vary terminal growth ±1%, WACC ±1.5%, and share reduction ±1%
    def scenario(tg_adj, wacc_adj, sr_adj=0.0):
        tg = terminal_growth + tg_adj
        w = wacc + wacc_adj
        sr = annual_share_reduction + sr_adj
        if w <= tg:
            return None  # invalid
        fs = shares_outstanding * (1 - sr) ** n
        tf = fcfs[-1] * (1 + tg)
        tv = tf / (w - tg)
        dfs = [(1 + w) ** i for i in range(1, n + 1)]
        pvs = [f / d for f, d in zip(fcfs, dfs)]
        pv_tv = tv / dfs[-1]
        ev = sum(pvs) + pv_tv
        eq = ev - net_debt
        return eq / fs if fs else 0

    return {
        "enterprise_value": enterprise_value,
        "equity_value": equity_value,
        "implied_share_price": implied_price,
        "pv_fcfs": pv_fcfs,
        "pv_terminal_value": pv_terminal,
        "terminal_value": terminal_value,
        "wacc": wacc,
        "terminal_growth": terminal_growth,
        "shares_today": shares_outstanding,
        "shares_projected": future_shares,
        "annual_share_reduction": annual_share_reduction,
        "bull_price": scenario(0.01, -0.015, 0.01),
        "bear_price": scenario(-0.01, 0.015, -0.01),
        "base_price": implied_price,
    }