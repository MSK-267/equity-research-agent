"""Monte Carlo DCF calibrated on the backtest's measured forecast errors.

The bear/base/bull cases in models.dcf move only terminal growth, WACC and
buybacks, all in the same direction, and keep the five-year revenue and margin
forecasts fixed. Here every draw instead:

1. Resamples one real past forecast case from the backtest and applies its
   errors to the current projection: revenue is multiplied by
   exp(log(actual / forecast)) and the net margin shifted by
   (actual - forecast), for years 1, 2 and 3 (year 3's error carries on to
   years 4 and 5). Drawing a whole case keeps the observed correlation between
   revenue and margin misses and across years. Free cash flow depends on the
   projection only through revenue and net margin (models.three_statement_model),
   so these two paths carry all of the forecast uncertainty.
2. Draws WACC from Normal(wacc, wacc_sd) and terminal growth from
   Uniform(g - h, g + h), a probabilistic version of the bear/bull ranges,
   keeping WACC at least `min_spread` above terminal growth.

With no forecast errors and no WACC/growth spread it reproduces
models.dcf.run_dcf's base price exactly (tested).
"""

import logging
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

HORIZONS = (1, 2, 3)


@dataclass
class ErrorCases:
    """Observed forecast errors, one row per past forecast case."""
    rev_log_error: np.ndarray       # (n, 3): log(actual / forecast) revenue, years 1-3
    margin_error: np.ndarray        # (n, 3): actual - forecast net margin, years 1-3
    company: np.ndarray             # (n,): ticker of each case, for leave-one-company-out checks
    source: str = ""

    def __len__(self):
        return len(self.company)

    def subset(self, mask: np.ndarray) -> "ErrorCases":
        return ErrorCases(self.rev_log_error[mask], self.margin_error[mask], self.company[mask], self.source)


def load_error_cases(forecasts_csv: str, variant: str = "ratio_baseline") -> ErrorCases:
    """Read a backtest forecasts.csv and keep cases with all three realized years.

    The ratio model's errors are used by default: it is the forecast the DCF
    projects, and it needs no LLM calls to backtest.
    """
    fc = pd.read_csv(forecasts_csv)
    fc = fc[(fc["variant"] == variant) & fc["metric"].isin(["revenue", "net_margin"])]
    if "condition" in fc:
        fc = fc[fc["condition"] == fc["condition"].iloc[0]]  # identical baseline rows per condition
    fc = fc.drop_duplicates(["ticker", "asof_year", "horizon", "metric"])
    rev = fc[fc["metric"] == "revenue"]
    rev = rev[(rev["predicted"] > 0) & (rev["actual"] > 0)]
    rev_err = np.log(rev["actual"] / rev["predicted"])
    mar = fc[fc["metric"] == "net_margin"]
    mar_err = mar["actual"] - mar["predicted"]

    r = rev.assign(err=rev_err.values).pivot_table(index=["ticker", "asof_year"], columns="horizon", values="err")
    m = mar.assign(err=mar_err.values).pivot_table(index=["ticker", "asof_year"], columns="horizon", values="err")
    r.columns = [f"{int(h)}_rev" for h in r.columns]
    m.columns = [f"{int(h)}_mar" for h in m.columns]
    cols_r = [f"{h}_rev" for h in HORIZONS]
    cols_m = [f"{h}_mar" for h in HORIZONS]
    if not set(cols_r) <= set(r.columns) or not set(cols_m) <= set(m.columns):
        raise ValueError(f"{forecasts_csv}: no cases with all three realized years")
    both = r[cols_r].join(m[cols_m], how="inner").dropna()
    if both.empty:
        raise ValueError(f"{forecasts_csv}: no cases with all three realized years")
    return ErrorCases(
        rev_log_error=both[cols_r].to_numpy(float),
        margin_error=both[cols_m].to_numpy(float),
        company=both.index.get_level_values(0).to_numpy(),
        source=os.path.basename(os.path.dirname(os.path.abspath(forecasts_csv))),
    )


def _year_errors(cases: ErrorCases, idx: np.ndarray, years: int):
    """Errors for projection years 1..years: year h>3 reuses year 3."""
    cols = [min(t, len(HORIZONS)) - 1 for t in range(1, years + 1)]
    return cases.rev_log_error[idx][:, cols], cases.margin_error[idx][:, cols]


def simulate_prices(
    revenue: np.ndarray,            # (years,) projected revenue
    net_margin: np.ndarray,         # (years,) projected net margin
    assumptions: dict,
    wacc: float,
    terminal_growth: float,
    shares_outstanding: float,
    net_debt: float,
    annual_share_reduction: float,
    cases: ErrorCases = None,
    n_sims: int = 10_000,
    wacc_sd: float = 0.01,
    tg_halfwidth: float = 0.01,
    min_spread: float = 0.01,
    seed: int = 0,
) -> dict:
    """Simulated implied share prices; returns the draws and what was varied."""
    rng = np.random.default_rng(seed)
    years = len(revenue)

    if cases is not None and len(cases):
        idx = rng.integers(0, len(cases), size=n_sims)
        rev_err, mar_err = _year_errors(cases, idx, years)
    else:
        rev_err = np.zeros((n_sims, years))
        mar_err = np.zeros((n_sims, years))

    rev = revenue[None, :] * np.exp(rev_err)                       # (n_sims, years)
    nm = net_margin[None, :] + mar_err

    da = assumptions.get("da_pct_revenue", 0.03)
    capex = assumptions.get("capex_pct_revenue", 0.04)
    nwc_level = assumptions.get("nwc_pct_revenue")
    last_rev = assumptions.get("last_historical_revenue")
    if nwc_level is not None and last_rev is not None:
        prev = np.concatenate([np.full((n_sims, 1), float(last_rev)), rev[:, :-1]], axis=1)
        nwc_change = nwc_level * (rev - prev)
    else:
        nwc_change = rev * assumptions.get("nwc_change_pct_revenue", 0.01)
    fcf = rev * nm + rev * da - rev * capex - nwc_change

    g = terminal_growth + rng.uniform(-tg_halfwidth, tg_halfwidth, n_sims) if tg_halfwidth else np.full(n_sims, terminal_growth)
    w = wacc + rng.normal(0.0, wacc_sd, n_sims) if wacc_sd else np.full(n_sims, wacc)
    floored = w < g + min_spread
    w = np.maximum(w, g + min_spread)

    t = np.arange(1, years + 1)
    disc = (1 + w[:, None]) ** t[None, :]
    pv = (fcf / disc).sum(axis=1)
    tv = fcf[:, -1] * (1 + g) / (w - g)
    ev = pv + tv / disc[:, -1]
    future_shares = shares_outstanding * (1 - annual_share_reduction) ** years
    prices = (ev - net_debt) / future_shares

    return {"prices": prices, "wacc": w, "terminal_growth": g, "floored_share": float(floored.mean())}


def run_monte_carlo_dcf(
    projected_income: pd.DataFrame,
    assumptions: dict,
    wacc: float,
    terminal_growth: float,
    shares_outstanding: float,
    net_debt: float = 0.0,
    annual_share_reduction: float = 0.0,
    cases: ErrorCases = None,
    market_price: float = None,
    n_sims: int = 10_000,
    wacc_sd: float = 0.01,
    tg_halfwidth: float = 0.01,
    min_spread: float = 0.01,
    seed: int = 0,
) -> dict:
    """Summary of the simulated fair-value distribution (no raw draws, so it
    stays small enough to pass to the report writer)."""
    sim = simulate_prices(
        projected_income["Total Revenue"].to_numpy(float),
        projected_income["Net Margin"].to_numpy(float),
        assumptions, wacc, terminal_growth, shares_outstanding, net_debt,
        annual_share_reduction, cases, n_sims, wacc_sd, tg_halfwidth, min_spread, seed,
    )
    p = sim["prices"]
    q = np.percentile(p, [5, 10, 25, 50, 75, 90, 95])
    out = {
        "n_sims": n_sims,
        "median": float(q[3]),
        "mean": float(p.mean()),
        "p5": float(q[0]), "p10": float(q[1]), "p25": float(q[2]),
        "p75": float(q[4]), "p90": float(q[5]), "p95": float(q[6]),
        "share_negative": float((p < 0).mean()),
        "calibration_cases": len(cases) if cases is not None else 0,
        "calibration_companies": int(len(set(cases.company))) if cases is not None and len(cases) else 0,
        "calibration_source": cases.source if cases is not None else "none",
        "wacc_sd": wacc_sd,
        "terminal_growth_range": [terminal_growth - tg_halfwidth, terminal_growth + tg_halfwidth],
        "wacc_floor_share": sim["floored_share"],
        "seed": seed,
    }
    if market_price:
        out["market_price"] = float(market_price)
        out["prob_above_market"] = float((p > market_price).mean())
    return out


def load_default_cases():
    """Calibration cases from config.MC_CALIBRATION_FILE, or None if missing/unreadable."""
    from config import MC_CALIBRATION_FILE

    path = MC_CALIBRATION_FILE
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path)
    if not os.path.exists(path):
        logger.info(f"[monte-carlo] no calibration file at {path}; skipping simulation")
        return None
    try:
        cases = load_error_cases(path)
    except Exception as e:  # a bad file should never break a valuation
        logger.warning(f"[monte-carlo] could not read calibration file {path}: {e}")
        return None
    return cases if len(cases) >= 20 else None
