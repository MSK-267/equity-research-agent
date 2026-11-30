"""Are the Monte Carlo DCF's forecast intervals honest? Leave-one-company-out coverage.

The Monte Carlo DCF (models/monte_carlo.py) widens the revenue and net-margin
forecasts by resampling past forecast errors. For those intervals to mean what
they say, an 80% interval should contain the realized value about 80% of the
time on companies the errors were NOT drawn from.

For each company, intervals are built only from the other companies' errors,
then checked against that company's own realized results.

Usage:
    python -m backtest.mc_coverage backtest/results_baseline
Writes mc_coverage.md and mc_coverage.csv into that folder.
"""

import argparse
import os

import numpy as np
import pandas as pd

from backtest.analyze import wilson
from models.monte_carlo import HORIZONS, ErrorCases, load_error_cases

LEVELS = (0.5, 0.8, 0.9)


def loco_coverage(cases: ErrorCases, levels=LEVELS) -> pd.DataFrame:
    rows = []
    companies = np.unique(cases.company)
    metrics = {"revenue": cases.rev_log_error, "net_margin": cases.margin_error}
    for metric, err in metrics.items():
        for j, h in enumerate(HORIZONS):
            for level in levels:
                lo_q, hi_q = 100 * (1 - level) / 2, 100 * (1 + level) / 2
                hits = 0
                n = 0
                widths = []
                for co in companies:
                    own = cases.company == co
                    ref = err[~own, j]
                    if len(ref) < 10:
                        continue
                    lo, hi = np.percentile(ref, [lo_q, hi_q])
                    vals = err[own, j]
                    hits += int(((vals >= lo) & (vals <= hi)).sum())
                    n += len(vals)
                    widths.append(hi - lo)
                rate, ci_lo, ci_hi = wilson(hits, n)
                rows.append({
                    "metric": metric, "horizon": h, "nominal": level, "n": n,
                    "coverage": rate, "ci_low": ci_lo, "ci_high": ci_hi,
                    "mean_width": float(np.mean(widths)) if widths else np.nan,
                })
    return pd.DataFrame(rows)


def report(results_dir: str) -> str:
    cases = load_error_cases(os.path.join(results_dir, "forecasts.csv"))
    cov = loco_coverage(cases)
    cov.to_csv(os.path.join(results_dir, "mc_coverage.csv"), index=False)
    shown = cov.assign(
        nominal=(cov["nominal"] * 100).round().astype(int).astype(str) + "%",
        coverage=(cov["coverage"] * 100).round(1),
        ci=[f"{lo * 100:.0f}-{hi * 100:.0f}%" for lo, hi in zip(cov["ci_low"], cov["ci_high"])],
        mean_width=np.where(cov["metric"] == "revenue",
                            (100 * cov["mean_width"]).round(1).astype(str) + " log-pts",
                            (100 * cov["mean_width"]).round(1).astype(str) + " pp"),
    )[["metric", "horizon", "nominal", "n", "coverage", "ci", "mean_width"]]
    text = "\n".join([
        "# Monte Carlo interval coverage (leave one company out)",
        "",
        f"{len(cases)} forecast cases from {len(set(cases.company))} companies "
        f"(ratio-model errors, `{os.path.basename(os.path.abspath(results_dir))}`).",
        "For each company, intervals come from the other companies' errors only. "
        "`coverage` = % of that company's realized values inside the interval; it should be near `nominal`. "
        "Wilson 95% CIs treat cases as independent, so they are somewhat too narrow "
        "(cases from one company are correlated).",
        "",
        shown.to_markdown(index=False),
        "",
    ])
    with open(os.path.join(results_dir, "mc_coverage.md"), "w") as f:
        f.write(text)
    return text


def main(argv=None):
    p = argparse.ArgumentParser(description="Leave-one-company-out coverage of Monte Carlo intervals.")
    p.add_argument("results_dir", nargs="?",
                   default=os.path.join(os.path.dirname(__file__), "results_baseline"))
    args = p.parse_args(argv)
    print(report(args.results_dir))


if __name__ == "__main__":
    main()
