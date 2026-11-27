"""Statistical analysis of a backtest run.

Usage:
    python -m backtest.analyze backtest/results [--boot 5000] [--seed 0]

Writes summary.md, errors.csv and figures/ into the results folder.

Error measures
  revenue  100 x |ln(predicted / actual)|. Symmetric, scale-free, roughly the
           percentage error for small errors.
  margins  100 x |predicted - actual|, in percentage points.

Inference
  Forecasts for the same company are correlated (several as-of years and
  horizons share one business), so rows are not independent. Confidence
  intervals therefore come from a cluster bootstrap that resamples whole
  companies, and the signed-rank test is run on one averaged difference per
  company. p-values in the main comparison are Holm-adjusted across the
  metric x horizon x threshold family.
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

VARIANTS = ["naive", "ratio_baseline", "llm_medium", "llm_high", "llm_medium_fixed", "llm_high_fixed"]
LLM_VARIANTS = VARIANTS[2:]
ANCHOR_VALUE = 0.28  # the example value in the app's original proposal prompt
VARIANT_LABELS = {
    "naive": "Naive (no change)",
    "ratio_baseline": "Ratio model (no LLM)",
    "llm_medium": "LLM overrides, medium+",
    "llm_high": "LLM overrides, high only",
    "llm_medium_fixed": "LLM medium+, fixed prompt",
    "llm_high_fixed": "LLM high only, fixed prompt",
}
METRIC_LABELS = {
    "revenue": "Revenue (abs. log error, %)",
    "gross_margin": "Gross margin (abs. error, pp)",
    "operating_margin": "Operating margin (abs. error, pp)",
    "net_margin": "Net margin (abs. error, pp)",
}
KEYS = ["ticker", "asof_year", "condition", "horizon", "metric"]
# Proposals that move less than this from the baseline are treated as "no change".
MIN_MOVE = 0.005


# ----------------------------------------------------------------------
# Errors
# ----------------------------------------------------------------------

def add_errors(fc: pd.DataFrame) -> pd.DataFrame:
    fc = fc.copy()
    rev = fc["metric"] == "revenue"
    ok = ~rev | ((fc["predicted"] > 0) & (fc["actual"] > 0))
    fc = fc[ok]
    rev = fc["metric"] == "revenue"
    fc["error"] = np.where(
        rev,
        100 * np.abs(np.log(fc["predicted"].clip(lower=1e-9) / fc["actual"].clip(lower=1e-9))),
        100 * np.abs(fc["predicted"] - fc["actual"]),
    )
    fc["signed_error"] = np.where(
        rev,
        100 * np.log(fc["predicted"].clip(lower=1e-9) / fc["actual"].clip(lower=1e-9)),
        100 * (fc["predicted"] - fc["actual"]),
    )
    return fc


def wide(errors: pd.DataFrame) -> pd.DataFrame:
    """One row per case x horizon x metric, one error column per variant."""
    return errors.pivot_table(index=KEYS, columns="variant", values="error").reset_index()


# ----------------------------------------------------------------------
# Inference helpers
# ----------------------------------------------------------------------

def cluster_bootstrap(values: np.ndarray, clusters: np.ndarray, B: int, rng) -> tuple:
    """Mean with a 95% percentile CI, resampling whole clusters (companies)."""
    values = np.asarray(values, float)
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    ids, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv)
    k = len(ids)
    draws = rng.integers(0, k, size=(B, k))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return values.mean(), *np.percentile(boot, [2.5, 97.5])


def per_company_wilcoxon(d: np.ndarray, clusters: np.ndarray) -> float:
    per = pd.Series(d).groupby(np.asarray(clusters)).mean()
    per = per[per.abs() > 1e-12]
    if len(per) < 6:
        return np.nan
    return float(stats.wilcoxon(per.values).pvalue)


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def wilson(successes: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return np.nan, np.nan, np.nan
    phat = successes / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return phat, centre - half, centre + half


# ----------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------

def accuracy_table(errors, B, rng):
    rows = []
    for (cond, metric, h, var), g in errors.groupby(["condition", "metric", "horizon", "variant"]):
        mean, lo, hi = cluster_bootstrap(g["error"].values, g["ticker"].values, B, rng)
        rows.append({"condition": cond, "metric": metric, "horizon": h, "variant": var,
                     "n": len(g), "companies": g["ticker"].nunique(),
                     "mean_error": mean, "ci_low": lo, "ci_high": hi,
                     "median_error": g["error"].median(),
                     "mean_bias": g["signed_error"].mean()})
    return pd.DataFrame(rows)


def comparison_table(w, challenger, reference, B, rng):
    """Paired difference challenger - reference (negative = challenger is more accurate)."""
    rows = []
    if challenger not in w or reference not in w:
        return pd.DataFrame()
    for (cond, metric, h), g in w.dropna(subset=[challenger, reference]).groupby(
            ["condition", "metric", "horizon"]):
        d = (g[challenger] - g[reference]).values
        changed = np.abs(d) > 1e-9
        mean, lo, hi = cluster_bootstrap(d, g["ticker"].values, B, rng)
        cmean, clo, chi = cluster_bootstrap(d[changed], g["ticker"].values[changed], B, rng)
        rows.append({
            "condition": cond, "metric": metric, "horizon": h,
            "challenger": challenger, "reference": reference,
            "n": len(d), "companies": g["ticker"].nunique(), "n_changed": int(changed.sum()),
            "mean_diff": mean, "ci_low": lo, "ci_high": hi,
            "mean_diff_changed": cmean, "changed_ci_low": clo, "changed_ci_high": chi,
            "share_better_when_changed": float((d[changed] < 0).mean()) if changed.any() else np.nan,
            "p_wilcoxon": per_company_wilcoxon(d, g["ticker"].values),
        })
    return pd.DataFrame(rows)


def calibration_table(props: pd.DataFrame) -> pd.DataFrame:
    """Does a proposal move the assumption toward what actually happened?"""
    if props.empty:
        return pd.DataFrame()
    p = props.dropna(subset=["proposed", "baseline", "realized"]).copy()
    p = p[np.abs(p["proposed"] - p["baseline"]) >= MIN_MOVE]
    if p.empty:
        return pd.DataFrame()
    p["toward_truth"] = np.sign(p["proposed"] - p["baseline"]) == np.sign(p["realized"] - p["baseline"])
    p["err_proposed"] = 100 * np.abs(p["proposed"] - p["realized"])
    p["err_baseline"] = 100 * np.abs(p["baseline"] - p["realized"])
    rows = []
    groups = list(p.groupby(["condition", "key", "confidence"])) + [
        ((c, "ALL KEYS", conf), g) for (c, conf), g in p.groupby(["condition", "confidence"])]
    for (cond, key, conf), g in groups:
        rate, lo, hi = wilson(int(g["toward_truth"].sum()), len(g))
        rows.append({"condition": cond, "key": key, "confidence": conf, "n": len(g),
                     "toward_truth": rate, "ci_low": lo, "ci_high": hi,
                     "mean_err_proposed": g["err_proposed"].mean(),
                     "mean_err_baseline": g["err_baseline"].mean()})
    out = pd.DataFrame(rows)
    order = {"high": 0, "medium": 1, "low": 2}
    return out.sort_values(["condition", "key", "confidence"], key=lambda s: s.map(order) if s.name == "confidence" else s)


def confidence_test(props: pd.DataFrame) -> dict:
    """Is 'high' more often right than 'medium'? Fisher's exact test, pooled keys."""
    p = props.dropna(subset=["proposed", "baseline", "realized"])
    p = p[np.abs(p["proposed"] - p["baseline"]) >= MIN_MOVE]
    out = {}
    for cond, g in p.groupby("condition"):
        right = np.sign(g["proposed"] - g["baseline"]) == np.sign(g["realized"] - g["baseline"])
        hi, med = g["confidence"] == "high", g["confidence"] == "medium"
        table = [[int((right & hi).sum()), int((~right & hi).sum())],
                 [int((right & med).sum()), int((~right & med).sum())]]
        if min(sum(table[0]), sum(table[1])) > 0:
            out[cond] = (table, float(stats.fisher_exact(table, alternative="greater").pvalue))
    return out


def masking_table(w, B, rng):
    """Look-ahead check: is the LLM's gain larger when it can see the company name?"""
    if "condition" not in w or set(w["condition"]) < {"masked", "named"}:
        return pd.DataFrame()
    rows = []
    for var in LLM_VARIANTS:
        if var not in w:
            continue
        d = w.assign(diff=w[var] - w["ratio_baseline"])
        piv = d.pivot_table(index=["ticker", "asof_year", "horizon", "metric"],
                            columns="condition", values="diff").dropna().reset_index()
        for (metric, h), g in piv.groupby(["metric", "horizon"]):
            dd = (g["named"] - g["masked"]).values
            mean, lo, hi = cluster_bootstrap(dd, g["ticker"].values, B, rng)
            rows.append({"variant": var, "metric": metric, "horizon": h, "n": len(g),
                         "gain_masked": -g["masked"].mean(), "gain_named": -g["named"].mean(),
                         "named_minus_masked": mean, "ci_low": lo, "ci_high": hi,
                         "p_wilcoxon": per_company_wilcoxon(dd, g["ticker"].values)})
    return pd.DataFrame(rows)


def anchoring_table(props: pd.DataFrame) -> pd.DataFrame:
    """How often near-term growth proposals equal the prompt's example value."""
    if props.empty or "prompt" not in props:
        return pd.DataFrame()
    g = props[props["key"] == "revenue_growth_high"].dropna(subset=["proposed"])
    rows = []
    for (cond, prompt), x in g.groupby(["condition", "prompt"]):
        at_anchor = np.isclose(x["proposed"], ANCHOR_VALUE)
        rows.append({
            "condition": cond, "prompt": prompt, "n": len(x),
            "share_equal_0.28": at_anchor.mean(),
            "mean_proposed": x["proposed"].mean(),
            "mean_baseline": x["baseline"].mean(),
            "mean_realized": x["realized"].mean(),
            "mean_abs_err_proposed_pp": 100 * np.abs(x["proposed"] - x["realized"]).mean(),
            "mean_abs_err_baseline_pp": 100 * np.abs(x["baseline"] - x["realized"]).mean(),
            "share_medium_or_high": x["confidence"].isin(["medium", "high"]).mean(),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------

SERIES = {  # validated categorical slots 1-4; markers keep identity off color alone
    "naive": ("#257de0", "o"), "ratio_baseline": ("#f47230", "s"),
    "llm_medium": ("#00b894", "^"), "llm_high": ("#f2a600", "D"),
    "llm_medium_fixed": ("#f2a600", "D"),  # same slot: the figure never shows both
}


def figure_variants(available) -> list:
    """Four series at most, so every line keeps a validated color and marker."""
    fourth = "llm_medium_fixed" if "llm_medium_fixed" in available else "llm_high"
    return [v for v in ("naive", "ratio_baseline", "llm_medium", fourth) if v in available]
INK, INK2, GRID = "#1f1f1f", "#666666", "#e7e7e7"


def figure_accuracy(acc: pd.DataFrame, condition: str, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = acc[acc["condition"] == condition]
    metrics = [m for m in METRIC_LABELS if m in set(a["metric"])]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 3.6), squeeze=False)
    variants = figure_variants(set(a["variant"]))
    offsets = np.linspace(-0.15, 0.15, len(variants))
    for ax, metric in zip(axes[0], metrics):
        for off, var in zip(offsets, variants):
            g = a[(a["metric"] == metric) & (a["variant"] == var)].sort_values("horizon")
            color, marker = SERIES[var]
            x = g["horizon"] + off
            ax.plot(x, g["mean_error"], color=color, lw=2, marker=marker, ms=7,
                    markeredgecolor="white", markeredgewidth=1.5, label=VARIANT_LABELS[var], zorder=3)
            ax.vlines(x, g["ci_low"], g["ci_high"], color=color, lw=1.5, alpha=0.7, zorder=2)
        ax.set_title(METRIC_LABELS[metric], fontsize=10, color=INK, loc="left")
        ax.set_xticks([1, 2, 3], ["1 yr", "2 yr", "3 yr"])
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=9)
    axes[0][0].set_ylabel("Mean absolute error (95% CI)", color=INK2, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(variants), frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def figure_calibration(cal: pd.DataFrame, condition: str, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = cal[(cal["condition"] == condition) & (cal["key"] != "ALL KEYS")]
    if c.empty:
        return
    keys = list(dict.fromkeys(c["key"]))
    confs = [x for x in ("high", "medium", "low") if x in set(c["confidence"])]
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(keys) * len(confs) + 0.4 * len(keys) + 1.4))
    y, ticks, labels = 0, [], []
    colors = {"high": ("#257de0", "o"), "medium": ("#f47230", "s"), "low": ("#00b894", "^")}
    for key in keys:
        for conf in confs:
            r = c[(c["key"] == key) & (c["confidence"] == conf)]
            if not r.empty:
                r = r.iloc[0]
                col, mk = colors[conf]
                ax.hlines(y, r["ci_low"], r["ci_high"], color=col, lw=2)
                ax.plot(r["toward_truth"], y, marker=mk, color=col, ms=8,
                        markeredgecolor="white", markeredgewidth=1.5)
                ticks.append(y)
                labels.append(f"{key.replace('_', ' ')} · {conf} (n={int(r['n'])})")
            y += 1
        y += 0.6
    ax.axvline(0.5, color=INK2, lw=1, ls="--")
    ax.text(0.5, 1.01, "coin flip", color=INK2, fontsize=8, ha="center", va="bottom",
            transform=ax.get_xaxis_transform())
    ax.set_yticks(ticks, labels, fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of proposals that moved toward the realized value (95% Wilson CI)",
                  fontsize=9, color=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(axis="x", colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------

def _fmt(df: pd.DataFrame, cols=None, digits=2) -> str:
    if df is None or df.empty:
        return "_No data._\n"
    d = df[cols] if cols else df
    return d.to_markdown(index=False, floatfmt=f".{digits}f") + "\n"


def _read_optional(path: str) -> pd.DataFrame:
    """Read a results CSV; a missing or empty file (e.g. no proposals with --skip-llm) gives an empty frame.

    Checking the file size instead is unreliable: an "empty" CSV is 1 byte on
    Linux and 2 bytes on Windows (line endings).
    """
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def analyze(results_dir: str, B: int = 5000, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    fc = _read_optional(os.path.join(results_dir, "forecasts.csv"))
    if fc.empty:
        raise SystemExit(f"No forecasts in {results_dir}. Run python -m backtest.run first, "
                         "and check cases.csv if it produced nothing.")
    props = _read_optional(os.path.join(results_dir, "proposals.csv"))
    cases = _read_optional(os.path.join(results_dir, "cases.csv"))
    fig_dir = os.path.join(results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    errors = add_errors(fc)
    errors.to_csv(os.path.join(results_dir, "errors.csv"), index=False)
    w = wide(errors)

    # Compare variants only on cases where all of them exist (same sample).
    present = [v for v in VARIANTS if v in w]
    w_common = w.dropna(subset=present)
    errors_common = errors.merge(w_common[KEYS], on=KEYS)

    acc = accuracy_table(errors_common, B, rng)
    comps = []
    for chal in LLM_VARIANTS:
        comps.append(comparison_table(w_common, chal, "ratio_baseline", B, rng))
    comp = pd.concat([c for c in comps if not c.empty], ignore_index=True) if any(
        not c.empty for c in comps) else pd.DataFrame()
    if not comp.empty:
        comp["p_holm"] = holm(comp["p_wilcoxon"])
    base_vs_naive = comparison_table(w_common, "ratio_baseline", "naive", B, rng)
    fixed_vs_orig = pd.concat([comparison_table(w_common, f"{v}_fixed", v, B, rng)
                               for v in ("llm_medium", "llm_high")], ignore_index=True)
    anchor = anchoring_table(props)
    if not props.empty and "prompt" in props:
        # Calibration is reported separately for each prompt.
        props = props.assign(condition=np.where(props["prompt"] == "original", props["condition"],
                                                props["condition"] + ", " + props["prompt"] + " prompt"))
    cal = calibration_table(props)
    conf_tests = confidence_test(props) if not props.empty else {}
    mask = masking_table(w_common, B, rng)

    for cond in sorted(set(acc["condition"])):
        figure_accuracy(acc, cond, os.path.join(fig_dir, f"accuracy_{cond}.png"))
    if not cal.empty:
        for cond in sorted(set(cal["condition"])):
            slug = cond.replace(", ", "_").replace(" ", "_")
            figure_calibration(cal, cond, os.path.join(fig_dir, f"calibration_{slug}.png"))

    out = ["# Backtest results\n",
           f"Bootstrap resamples: {B} (companies resampled as clusters), seed {seed}.\n"]

    out.append("## Sample\n")
    if not cases.empty:
        counts = cases.groupby(["status"]).size().rename("cases").reset_index()
        out.append(_fmt(counts))
        skipped = cases[cases["status"].isin(["skipped", "error", "llm_error", "llm_parse_error"])]
        if not skipped.empty:
            reasons = skipped.groupby(["status", "reason"]).size().rename("cases").reset_index()
            out.append("\nExcluded or failed cases by reason:\n\n" + _fmt(reasons))
        ok = cases[cases["status"] == "ok"]
        if not ok.empty and "overrides_medium" in ok:
            out.append("\nShare of cases where Gemini changed at least one assumption:\n\n" + _fmt(
                ok.groupby("condition").agg(
                    cases=("ticker", "size"),
                    any_override_medium=("overrides_medium", lambda s: (s > 0).mean()),
                    any_override_high=("overrides_high", lambda s: (s > 0).mean()),
                    mean_overrides_medium=("overrides_medium", "mean"),
                ).reset_index()))
    out.append(f"\nCompanies: {errors_common['ticker'].nunique()}, "
               f"company-years: {errors_common[['ticker', 'asof_year']].drop_duplicates().shape[0]}.\n")

    out.append("\n## 1. Forecast accuracy by method\n")
    out.append("Mean absolute error with 95% company-cluster bootstrap CI. "
               "Bias = mean signed error (positive = forecasts too high).\n\n")
    out.append(_fmt(acc, ["condition", "metric", "horizon", "variant", "n", "companies",
                          "mean_error", "ci_low", "ci_high", "median_error", "mean_bias"]))

    out.append("\n## 2. Does the LLM layer beat the ratio model? (main result)\n")
    out.append("`mean_diff` = LLM error minus ratio-model error; negative means the LLM is more "
               "accurate. Most cases have no override (difference 0), so the effect among "
               "changed cases is shown separately. p-values: Wilcoxon signed-rank on per-company "
               "mean differences, Holm-adjusted across this table.\n\n")
    if not comp.empty:
        hidden = int((comp["n_changed"] == 0).sum())
        comp_shown = comp[comp["n_changed"] > 0]
        if hidden:
            out.append(f"_{hidden} rows where the LLM never changed the forecast are omitted "
                       "(for example, terminal-margin overrides cannot affect year 1, because "
                       "margins interpolate from the current value). Full table: "
                       "table_comparison.csv._\n\n")
    else:
        comp_shown = comp
    out.append(_fmt(comp_shown, ["condition", "metric", "horizon", "challenger", "n", "n_changed",
                           "mean_diff", "ci_low", "ci_high", "mean_diff_changed",
                           "changed_ci_low", "changed_ci_high", "share_better_when_changed",
                           "p_wilcoxon", "p_holm"], digits=3))

    out.append("\n## 3. Sanity check: ratio model vs naive forecast\n")
    out.append(_fmt(base_vs_naive, ["condition", "metric", "horizon", "n", "mean_diff",
                                    "ci_low", "ci_high", "p_wilcoxon"], digits=3))

    out.append("\n## 4. Are Gemini's confidence labels meaningful?\n")
    out.append(f"Proposals that moved an assumption by at least {MIN_MOVE:.1%} from the baseline. "
               "`toward_truth` = share that moved in the direction of the realized value "
               "(Wilson 95% CI). Growth proposals are scored against realized year-1 growth; "
               "terminal-margin proposals against the latest realized margin (up to year 3). "
               "Terminal growth is long-run and is not scored.\n\n")
    out.append(_fmt(cal, ["condition", "key", "confidence", "n", "toward_truth", "ci_low",
                          "ci_high", "mean_err_proposed", "mean_err_baseline"]))
    for cond, (table, p) in conf_tests.items():
        out.append(f"\nFisher's exact test ({cond}), H1: high-confidence proposals are right more "
                   f"often than medium. Table [[right, wrong] high, [right, wrong] medium] = "
                   f"{table}, one-sided p = {p:.3f}.\n")

    out.append("\n## 5. Look-ahead check: masked vs named company\n")
    if mask.empty:
        out.append("_Run with `--conditions masked named` to estimate how much the model's "
                   "memory of later events helps._\n")
    else:
        out.append("`named_minus_masked` < 0 means the LLM does better when it knows which "
                   "company it is reading about, a sign that it recalls how things turned out.\n\n")
        out.append(_fmt(mask, digits=3))

    out.append("\n## 6. Prompt anchoring: does the example value 0.28 steer Gemini?\n")
    out.append("The app's proposal prompt shows `\"value\": 0.28` as an example. The fixed prompt is "
               "identical without that number, and both use the same MD&A summary.\n\n"
               "Near-term growth proposals by prompt:\n\n")
    out.append(_fmt(anchor, digits=3))
    out.append("\nForecast errors, fixed prompt minus original prompt (negative = fixed prompt "
               "more accurate):\n\n")
    out.append(_fmt(fixed_vs_orig[fixed_vs_orig["n_changed"] > 0] if not fixed_vs_orig.empty else fixed_vs_orig,
                    ["condition", "metric", "horizon", "challenger", "n", "n_changed", "mean_diff",
                     "ci_low", "ci_high", "share_better_when_changed", "p_wilcoxon"], digits=3))

    out.append("\n## Figures\n")
    for f in sorted(os.listdir(fig_dir)):
        out.append(f"![{f}](figures/{f})\n")

    report = "\n".join(out)
    with open(os.path.join(results_dir, "summary.md"), "w") as f:
        f.write(report)
    for name, df in (("accuracy", acc), ("comparison", comp), ("baseline_vs_naive", base_vs_naive),
                     ("calibration", cal), ("masking", mask), ("anchoring", anchor),
                     ("fixed_vs_original", fixed_vs_orig)):
        if df is not None and not df.empty:
            df.to_csv(os.path.join(results_dir, f"table_{name}.csv"), index=False)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="Analyze a backtest run.")
    p.add_argument("results_dir", nargs="?", default=os.path.join(os.path.dirname(__file__), "results"))
    p.add_argument("--boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    analyze(args.results_dir, args.boot, args.seed)
    print(f"Wrote {os.path.join(args.results_dir, 'summary.md')}")


if __name__ == "__main__":
    main()
