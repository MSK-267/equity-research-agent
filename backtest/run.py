"""Backtest the LLM analyst layer against realized results.

For each company and as-of fiscal year, the script rebuilds what the agent
would have known when that year's 10-K was filed, produces revenue and margin
forecasts four ways, and records them next to what actually happened:

  naive           revenue and margins stay at last year's values
  ratio_baseline  the agent's ratio-derived assumptions (no LLM)
  llm_medium      baseline + Gemini overrides with medium or high confidence (the live app's setting)
  llm_high        baseline + Gemini overrides with high confidence only
  llm_*_fixed     the same, using a proposal prompt without the example value 0.28
                  (same MD&A summary as the original prompt; one extra Gemini call)

Usage (from the repository root):
    python -m backtest.run                                  # default tickers and years
    python -m backtest.run --tickers AAPL MSFT --years 2021 2022
    python -m backtest.run --skip-llm                       # check the data first, no Gemini calls
    python -m backtest.run --conditions masked named        # also test the look-ahead effect

Then analyze:
    python -m backtest.analyze backtest/results
"""

import argparse
import hashlib
import json
import logging
import os
import subprocess
import time
from datetime import datetime, timezone

import pandas as pd

from agent.assumption_analyst import PROPOSABLE_KEYS, apply_proposals
from config import SEC_EDGAR_USER_AGENT
from models.assumptions import build_base_assumptions
from models.three_statement_model import compute_historical_ratios, project_income_statement
from tools.sec_edgar import extract_mdna

from backtest import sec_data
from backtest.llm import run_analyst
from backtest.masking import MASK, mask_text, name_variants

logger = logging.getLogger("backtest")

HERE = os.path.dirname(os.path.abspath(__file__))
HORIZONS = (1, 2, 3)
HISTORY_YEARS = 4          # the live app sees four years of statements
PROJECTION_YEARS = 5       # the live app projects five years
DATE_TOLERANCE_DAYS = 20   # 52/53-week fiscal years shift period ends by a few days

# metric -> (numerator column, is a margin)
METRICS = {
    "revenue": ("Total Revenue", False),
    "gross_margin": ("Gross Profit", True),
    "operating_margin": ("Operating Income", True),
    "net_margin": ("Net Income", True),
}
PROJ_COLUMN = {
    "revenue": "Total Revenue", "gross_margin": "Gross Margin",
    "operating_margin": "Operating Margin", "net_margin": "Net Margin",
}
# proposal key -> baseline assumption it replaces, and what it is scored against
PROPOSAL_TARGETS = {
    "revenue_growth_high": ("revenue_growth_high", "revenue_growth_y1"),
    "revenue_growth_terminal": ("revenue_growth_terminal", None),  # long-run: not testable in 3 years
    "gross_margin_terminal": ("gross_margin", "gross_margin"),
    "operating_margin_terminal": ("operating_margin", "operating_margin"),
    "net_margin_terminal": ("net_margin", "net_margin"),
}


class SkipCase(Exception):
    """This company-year cannot be backtested (reason in the message)."""


# ----------------------------------------------------------------------
# Data for one case
# ----------------------------------------------------------------------

def _actual_value(row: pd.Series, metric: str) -> float:
    col, is_margin = METRICS[metric]
    val = row.get(col)
    if val is None or pd.isna(val):
        return float("nan")
    return float(val / row["Total Revenue"]) if is_margin else float(val)


class CompanyData:
    """Everything fetched once per ticker and reused across as-of years."""

    def __init__(self, client: sec_data.SECClient, ticker: str):
        self.ticker = ticker.upper()
        self.cik = sec_data.ticker_to_cik(client, self.ticker)
        if not self.cik:
            raise SkipCase("ticker not found at SEC")
        self.client = client
        self.profile = sec_data.company_profile(client, self.cik)
        self.reports = sec_data.annual_reports(self.profile)
        self.facts = sec_data.company_facts(client, self.cik)
        self.first_reported = sec_data.annual_statements(self.facts, None, how="first")
        self.variants = name_variants(self.profile["name"], self.profile["former_names"], self.ticker)

    def case(self, year: int) -> dict:
        rep = self.reports[self.reports["fiscal_year"] == year]
        if rep.empty:
            raise SkipCase("no 10-K for this fiscal year")
        rep = rep.iloc[0]
        report_date, filed = rep["reportDate"], rep["filingDate"]
        tol = pd.Timedelta(days=DATE_TOLERANCE_DAYS)

        hist = sec_data.annual_statements(self.facts, cutoff=filed, how="latest")
        hist = hist[hist.index <= report_date + tol]
        if hist.empty or abs((hist.index[-1] - report_date).days) > DATE_TOLERANCE_DAYS:
            raise SkipCase("as-of year missing from XBRL data")
        hist = hist.tail(HISTORY_YEARS)
        if len(hist) < 3:
            raise SkipCase(f"only {len(hist)} years of history")

        future = self.first_reported[self.first_reported.index > report_date + tol]
        actuals = {}
        for h in HORIZONS:
            target = report_date + pd.Timedelta(days=round(365.25 * h))
            near = future[abs((future.index - target).days) <= 45]
            if not near.empty:
                actuals[h] = near.iloc[0]
        if 1 not in actuals:
            raise SkipCase("no realized results for the following year")

        text = sec_data.filing_text(self.client, rep["url"])
        mdna = extract_mdna(text) or ""
        return {
            "report_date": report_date, "filed": filed, "url": rep["url"],
            "hist": hist, "actuals": actuals, "mdna": mdna,
        }


# ----------------------------------------------------------------------
# Forecasts
# ----------------------------------------------------------------------

def naive_forecast(hist: pd.DataFrame, metric: str) -> float:
    return _actual_value(hist.iloc[-1], metric)


def model_forecasts(hist: pd.DataFrame, assumptions: dict) -> pd.DataFrame:
    return project_income_statement(hist, assumptions, years=PROJECTION_YEARS)


def baseline_assumptions(hist: pd.DataFrame) -> tuple[dict, dict]:
    ratios = compute_historical_ratios(hist, None, None)
    rev = hist["Total Revenue"]
    forward = float(rev.iloc[-1] / rev.iloc[-2] - 1)   # what the FMP path supplies as revenueGrowth
    base, _ = build_base_assumptions(ratios, forward_growth=forward,
                                     last_historical_revenue=float(rev.iloc[-1]))
    return ratios, base


def count_overrides(base: dict, adjusted: dict) -> int:
    return sum(1 for k in PROPOSABLE_KEYS if adjusted.get(k) != base.get(k))


# ----------------------------------------------------------------------
# LLM with on-disk cache
# ----------------------------------------------------------------------

def cached_analyst(cache_dir, ticker, year, condition, label, sector, mdna, ratios, generate, model,
                   prompt_variant="original", signals=None):
    """Run (or load) one case. Original-prompt files keep their pilot-era names;
    fixed-prompt files get a _fixed suffix."""
    suffix = "" if prompt_variant == "original" else f"_{prompt_variant}"
    path = os.path.join(cache_dir, f"{ticker}_{year}_{condition}{suffix}.json")
    fingerprint = hashlib.sha1((mdna or "").encode()).hexdigest()[:16]
    if os.path.exists(path):
        with open(path) as f:
            cached = json.load(f)
        # Reuse only if the answer was built from the same MD&A text. Answers
        # saved before fingerprints existed are kept, except a "no MD&A"
        # result when an MD&A is now found (the extractor improved).
        if cached.get("mdna_sha1", fingerprint) == fingerprint and not (
                cached.get("status") == "no_mdna" and len((mdna or "").strip()) >= 500):
            return cached, False
        logger.info(f"{ticker} {year} {condition}{suffix}: MD&A changed since cached answer; recomputing")
    result = run_analyst(label, sector, mdna, ratios, generate,
                         prompt_variant=prompt_variant, signals=signals)
    result.update({"model": model, "label": label, "prompt": prompt_variant, "mdna_sha1": fingerprint,
                   "created": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    with open(path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    return result, True


# ----------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------

def run(tickers, years, conditions, out_dir, cache_dir, generate=None, model="", sleep=0.0,
        client=None, prompts=("original",)):
    os.makedirs(out_dir, exist_ok=True)
    llm_dir = os.path.join(out_dir, "llm_cache")
    os.makedirs(llm_dir, exist_ok=True)
    client = client or sec_data.SECClient(cache_dir, SEC_EDGAR_USER_AGENT)

    forecasts, proposals_rows, cases = [], [], []

    for ticker in tickers:
        try:
            company = CompanyData(client, ticker)
        except SkipCase as e:
            cases.append({"ticker": ticker, "status": "skipped", "reason": str(e)})
            logger.warning(f"{ticker}: skipped ({e})")
            continue
        except Exception as e:  # network or parsing problem for this company
            cases.append({"ticker": ticker, "status": "error", "reason": repr(e)[:300]})
            logger.exception(f"{ticker}: failed to load")
            continue

        for year in years:
            info = {"ticker": company.ticker, "company": company.profile["name"],
                    "sector": company.profile["sector"], "asof_year": year}
            try:
                c = company.case(year)
            except SkipCase as e:
                cases.append({**info, "status": "skipped", "reason": str(e)})
                logger.info(f"{ticker} {year}: skipped ({e})")
                continue
            except Exception as e:
                cases.append({**info, "status": "error", "reason": repr(e)[:300]})
                logger.exception(f"{ticker} {year}: failed")
                continue

            hist, actuals = c["hist"], c["actuals"]
            ratios, base = baseline_assumptions(hist)
            base_proj = model_forecasts(hist, base)
            info.update({"report_date": c["report_date"].date(), "filed": c["filed"].date(),
                         "n_hist_years": len(hist), "mdna_chars": len(c["mdna"]),
                         "last_revenue": float(hist["Total Revenue"].iloc[-1])})

            def add_rows(condition, variant, proj):
                for h, actual_row in actuals.items():
                    for metric in METRICS:
                        actual = _actual_value(actual_row, metric)
                        if pd.isna(actual) or pd.isna(_actual_value(hist.iloc[-1], metric)):
                            continue
                        pred = (naive_forecast(hist, metric) if proj is None
                                else float(proj[PROJ_COLUMN[metric]].iloc[h - 1]))
                        forecasts.append({**info, "condition": condition, "variant": variant,
                                          "horizon": h, "metric": metric,
                                          "predicted": pred, "actual": actual})

            for condition in conditions:
                add_rows(condition, "naive", None)
                add_rows(condition, "ratio_baseline", base_proj)
                case_row = {**info, "condition": condition, "status": "baseline_only"}

                if generate is not None:
                    masked = condition == "masked"
                    label = MASK if masked else company.ticker
                    mdna = mask_text(c["mdna"], company.variants, company.ticker) if masked else c["mdna"]
                    sector = company.profile["sector"]
                    try:
                        # The original prompt always runs: its MD&A summary is reused by the
                        # fixed prompt, so both variants see exactly the same signals.
                        res, fresh = cached_analyst(llm_dir, company.ticker, year, condition, label,
                                                    sector, mdna, ratios, generate, model)
                        results = {"original": res}
                        if "fixed" in prompts:
                            if res.get("signals"):
                                fres, ffresh = cached_analyst(
                                    llm_dir, company.ticker, year, condition, label, sector, mdna,
                                    ratios, generate, model, prompt_variant="fixed",
                                    signals=res["signals"])
                                fresh = fresh or ffresh
                            else:  # no MD&A or unreadable summary: same outcome, no call needed
                                fres = {**res, "proposals": {}, "prompt": "fixed"}
                            results["fixed"] = fres
                    except Exception as e:  # API failure: not cached, retried next run
                        cases.append({**case_row, "status": "llm_error", "reason": repr(e)[:300]})
                        logger.error(f"{ticker} {year} {condition}: Gemini call failed: {e}")
                        continue
                    if fresh and sleep:
                        time.sleep(sleep)

                    realized = {
                        "revenue_growth_y1": actuals[1]["Total Revenue"] / info["last_revenue"] - 1,
                    }
                    last_h = max(actuals)
                    for m in ("gross_margin", "operating_margin", "net_margin"):
                        realized[m] = _actual_value(actuals[last_h], m)

                    statuses = []
                    for prompt in prompts:
                        r = results[prompt]
                        suffix = "" if prompt == "original" else f"_{prompt}"
                        props = r.get("proposals", {})
                        statuses.append(r["status"])
                        for variant, threshold in (("llm_medium", "medium"), ("llm_high", "high")):
                            adjusted = apply_proposals(base, props, min_confidence=threshold)
                            add_rows(condition, variant + suffix, model_forecasts(hist, adjusted))
                            case_row[f"overrides_{threshold}{suffix}"] = count_overrides(base, adjusted)
                        case_row[f"llm_status{suffix}"] = r["status"]
                        for key, p in props.items():
                            base_key, target = PROPOSAL_TARGETS.get(key, (None, None))
                            try:
                                proposed = float(p.get("value"))
                            except (TypeError, ValueError):
                                proposed = float("nan")
                            proposals_rows.append({
                                **info, "condition": condition, "prompt": prompt, "key": key,
                                "confidence": str(p.get("confidence", "low")).lower(),
                                "proposed": proposed,
                                "baseline": base.get(base_key) if base_key else None,
                                "realized": realized.get(target) if target else None,
                                "realized_horizon": (1 if target == "revenue_growth_y1" else last_h) if target else None,
                                "reasoning": p.get("reasoning", ""),
                            })
                    case_row.update({
                        "status": "ok" if all(st in ("ok", "no_mdna") for st in statuses) else "llm_parse_error",
                        "model": res.get("model", ""),
                        "tone": res.get("signals", {}).get("management_tone")})
                cases.append(case_row)
            logger.info(f"{ticker} {year}: done ({len(actuals)} realized years, MD&A {len(c['mdna']):,} chars)")

    pd.DataFrame(forecasts).to_csv(os.path.join(out_dir, "forecasts.csv"), index=False)
    pd.DataFrame(proposals_rows).to_csv(os.path.join(out_dir, "proposals.csv"), index=False)
    pd.DataFrame(cases).to_csv(os.path.join(out_dir, "cases.csv"), index=False)
    return pd.DataFrame(forecasts), pd.DataFrame(proposals_rows), pd.DataFrame(cases)


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return ""


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tickers", nargs="+", help="tickers (default: backtest/tickers.txt)")
    p.add_argument("--years", nargs="+", type=int, default=[2019, 2020, 2021, 2022],
                   help="as-of fiscal years (default 2019-2022, so three realized years exist)")
    p.add_argument("--conditions", nargs="+", default=["masked"], choices=["masked", "named"],
                   help="masked hides the company name from Gemini; named shows it")
    p.add_argument("--prompts", nargs="+", default=["original", "fixed"], choices=["original", "fixed"],
                   help="original = the app's proposal prompt; fixed = same prompt without the 0.28 example")
    p.add_argument("--model", default="gemini-2.5-flash", help="single Gemini model for every case")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--sleep", type=float, default=4.0, help="seconds between cases (free-tier rate limits)")
    p.add_argument("--out", default=os.path.join(HERE, "results"))
    p.add_argument("--cache", default=os.path.join(HERE, "data_cache"), help="SEC download cache")
    p.add_argument("--skip-llm", action="store_true", help="baseline and naive only; no Gemini calls")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("models", "agent", "httpx", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    tickers = args.tickers
    if not tickers:
        with open(os.path.join(HERE, "tickers.txt")) as f:
            tickers = [line.split("#")[0].strip() for line in f if line.split("#")[0].strip()]

    generate = None
    if not args.skip_llm:
        from backtest.llm import gemini_generator
        generate = gemini_generator(args.model, args.temperature)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "run_config.json"), "w") as f:
        json.dump({**vars(args), "tickers": tickers, "git_commit": _git_commit(),
                   "started": datetime.now(timezone.utc).isoformat(timespec="seconds")}, f, indent=2)

    fc, props, cases = run(tickers, args.years, args.conditions, args.out, args.cache,
                           generate=generate, model=args.model, sleep=args.sleep, prompts=args.prompts)
    status = cases["status"].value_counts().to_dict() if not cases.empty else {}
    print(f"\nDone. {len(fc)} forecast rows, {len(props)} proposals. Case status: {status}")
    if fc.empty:
        print("\nNo forecasts were produced. Open cases.csv to see why each company failed.")
        reasons = " ".join(cases.get("reason", pd.Series(dtype=str)).astype(str))
        if "403" in reasons or "Forbidden" in reasons:
            print("The SEC refused the requests (403). Set SEC_EDGAR_USER_AGENT in your .env "
                  "file to your name and e-mail, e.g. 'Mithil Kadam mithil.kadam@rutgers.edu'.")
        return
    print(f"Results in {args.out}. Next: python -m backtest.analyze {args.out}")


if __name__ == "__main__":
    main()
