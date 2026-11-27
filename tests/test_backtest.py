import json
import os

import numpy as np
import pandas as pd
import pytest

from backtest import analyze, sec_data
from backtest.masking import mask_text, name_variants
from backtest.run import run
from models.assumptions import build_base_assumptions
from tests.fake_sec import RESTATED, FakeSECClient, _revenue, fake_generate


@pytest.fixture
def client(tmp_path):
    return FakeSECClient(str(tmp_path / "sec_cache"))


# ---------------------------------------------------------------- data

def test_point_in_time_history_ignores_later_restatement(client):
    ticker, year, factor = RESTATED
    facts = sec_data.company_facts(client, sec_data.ticker_to_cik(client, ticker))
    # As known when the FY2020 10-K was filed: original FY2019 figure.
    asof_2020 = sec_data.annual_statements(facts, pd.Timestamp("2021-02-15"), "latest")
    assert asof_2020.loc["2019-12-31", "Total Revenue"] == pytest.approx(_revenue(ticker, year))
    # As known after the FY2021 10-K: restated figure.
    asof_2021 = sec_data.annual_statements(facts, pd.Timestamp("2022-02-15"), "latest")
    assert asof_2021.loc["2019-12-31", "Total Revenue"] == pytest.approx(_revenue(ticker, year) * factor)
    # Actuals are first-reported values.
    first = sec_data.annual_statements(facts, None, "first")
    assert first.loc["2019-12-31", "Total Revenue"] == pytest.approx(_revenue(ticker, year))


def test_quarterly_facts_are_ignored(client):
    facts = sec_data.company_facts(client, sec_data.ticker_to_cik(client, "AAA"))
    df = sec_data.annual_statements(facts)
    assert (df.index.month == 12).all() and len(df) == len(set(df.index))
    assert df["Total Revenue"].min() > 5e9


def test_sec_responses_are_cached(client):
    sec_data.ticker_to_cik(client, "AAA")
    sec_data.ticker_to_cik(client, "BBB")
    assert client.requests == 1


# ---------------------------------------------------------------- masking

def test_masking_hides_name_variants_and_ticker():
    v = name_variants("Delta Chips Holdings, Inc.", [], "DDD")
    text = "Delta Chips Holdings, Inc. (DDD) said Delta's chips and DELTA CHIPS grew."
    masked = mask_text(text, v, "DDD")
    assert "Delta" not in masked and "DELTA" not in masked and "DDD" not in masked
    assert "the Company's chips" in masked


def test_generic_first_word_is_not_masked_alone():
    v = name_variants("General Electric Co", [], "GE")
    assert "General" not in v and "General Electric" in v


# ---------------------------------------------------------------- baseline

def test_base_assumptions_use_capped_forward_growth():
    ratios = {"revenue_growth_cagr": 0.10, "revenue_growth_avg": 0.10, "revenue_growth_last": 0.5,
              "operating_margin_last": 0.30, "operating_margin_avg": 0.20}
    a, source = build_base_assumptions(ratios, forward_growth=0.5, last_historical_revenue=100.0)
    assert source == "forward_estimate"
    assert a["revenue_growth_high"] == pytest.approx(0.20)     # max(2 x CAGR, CAGR + 10%)
    assert a["operating_margin"] == pytest.approx(0.24)        # peak cap: 1.2 x average


# ---------------------------------------------------------------- end to end

def test_full_run_and_analysis(client, tmp_path):
    prompts = []
    out = tmp_path / "results"
    fc, props, cases = run(["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "ZZZ"], [2018, 2019, 2020, 2021, 2022],
                           ["masked", "named"], str(out), None, generate=fake_generate(prompts),
                           model="fake", client=client)

    assert set(fc["variant"]) == {"naive", "ratio_baseline", "llm_medium", "llm_high"}
    assert (cases.loc[cases["ticker"] == "ZZZ", "reason"] == "ticker not found at SEC").all()
    # FY2022 has three realized years (2023-2025); FY2023 would not be in the default years.
    assert set(fc[fc["asof_year"] == 2022]["horizon"]) == {1, 2, 3}
    # Unknown keys from the LLM are dropped.
    assert "made_up_key" not in set(props["key"])
    # The LLM must actually change forecasts in some cases, and medium must apply more often than high.
    ok = cases[cases["status"] == "ok"]
    assert (ok["overrides_medium"] > 0).any()
    assert ok["overrides_medium"].sum() > ok["overrides_high"].sum()
    w = analyze.wide(analyze.add_errors(fc))
    assert (w["llm_medium"] != w["ratio_baseline"]).any()

    # MD&A incorporated by reference -> no LLM call, recorded as no_mdna.
    fff20 = cases[(cases["ticker"] == "FFF") & (cases["asof_year"] == 2020)]
    assert set(fff20["llm_status"]) == {"no_mdna"}
    assert (fff20["overrides_medium"] == 0).all()

    # Masked prompts must not reveal the company.
    masked = [p for p in prompts if "Company: the Company" in p]
    named = [p for p in prompts if "Company: AAA" in p]
    assert masked and named
    for p in masked:
        assert "Alpha" not in p and "Beta Systems" not in p and "AAA" not in p

    # Look-ahead: history for FY2020 must not contain FY2021 data.
    row = fc[(fc["ticker"] == "AAA") & (fc["asof_year"] == 2020) & (fc["variant"] == "naive")
             & (fc["metric"] == "revenue") & (fc["horizon"] == 1)].iloc[0]
    assert row["predicted"] == pytest.approx(_revenue("AAA", 2020))
    assert row["actual"] == pytest.approx(_revenue("AAA", 2021))

    # Second run reuses the LLM cache: no new prompts.
    n = len(prompts)
    run(["AAA"], [2020], ["masked"], str(out), None, generate=fake_generate(prompts), model="fake", client=client)
    assert len(prompts) == n

    report = analyze.analyze(str(out), B=200, seed=1)
    assert "Does the LLM layer beat the ratio model" in report
    assert os.path.exists(out / "figures" / "accuracy_masked.png")
    assert os.path.exists(out / "table_comparison.csv")


def test_api_errors_are_not_counted_as_abstentions(client, tmp_path):
    out = tmp_path / "results"
    gen = fake_generate(fail_on="extracting forward-looking signals")
    fc, props, cases = run(["AAA"], [2020], ["masked"], str(out), None, generate=gen,
                           model="fake", client=client)
    assert list(cases["status"]) == ["llm_error"]
    assert set(fc["variant"]) == {"naive", "ratio_baseline"}       # no fake "no override" rows
    assert not os.listdir(out / "llm_cache")                        # failure is retried next run


def test_parse_errors_are_flagged(client, tmp_path):
    out = tmp_path / "results"
    fc, props, cases = run(["AAA"], [2020], ["masked"], str(out), None,
                           generate=lambda p: "Sorry, I can't help with that.",
                           model="fake", client=client)
    assert list(cases["llm_status"]) == ["parse_error_signals"]
    assert list(cases["status"]) == ["llm_parse_error"]


# ---------------------------------------------------------------- statistics

def test_cluster_bootstrap_covers_mean():
    rng = np.random.default_rng(0)
    vals = rng.normal(2.0, 1.0, 300)
    clusters = np.repeat(np.arange(30), 10)
    m, lo, hi = analyze.cluster_bootstrap(vals, clusters, 2000, rng)
    assert lo < m < hi and lo < 2.0 < hi


def test_holm_and_wilson():
    adj = analyze.holm([0.01, 0.04, np.nan, 0.03])
    assert adj[0] == pytest.approx(0.03) and np.isnan(adj[2])
    assert adj[1] == pytest.approx(0.06) and adj[3] == pytest.approx(0.06)
    p, lo, hi = analyze.wilson(8, 10)
    assert p == 0.8 and 0.44 < lo < 0.5 and 0.94 < hi < 0.98


def test_skip_llm_runs_baseline_only(client, tmp_path):
    out = tmp_path / "results"
    fc, props, cases = run(["AAA", "BBB"], [2020, 2021], ["masked"], str(out), None,
                           generate=None, client=client)
    assert set(fc["variant"]) == {"naive", "ratio_baseline"}
    assert set(cases["status"]) == {"baseline_only"}
    # Windows writes an empty CSV as "\r\n" (2 bytes); analysis must still work.
    with open(out / "proposals.csv", "w", newline="") as f:
        f.write("\r\n")
    report = analyze.analyze(str(out), B=100)
    assert "Forecast accuracy by method" in report


def test_fixed_prompt_reuses_summary_and_measures_anchoring(client, tmp_path):
    prompts = []
    out = tmp_path / "results"
    fc, props, cases = run(["AAA", "BBB", "CCC", "DDD"], [2019, 2020, 2021], ["masked"], str(out), None,
                           generate=fake_generate(prompts), model="fake", client=client,
                           prompts=["original", "fixed"])
    summaries = [p for p in prompts if "extracting forward-looking signals" in p]
    proposals = [p for p in prompts if "extracting forward-looking signals" not in p]
    assert len(proposals) == 2 * len(summaries)              # one summary feeds both prompts
    assert sum('"value": 0.28' in p for p in proposals) == len(summaries)
    fixed = [p for p in proposals if '"value": <decimal>' in p]
    assert len(fixed) == len(summaries)
    assert not any('"value": 0.28' in p or "0.28 = 28%" in p for p in fixed)
    assert {"llm_medium_fixed", "llm_high_fixed"} <= set(fc["variant"])
    assert os.path.exists(out / "llm_cache" / "AAA_2020_masked_fixed.json")

    report = analyze.analyze(str(out), B=100)
    anchor = pd.read_csv(out / "table_anchoring.csv").set_index("prompt")
    assert anchor.loc["original", "share_equal_0.28"] == 1.0
    assert anchor.loc["fixed", "share_equal_0.28"] == 0.0
    assert "Prompt anchoring" in report

    # Re-running makes no new calls, and an original-only run reuses the same cache.
    n = len(prompts)
    run(["AAA"], [2020], ["masked"], str(out), None, generate=fake_generate(prompts),
        model="fake", client=client, prompts=["original"])
    assert len(prompts) == n


def test_company_without_gross_profit_tag_uses_cost_of_revenue(client):
    # Regression: an empty GrossProfit series used to turn the date index into
    # plain objects, crashing 76 real cases (Alphabet, Walmart, ...).
    facts = sec_data.company_facts(client, sec_data.ticker_to_cik(client, "EEE"))
    df = sec_data.annual_statements(facts)
    assert isinstance(df.index, pd.DatetimeIndex)
    assert (df["Gross Profit"] / df["Total Revenue"]).between(0.2, 0.4).all()
    fc, _, cases = run(["EEE"], [2020, 2021], ["masked"], "/tmp/eee_results", None, client=client)
    assert set(cases["status"]) == {"baseline_only"}


def test_fiscal_year_ending_in_early_january_keeps_its_year():
    # J&J's FY2020 ended January 3, 2021; it must not collide with FY2021.
    filings = pd.DataFrame({
        "form": ["10-K"] * 3,
        "reportDate": ["2019-12-29", "2021-01-03", "2022-01-02"],
        "filingDate": ["2020-02-18", "2021-02-22", "2022-02-17"],
        "accessionNumber": ["a-1", "a-2", "a-3"], "primaryDocument": ["x", "y", "z"],
    })
    reports = sec_data.annual_reports({"cik": "0000200406", "filings": filings})
    assert list(reports["fiscal_year"]) == [2019, 2020, 2021]


def test_historical_cik_override(client):
    assert sec_data.ticker_to_cik(client, "XOM") == "0000034088"


def test_cached_answer_is_recomputed_when_mdna_changes(client, tmp_path):
    out = tmp_path / "results"
    prompts = []
    run(["AAA"], [2020], ["masked"], str(out), None, generate=fake_generate(prompts),
        model="fake", client=client)
    n = len(prompts)
    path = out / "llm_cache" / "AAA_2020_masked.json"
    cached = json.loads(path.read_text())
    # Simulate an answer saved by the old extractor: "no MD&A", no fingerprint.
    cached.update({"status": "no_mdna", "signals": {}, "proposals": {}})
    cached.pop("mdna_sha1")
    path.write_text(json.dumps(cached))
    run(["AAA"], [2020], ["masked"], str(out), None, generate=fake_generate(prompts),
        model="fake", client=client)
    assert len(prompts) > n                                   # recomputed
    assert json.loads(path.read_text())["status"] == "ok"
    # A changed fingerprint also forces a recompute.
    cached = json.loads(path.read_text()); cached["mdna_sha1"] = "stale"
    path.write_text(json.dumps(cached)); n = len(prompts)
    run(["AAA"], [2020], ["masked"], str(out), None, generate=fake_generate(prompts),
        model="fake", client=client)
    assert len(prompts) > n
