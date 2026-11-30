import numpy as np
import pandas as pd
import pytest

import models.monte_carlo as mc
from backtest.mc_coverage import loco_coverage
from backtest.run import run
from models.dcf import run_dcf
from models.three_statement_model import project_free_cash_flow, project_income_statement
from tests.fake_sec import FakeSECClient

HIST = pd.DataFrame({"Total Revenue": [80.0, 90.0, 100.0], "Net Income": [8.0, 9.5, 11.0]},
                    index=pd.to_datetime(["2023-12-31", "2024-12-31", "2025-12-31"]))
ASSUME = {"revenue_growth_high": 0.12, "revenue_growth_terminal": 0.025, "gross_margin": 0.4,
          "operating_margin": 0.2, "net_margin": 0.11, "net_margin_terminal": 0.14,
          "da_pct_revenue": 0.04, "capex_pct_revenue": 0.05, "nwc_pct_revenue": 0.1,
          "last_historical_revenue": 100.0}
DCF_ARGS = dict(wacc=0.09, terminal_growth=0.025, shares_outstanding=10.0, net_debt=20.0,
                annual_share_reduction=0.01)


def _proj():
    proj = project_income_statement(HIST, ASSUME)
    return proj, project_free_cash_flow(proj, ASSUME)


def _cases(n_companies=30, per=4, seed=1):
    rng = np.random.default_rng(seed)
    n = n_companies * per
    return mc.ErrorCases(rng.normal(0, [0.1, 0.18, 0.25], (n, 3)), rng.normal(0, [0.02, 0.03, 0.04], (n, 3)),
                         np.repeat([f"C{i}" for i in range(n_companies)], per), "synthetic")


def test_no_noise_reproduces_the_dcf_base_price():
    proj, fcf = _proj()
    base = run_dcf(fcf, **DCF_ARGS)["base_price"]
    out = mc.run_monte_carlo_dcf(proj, ASSUME, cases=None, wacc_sd=0, tg_halfwidth=0, n_sims=20, **DCF_ARGS)
    assert out["median"] == pytest.approx(base, rel=1e-12)
    assert out["p5"] == pytest.approx(base, rel=1e-12)


def test_simulation_is_reproducible_ordered_and_respects_wacc_floor():
    proj, _ = _proj()
    a = mc.run_monte_carlo_dcf(proj, ASSUME, cases=_cases(), market_price=25.0, **DCF_ARGS)
    b = mc.run_monte_carlo_dcf(proj, ASSUME, cases=_cases(), market_price=25.0, **DCF_ARGS)
    assert a == b                                                   # same seed, same answer
    assert a["p5"] < a["p25"] < a["median"] < a["p75"] < a["p95"]
    assert 0 <= a["prob_above_market"] <= 1 and a["calibration_companies"] == 30
    sim = mc.simulate_prices(proj["Total Revenue"].to_numpy(), proj["Net Margin"].to_numpy(), ASSUME,
                             0.03, 0.025, 10.0, 0.0, 0.0, None, 2000, 0.02, 0.01, 0.01, 0)
    assert (sim["wacc"] - sim["terminal_growth"] >= 0.01 - 1e-12).all()


def test_higher_market_price_lowers_probability_above_it():
    proj, _ = _proj()
    probs = [mc.run_monte_carlo_dcf(proj, ASSUME, cases=_cases(), market_price=p, **DCF_ARGS)["prob_above_market"]
             for p in (5.0, 20.0, 60.0)]
    assert probs[0] > probs[1] > probs[2]


def test_load_error_cases_from_a_backtest_run(tmp_path):
    client = FakeSECClient(str(tmp_path / "sec"))
    run(["AAA", "BBB", "CCC", "DDD", "EEE"], [2018, 2019, 2020, 2021, 2022], ["masked"],
        str(tmp_path / "res"), None, client=client)
    cases = mc.load_error_cases(str(tmp_path / "res" / "forecasts.csv"))
    assert len(cases) == 25 and cases.rev_log_error.shape == (25, 3)
    fc = pd.read_csv(tmp_path / "res" / "forecasts.csv")
    row = fc[(fc.ticker == "AAA") & (fc.asof_year == 2020) & (fc.variant == "ratio_baseline")
             & (fc.metric == "revenue") & (fc.horizon == 2)].iloc[0]
    i = np.flatnonzero(cases.company == "AAA")[2]                  # cases sorted by ticker, then year
    assert cases.rev_log_error[i, 1] == pytest.approx(np.log(row.actual / row.predicted))


def test_coverage_is_near_nominal_when_errors_are_exchangeable():
    cov = loco_coverage(_cases(n_companies=60, per=5, seed=3))
    assert (abs(cov["coverage"] - cov["nominal"]) < 0.06).all()


def test_missing_calibration_file_skips_simulation(monkeypatch):
    import config
    monkeypatch.setattr(config, "MC_CALIBRATION_FILE", "does/not/exist.csv")
    assert mc.load_default_cases() is None


def test_markdown_report_shows_monte_carlo():
    import agent.orchestrator as o
    proj, fcf = _proj()
    dcf = run_dcf(fcf, **DCF_ARGS)
    dcf["monte_carlo"] = mc.run_monte_carlo_dcf(proj, ASSUME, cases=_cases(), market_price=25.0, **DCF_ARGS)
    text = o._fallback_report({"ticker": "TEST", "info": {"name": "Test Co", "current_price": 25.0},
                               "dcf": dcf, "assumptions": ASSUME, "analyst_trace": {}})
    assert "## Monte Carlo Valuation" in text and "80% interval" in text
