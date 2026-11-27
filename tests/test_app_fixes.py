"""Regression tests for the app fixes: statement order and override threshold."""

import os

import pandas as pd

import config
from agent.assumption_analyst import (
    apply_proposals, applied_keys_from_trace, meets_threshold,
)
from models.three_statement_model import latest_value

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATES = pd.to_datetime(["2022-06-30", "2023-06-30", "2024-06-30", "2025-06-30"])
VALUES = [78.0, 80.0, 95.0, 112.0]


def test_latest_value_is_order_independent():
    oldest_first = pd.DataFrame({"Total Debt": VALUES}, index=DATES)          # FMP order
    newest_first = oldest_first.iloc[::-1]                                     # yfinance order
    assert latest_value(oldest_first, "Total Debt") == 112.0
    assert latest_value(newest_first, "Total Debt") == 112.0


def test_latest_value_skips_missing_and_defaults():
    df = pd.DataFrame({"Debt": [1.0, 2.0, None]}, index=DATES[:3])
    assert latest_value(df, "Debt") == 2.0
    assert latest_value(df, "Missing column", default=None) is None
    assert latest_value(None, "Debt") == 0.0


def test_orchestrator_has_no_positional_latest_year_reads():
    # The bug was iloc[0] reads that assumed newest-first data.
    src = open(os.path.join(ROOT, "agent", "orchestrator.py"), encoding="utf-8").read()
    assert "iloc[0]" not in src
    assert 'min_confidence="medium"' not in src          # threshold comes from config only


def test_threshold_is_a_single_setting():
    assert config.MIN_OVERRIDE_CONFIDENCE == "medium"
    assert meets_threshold("high") and meets_threshold("medium") and not meets_threshold("low")
    assert meets_threshold("high", "high") and not meets_threshold("medium", "high")


def test_apply_proposals_records_exactly_what_it_applied():
    base = {"revenue_growth_high": 0.10, "gross_margin": 0.40}
    proposals = {
        "revenue_growth_high": {"value": 0.08, "confidence": "medium"},
        "gross_margin_terminal": {"value": None, "confidence": "high"},     # no value: not applied
        "net_margin_terminal": {"value": "n/a", "confidence": "high"},      # not numeric: not applied
        "operating_margin_terminal": {"value": 0.2, "confidence": "low"},   # below threshold
        "made_up_key": {"value": 0.5, "confidence": "high"},                # not allowed
    }
    applied = []
    out = apply_proposals(base, proposals, applied_keys=applied)
    assert applied == ["revenue_growth_high"]
    assert out["revenue_growth_high"] == 0.08 and "made_up_key" not in out
    assert base["revenue_growth_high"] == 0.10                              # input not mutated


def test_report_marks_use_recorded_keys_with_fallback_for_old_traces():
    assert applied_keys_from_trace({"applied_keys": ["revenue_growth_high"], "proposals": {}}) == {"revenue_growth_high"}
    old_trace = {"min_confidence_used": "high", "proposals": {
        "revenue_growth_high": {"value": 0.1, "confidence": "high"},
        "gross_margin_terminal": {"value": 0.4, "confidence": "medium"}}}
    assert applied_keys_from_trace(old_trace) == {"revenue_growth_high"}
    assert applied_keys_from_trace({}) == set()
