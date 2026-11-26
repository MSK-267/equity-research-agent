"""Fetch macroeconomic indicators from FRED."""

from fredapi import Fred
from config import FRED_API_KEY

fred = Fred(api_key=FRED_API_KEY)

MACRO_SERIES = {
    "fed_funds_rate": "FEDFUNDS",
    "cpi_yoy": "CPIAUCSL",
    "gdp_growth": "A191RL1Q225SBEA",
    "unemployment": "UNRATE",
    "ten_year_yield": "GS10",
    "sp500": "SP500",
}


def get_macro_snapshot() -> dict:
    """Pull the latest value for key macro indicators."""
    snapshot = {}
    for name, series_id in MACRO_SERIES.items():
        try:
            data = fred.get_series(series_id)
            snapshot[name] = {
                "value": round(float(data.dropna().iloc[-1]), 4),
                "date": str(data.dropna().index[-1].date()),
            }
        except Exception as e:
            snapshot[name] = {"value": None, "error": str(e)}
    return snapshot


def get_risk_free_rate() -> float:
    """Return the latest 10-year Treasury yield as decimal (e.g. 0.045)."""
    try:
        data = fred.get_series("GS10")
        return round(float(data.dropna().iloc[-1]) / 100, 4)
    except Exception:
        return 0.04  # fallback