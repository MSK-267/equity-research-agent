"""Comparable company analysis - compute relative valuation multiples."""

import os
import logging
import requests
import pandas as pd

logger = logging.getLogger(__name__)

FMP_API_KEY = os.getenv("FMP_API_KEY")
FMP_BASE = "https://financialmodelingprep.com/stable"


def _fetch_peer_data_fmp(ticker: str) -> dict | None:
    """Fetch key multiples for a single ticker via FMP stable API.

    Uses two endpoints:
      - /profile for name, market cap, price
      - /key-metrics for P/E, EV/EBITDA, EV/Revenue, margins
    """
    try:
        # Profile
        resp = requests.get(
            f"{FMP_BASE}/profile",
            params={"symbol": ticker, "apikey": FMP_API_KEY},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        if not data:
            return None
        p = data[0] if isinstance(data, list) else data
        if isinstance(p, dict) and "Error Message" in p:
            return None

        price = p.get("price") or 0
        mkt_cap = p.get("mktCap") or 0

        row = {
            "Ticker": ticker,
            "Name": p.get("companyName", ticker),
            "Market Cap ($B)": round(mkt_cap / 1e9, 2),
            "EV ($B)": None,
            "P/E": None,
            "Fwd P/E": None,
            "EV/EBITDA": None,
            "EV/Revenue": None,
            "Profit Margin": None,
            "Revenue Growth": None,
        }

        # Key metrics (TTM)
        km_resp = requests.get(
            f"{FMP_BASE}/key-metrics-ttm",
            params={"symbol": ticker, "apikey": FMP_API_KEY},
            timeout=10,
        )
        if km_resp.status_code == 200:
            km_data = km_resp.json()
            if km_data:
                km = km_data[0] if isinstance(km_data, list) else km_data
                if isinstance(km, dict) and "Error Message" not in km:
                    ev = km.get("enterpriseValueTTM") or km.get("enterpriseValue")
                    row["EV ($B)"] = round(ev / 1e9, 2) if ev else round(mkt_cap / 1e9, 2)
                    row["P/E"] = km.get("peRatioTTM") or km.get("priceEarningsRatioTTM")
                    row["EV/EBITDA"] = km.get("evToEBITDATTM") or km.get("enterpriseValueOverEBITDATTM")
                    row["EV/Revenue"] = km.get("evToSalesTTM") or km.get("evToRevenueTTM") or km.get("priceToSalesRatioTTM")
                    row["Profit Margin"] = km.get("netProfitMarginTTM") or km.get("profitMarginsTTM")
                    row["Revenue Growth"] = km.get("revenueGrowthTTM") or km.get("revenueGrowth")
                    # Forward P/E not in key-metrics, approximate from profile
                    row["Fwd P/E"] = None

        return row
    except Exception as e:
        logger.warning(f"[comps] FMP fetch failed for {ticker}: {e}")
        return None


def _fetch_peer_data_yf(ticker: str) -> dict | None:
    """Fetch key multiples for a single ticker via yfinance."""
    try:
        import yfinance as yf
        info = yf.Ticker(ticker).info or {}
        if not info:
            return None
        return {
            "Ticker": ticker,
            "Name": info.get("longName", ticker),
            "Market Cap ($B)": round((info.get("marketCap", 0) or 0) / 1e9, 2),
            "EV ($B)": round((info.get("enterpriseValue", 0) or 0) / 1e9, 2),
            "P/E": info.get("trailingPE"),
            "Fwd P/E": info.get("forwardPE"),
            "EV/EBITDA": info.get("enterpriseToEbitda"),
            "EV/Revenue": info.get("enterpriseToRevenue"),
            "Profit Margin": info.get("profitMargins"),
            "Revenue Growth": info.get("revenueGrowth"),
        }
    except Exception as e:
        logger.warning(f"[comps] yfinance fetch failed for {ticker}: {e}")
        return None


def get_comps_table(peer_tickers: list[str]) -> pd.DataFrame:
    """Build a comps table with key multiples for a list of tickers.

    Uses FMP if FMP_API_KEY is set (production), falls back to yfinance.
    Each ticker is fetched independently - failures are skipped silently.
    """
    rows = []
    for ticker in peer_tickers:
        row = None
        if FMP_API_KEY:
            row = _fetch_peer_data_fmp(ticker)
        if row is None:
            row = _fetch_peer_data_yf(ticker)
        if row is not None:
            rows.append(row)

    if not rows:
        logger.warning("[comps] No peer data fetched - returning empty DataFrame")
        return pd.DataFrame()

    return pd.DataFrame(rows)


def compute_implied_valuation(
    comps_df: pd.DataFrame,
    target_ebitda: float,
    target_revenue: float,
    target_net_income: float,
    shares_outstanding: float,
) -> dict:
    """Compute implied share price using median peer multiples."""
    medians = comps_df.median(numeric_only=True)

    results = {}
    if pd.notna(medians.get("EV/EBITDA")) and target_ebitda > 0:
        implied_ev = medians["EV/EBITDA"] * target_ebitda
        results["ev_ebitda_implied_price"] = implied_ev / shares_outstanding

    if pd.notna(medians.get("EV/Revenue")) and target_revenue > 0:
        implied_ev = medians["EV/Revenue"] * target_revenue
        results["ev_revenue_implied_price"] = implied_ev / shares_outstanding

    if pd.notna(medians.get("P/E")) and target_net_income > 0:
        eps = target_net_income / shares_outstanding
        results["pe_implied_price"] = medians["P/E"] * eps

    results["median_multiples"] = medians.to_dict()
    return results