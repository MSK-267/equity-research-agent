"""Financial data fetcher - FMP primary (cloud), yfinance fallback (local).

FMP (Financial Modeling Prep) works reliably from cloud IPs where yfinance
gets rate-limited. When FMP_API_KEY is set (Render env var), uses FMP.
Otherwise falls back to yfinance (local dev).

Auto-caches every successful fetch to cache/ for instant re-use.

Usage:
  Local dev:  just works (yfinance)
  Production: set FMP_API_KEY env var on Render
  Pre-cache:  python -m tools.yfinance_tool AAPL NVDA MSFT GS JPM
"""

import json
import os
import logging
import requests
import pandas as pd

logger = logging.getLogger(__name__)

FMP_API_KEY = os.getenv("FMP_API_KEY")
FMP_BASE = "https://financialmodelingprep.com/stable"
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "cache")


# ----------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------

def _cache_path(ticker: str) -> str:
    return os.path.join(CACHE_DIR, f"{ticker.upper()}.json")


def _load_cache(ticker: str) -> dict | None:
    path = _cache_path(ticker)
    if not os.path.exists(path):
        return None
    try:
        from io import StringIO
        with open(path, "r") as f:
            raw = json.load(f)
        result = {"info": raw["info"]}
        for key in ("income_statement", "balance_sheet", "cash_flow"):
            result[key] = pd.read_json(StringIO(raw[key]), orient="split")
        logger.info(f"[data] Loaded {ticker} from cache")
        return result
    except Exception as e:
        logger.warning(f"[data] Cache read failed for {ticker}: {e}")
        return None


def _save_cache(ticker: str, data: dict):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = _cache_path(ticker)
    try:
        raw = {"info": data["info"]}
        for key in ("income_statement", "balance_sheet", "cash_flow"):
            raw[key] = data[key].to_json(orient="split", date_format="iso")
        with open(path, "w") as f:
            json.dump(raw, f)
        logger.info(f"[data] Cached {ticker} -> {path}")
    except Exception as e:
        logger.warning(f"[data] Cache write failed for {ticker}: {e}")


# ----------------------------------------------------------------------
# FMP - primary data source (cloud-friendly)
# ----------------------------------------------------------------------

INCOME_MAP = {
    "revenue": "Total Revenue",
    "costOfRevenue": "Cost Of Revenue",
    "grossProfit": "Gross Profit",
    "operatingIncome": "Operating Income",
    "incomeBeforeTax": "Pre-Tax Income",
    "incomeTaxExpense": "Tax Provision",
    "netIncome": "Net Income",
    "ebitda": "EBITDA",
    "operatingExpenses": "Operating Expense",
    "researchAndDevelopmentExpenses": "Research Development",
    "sellingGeneralAndAdministrativeExpenses": "Selling General Administrative",
    "interestExpense": "Interest Expense",
    "depreciationAndAmortization": "Depreciation And Amortization",
    "eps": "Basic EPS",
    "epsdiluted": "Diluted EPS",
    "weightedAverageShsOut": "Basic Average Shares",
    "weightedAverageShsOutDil": "Diluted Average Shares",
}

BALANCE_MAP = {
    "totalCurrentAssets": "Current Assets",
    "totalCurrentLiabilities": "Current Liabilities",
    "cashAndCashEquivalents": "Cash And Cash Equivalents",
    "shortTermInvestments": "Other Short Term Investments",
    "cashAndShortTermInvestments": "Cash Cash Equivalents And Short Term Investments",
    "netReceivables": "Accounts Receivable",
    "inventory": "Inventory",
    "accountPayables": "Accounts Payable",
    "shortTermDebt": "Current Debt",
    "longTermDebt": "Long Term Debt",
    "totalDebt": "Total Debt",
    "totalAssets": "Total Assets",
    "totalLiabilities": "Total Liabilities Net Minority Interest",
    "totalStockholdersEquity": "Stockholders Equity",
    "totalEquity": "Total Equity Gross Minority Interest",
    "commonStock": "Common Stock",
    "retainedEarnings": "Retained Earnings",
    "otherCurrentAssets": "Other Current Assets",
    "otherCurrentLiabilities": "Other Current Liabilities",
    "goodwill": "Goodwill",
    "intangibleAssets": "Intangible Assets",
}

CASHFLOW_MAP = {
    "depreciationAndAmortization": "Depreciation And Amortization",
    "capitalExpenditure": "Capital Expenditure",
    "commonStockRepurchased": "Repurchase Of Capital Stock",
    "operatingCashFlow": "Operating Cash Flow",
    "netCashUsedForInvestingActivites": "Investing Cash Flow",
    "netCashUsedProvidedByFinancingActivities": "Financing Cash Flow",
    "freeCashFlow": "Free Cash Flow",
    "netIncome": "Net Income From Continuing Operations",
    "stockBasedCompensation": "Stock Based Compensation",
    "changeInWorkingCapital": "Change In Working Capital",
    "dividendsPaid": "Common Stock Dividend Paid",
}


def _fmp_get(endpoint: str, ticker: str, **params) -> list | dict | None:
    """Make an FMP stable API request.

    Stable API format: /stable/{endpoint}?symbol={ticker}&apikey={key}
    """
    params["apikey"] = FMP_API_KEY
    params["symbol"] = ticker
    url = f"{FMP_BASE}/{endpoint}"
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        # Check for FMP error responses
        if isinstance(data, dict) and ("Error Message" in data or "error" in data):
            err_msg = data.get("Error Message") or data.get("error", "Unknown FMP error")
            logger.warning(f"[fmp] {endpoint}?symbol={ticker}: {err_msg}")
            return None
        return data
    except Exception as e:
        logger.warning(f"[fmp] {endpoint}?symbol={ticker} failed: {e}")
        return None


def _fmp_to_dataframe(data: list, col_map: dict) -> pd.DataFrame:
    """Convert FMP response list -> yfinance-compatible DataFrame."""
    if not data:
        return pd.DataFrame()

    rows = []
    for item in data:
        row = {}
        for fmp_key, yf_key in col_map.items():
            if fmp_key in item:
                row[yf_key] = item[fmp_key]
        row["_date"] = item.get("date", item.get("fillingDate", ""))
        rows.append(row)

    df = pd.DataFrame(rows)
    if "_date" in df.columns:
        df.index = pd.to_datetime(df["_date"])
        df = df.drop(columns=["_date"])
    df = df.sort_index()  # oldest first, like yfinance .T
    if not df.empty:
        logger.info(f"[fmp] DataFrame dates: {df.index.tolist()} (oldest→newest)")
    return df


def _fmp_fetch_all(ticker: str) -> dict:
    """Fetch all data from FMP stable API and return in yfinance-compatible format.

    Stable API endpoints:
      /stable/profile?symbol=AAPL
      /stable/income-statement?symbol=AAPL&limit=4
      /stable/balance-sheet-statement?symbol=AAPL&limit=4
      /stable/cash-flow-statement?symbol=AAPL&limit=4
    """
    profile_data = _fmp_get("profile", ticker)
    if not profile_data:
        raise Exception(f"FMP profile failed for {ticker}")
    profile = profile_data[0] if isinstance(profile_data, list) else profile_data

    price = profile.get("price", 0)
    mkt_cap = profile.get("mktCap", 0)

    # Fetch statements first (need income_data for shares fallback)
    income_data = _fmp_get("income-statement", ticker, limit=4)
    balance_data = _fmp_get("balance-sheet-statement", ticker, limit=4)
    cashflow_data = _fmp_get("cash-flow-statement", ticker, limit=4)

    # Shares: prefer mkt_cap/price, fall back to weighted avg diluted shares
    shares = None
    if price and mkt_cap:
        shares = int(mkt_cap / price)
    if not shares and income_data:
        for row in income_data:
            diluted = row.get("weightedAverageShsOutDil")
            if diluted and diluted > 0:
                shares = int(diluted)
                break

    info = {
        "name": profile.get("companyName", ticker),
        "sector": profile.get("sector", "Unknown"),
        "industry": profile.get("industry", "Unknown"),
        "market_cap": mkt_cap,
        "currency": profile.get("currency", "USD"),
        "description": profile.get("description", ""),
        "current_price": price,
        "shares_outstanding": shares,
        "beta": profile.get("beta"),
        "trailing_pe": None,
        "forward_pe": None,
        "dividend_yield": profile.get("lastDiv", 0) / price if price else None,
        "revenueGrowth": None,
    }

    income_df = _fmp_to_dataframe(income_data or [], INCOME_MAP)
    balance_df = _fmp_to_dataframe(balance_data or [], BALANCE_MAP)
    cashflow_df = _fmp_to_dataframe(cashflow_data or [], CASHFLOW_MAP)

    if income_df.empty:
        raise Exception(f"FMP returned no income statement data for {ticker}")

    # revenueGrowth: most-recent YoY (iloc[-1] is newest after sort_index)
    if "Total Revenue" in income_df.columns and len(income_df) >= 2:
        rev = income_df["Total Revenue"].sort_index()
        info["revenueGrowth"] = float((rev.iloc[-1] / rev.iloc[-2]) - 1)

    return {
        "info": info,
        "income_statement": income_df,
        "balance_sheet": balance_df,
        "cash_flow": cashflow_df,
    }


# ----------------------------------------------------------------------
# yfinance - fallback for local dev
# ----------------------------------------------------------------------

def _yf_fetch_all(ticker: str) -> dict:
    """Fetch all data from yfinance."""
    import yfinance as yf
    stock = yf.Ticker(ticker)

    info = stock.info or {}
    info_dict = {
        "name": info.get("longName", ticker),
        "sector": info.get("sector", "Unknown"),
        "industry": info.get("industry", "Unknown"),
        "market_cap": info.get("marketCap"),
        "currency": info.get("currency", "USD"),
        "description": info.get("longBusinessSummary", ""),
        "current_price": info.get("currentPrice") or info.get("regularMarketPrice"),
        "shares_outstanding": info.get("sharesOutstanding"),
        "beta": info.get("beta"),
        "trailing_pe": info.get("trailingPE"),
        "forward_pe": info.get("forwardPE"),
        "dividend_yield": info.get("dividendYield"),
        "revenueGrowth": info.get("revenueGrowth"),
    }

    return {
        "info": info_dict,
        # yfinance returns newest-first; sort so both sources are oldest-first.
        "income_statement": stock.financials.T.sort_index(),
        "balance_sheet": stock.balance_sheet.T.sort_index(),
        "cash_flow": stock.cashflow.T.sort_index(),
    }


# ----------------------------------------------------------------------
# Public API - same signatures as before
# ----------------------------------------------------------------------

def get_company_info(ticker: str) -> dict:
    """Basic company profile."""
    data = get_all_statements(ticker)
    return data["info"]


def get_all_statements(ticker: str) -> dict:
    """Pull all three statements + info.

    Priority: cache -> FMP (if API key set) -> yfinance -> error.
    Auto-caches on success.
    """
    cached = _load_cache(ticker)
    if cached is not None:
        return cached

    if FMP_API_KEY:
        try:
            result = _fmp_fetch_all(ticker)
            _save_cache(ticker, result)
            logger.info(f"[data] Fetched {ticker} via FMP")
            return result
        except Exception as e:
            logger.warning(f"[data] FMP failed for {ticker}: {e}. Trying yfinance.")

    try:
        result = _yf_fetch_all(ticker)
        _save_cache(ticker, result)
        logger.info(f"[data] Fetched {ticker} via yfinance")
        return result
    except Exception as e:
        raise Exception(f"All data sources failed for {ticker}: {e}")


def get_income_statement(ticker: str, quarterly: bool = False) -> pd.DataFrame:
    if quarterly:
        import yfinance as yf
        return yf.Ticker(ticker).quarterly_financials.T
    return get_all_statements(ticker)["income_statement"]


def get_balance_sheet(ticker: str, quarterly: bool = False) -> pd.DataFrame:
    if quarterly:
        import yfinance as yf
        return yf.Ticker(ticker).quarterly_balance_sheet.T
    return get_all_statements(ticker)["balance_sheet"]


def get_cash_flow(ticker: str, quarterly: bool = False) -> pd.DataFrame:
    if quarterly:
        import yfinance as yf
        return yf.Ticker(ticker).quarterly_cashflow.T
    return get_all_statements(ticker)["cash_flow"]


def get_historical_prices(ticker: str, period: str = "5y") -> pd.DataFrame:
    import yfinance as yf
    return yf.Ticker(ticker).history(period=period)


def get_peer_tickers(ticker: str) -> list[str]:
    import yfinance as yf
    stock = yf.Ticker(ticker)
    try:
        recs = stock.recommendations
        if recs is not None and not recs.empty:
            return list(recs.head(10).index) if hasattr(recs.index, '__iter__') else []
    except Exception:
        pass
    return []


# ----------------------------------------------------------------------
# CLI: pre-populate cache
# Usage: python -m tools.yfinance_tool AAPL NVDA MSFT GS JPM
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)

    tickers = sys.argv[1:] or ["AAPL", "NVDA", "MSFT", "GS", "JPM"]
    print(f"Pre-caching financial data for: {tickers}")
    print(f"Source: {'FMP' if FMP_API_KEY else 'yfinance'}")

    for t in tickers:
        try:
            data = get_all_statements(t)
            print(f"  ok {t} -- {len(data['income_statement'])} years, "
                  f"sector={data['info']['sector']}")
        except Exception as e:
            print(f"  FAIL {t} -- {e}")

    print(f"\nCache: {CACHE_DIR}/")
    print("Commit cache/ and deploy.")