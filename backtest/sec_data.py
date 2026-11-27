"""Point-in-time annual financials and historical 10-K filings from SEC EDGAR.

Two rules keep the backtest free of look-ahead bias:

1. History is "as known at the time". For an as-of 10-K filed on date F, every
   historical figure comes from filings made on or before F, so later
   restatements never leak back into the inputs.
2. Actuals are "as first reported". The outcome for a later fiscal year is the
   figure in the first 10-K that reported it, which is what an analyst would
   have been scored against at the time.

Data sources (free, no API key, but the SEC requires a contact e-mail in the
User-Agent header and at most 10 requests per second):
  - https://www.sec.gov/files/company_tickers.json
  - https://data.sec.gov/submissions/CIK##########.json
  - https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json
"""

import hashlib
import json
import logging
import os
import time
from typing import Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"

# XBRL tags for each line item. Companies switch tags over time (for example
# SalesRevenueNet before 2018, RevenueFromContractWithCustomer... after), so
# several are checked for every period.
REVENUE_TAGS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
]
GROSS_PROFIT_TAGS = ["GrossProfit"]
COST_OF_REVENUE_TAGS = [
    "CostOfRevenue",
    "CostOfGoodsAndServicesSold",
    "CostOfGoodsSold",
    "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
]
OPERATING_INCOME_TAGS = ["OperatingIncomeLoss"]
NET_INCOME_TAGS = ["NetIncomeLoss", "ProfitLoss"]

ANNUAL_MIN_DAYS, ANNUAL_MAX_DAYS = 330, 400


# ----------------------------------------------------------------------
# HTTP client with disk cache and rate limiting
# ----------------------------------------------------------------------

class SECClient:
    """Fetches SEC URLs politely and caches every response on disk.

    Re-running the backtest therefore costs no extra requests, and the exact
    inputs used for a run are preserved for reproducibility.
    """

    def __init__(self, cache_dir: str, user_agent: str, min_interval: float = 0.15):
        if not user_agent or "example.com" in user_agent:
            logger.warning(
                "SEC_EDGAR_USER_AGENT should contain your real name and e-mail "
                "(e.g. 'Mithil Kadam mithil.kadam@rutgers.edu'); the SEC may block requests otherwise."
            )
        self.cache_dir = cache_dir
        self.headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
        self.min_interval = min_interval
        self._last_request = 0.0
        os.makedirs(cache_dir, exist_ok=True)

    def _cache_path(self, url: str, ext: str) -> str:
        key = hashlib.sha1(url.encode()).hexdigest()[:20]
        return os.path.join(self.cache_dir, f"{key}.{ext}")

    def _download(self, url: str) -> str:
        """Fetch a URL with throttling and retries. Overridden in tests."""
        for attempt in range(5):
            wait = self.min_interval - (time.time() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.time()
            resp = requests.get(url, headers=self.headers, timeout=60)
            if resp.status_code in (429, 500, 502, 503, 504):
                delay = 2 ** (attempt + 1)
                logger.warning(f"SEC returned {resp.status_code} for {url}; retrying in {delay}s")
                time.sleep(delay)
                continue
            resp.raise_for_status()
            return resp.text
        raise RuntimeError(f"SEC request kept failing: {url}")

    def get_text(self, url: str) -> str:
        path = self._cache_path(url, "txt")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return f.read()
        text = self._download(url)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return text

    def get_json(self, url: str) -> dict:
        return json.loads(self.get_text(url))


# ----------------------------------------------------------------------
# Company metadata and filings
# ----------------------------------------------------------------------

# The SEC ticker list is current, not historical. When a ticker moves to a new
# legal entity, the old filings stay under the old CIK.
HISTORICAL_CIK = {
    "XOM": "0000034088",  # Exxon Mobil Corp; the ticker now maps to ExxonMobil Holdings Corp (CIK 2115436)
}


def ticker_to_cik(client: SECClient, ticker: str) -> Optional[str]:
    if ticker.upper() in HISTORICAL_CIK:
        return HISTORICAL_CIK[ticker.upper()]
    data = client.get_json(TICKERS_URL)
    t = ticker.upper().replace(".", "-")
    for entry in data.values():
        if entry["ticker"].upper() == t:
            return str(entry["cik_str"]).zfill(10)
    return None


def company_profile(client: SECClient, cik: str) -> dict:
    """Name, former names, industry and the full filing history."""
    sub = client.get_json(SUBMISSIONS_URL.format(name=f"CIK{cik}.json"))
    frames = [pd.DataFrame(sub.get("filings", {}).get("recent", {}))]
    for extra in sub.get("filings", {}).get("files", []):
        older = client.get_json(SUBMISSIONS_URL.format(name=extra["name"]))
        frames.append(pd.DataFrame(older))
    filings = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return {
        "cik": cik,
        "name": sub.get("name", ""),
        "former_names": [f.get("name", "") for f in sub.get("formerNames", [])],
        "sector": sub.get("sicDescription", "Unknown"),
        "fiscal_year_end": sub.get("fiscalYearEnd"),
        "filings": filings,
    }


def annual_reports(profile: dict) -> pd.DataFrame:
    """Original 10-K filings (no amendments), one row per fiscal year."""
    f = profile["filings"]
    if f.empty:
        return f
    tenk = f[f["form"] == "10-K"].copy()
    tenk = tenk[tenk["reportDate"].astype(str).str.len() > 0]
    tenk["reportDate"] = pd.to_datetime(tenk["reportDate"])
    tenk["filingDate"] = pd.to_datetime(tenk["filingDate"])
    tenk = tenk.sort_values("filingDate").drop_duplicates("reportDate", keep="first")
    cik_int = str(int(profile["cik"]))
    tenk["url"] = [
        ARCHIVE_URL.format(cik=cik_int, acc=a.replace("-", ""), doc=d)
        for a, d in zip(tenk["accessionNumber"], tenk["primaryDocument"])
    ]
    # Label by the year the fiscal year mostly falls in: 52/53-week years can
    # end in the first days of January (J&J's FY2020 ended January 3, 2021).
    tenk["fiscal_year"] = (tenk["reportDate"] - pd.Timedelta(days=7)).dt.year
    return tenk.sort_values("reportDate").reset_index(drop=True)


def filing_text(client: SECClient, url: str, max_chars: int = 1_000_000) -> str:
    """Plain text of a filing (same extraction as tools.sec_edgar.fetch_filing_text).

    The cap matches tools.sec_edgar.get_10k_text, so the backtest reads the
    same text the app does.
    """
    html = client.get_text(url)
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)[:max_chars]


# ----------------------------------------------------------------------
# XBRL facts -> point-in-time annual statements
# ----------------------------------------------------------------------

def _tag_records(facts: dict, tags: list[str]) -> pd.DataFrame:
    """Annual USD facts for the given tags from 10-K-family filings."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    rows = []
    for tag in tags:
        for v in gaap.get(tag, {}).get("units", {}).get("USD", []):
            if not str(v.get("form", "")).startswith("10-K"):
                continue
            if not v.get("start") or not v.get("end"):
                continue
            rows.append({
                "tag": tag, "start": v["start"], "end": v["end"],
                "val": float(v["val"]), "filed": v["filed"],
            })
    if not rows:
        return pd.DataFrame(columns=["tag", "start", "end", "val", "filed"])
    df = pd.DataFrame(rows)
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    days = (df["end"] - df["start"]).dt.days
    return df[(days >= ANNUAL_MIN_DAYS) & (days <= ANNUAL_MAX_DAYS)]


def _pick(records: pd.DataFrame, cutoff: Optional[pd.Timestamp], how: str) -> pd.DataFrame:
    """One value per (tag, period end): latest known by cutoff, or first reported."""
    r = records if cutoff is None else records[records["filed"] <= cutoff]
    if r.empty:
        return r
    r = r.sort_values("filed")
    keep = "last" if how == "latest" else "first"
    return r.drop_duplicates(["tag", "end"], keep=keep)


def _series(facts: dict, tags: list[str], cutoff, how: str, combine: str) -> pd.Series:
    picked = _pick(_tag_records(facts, tags), cutoff, how)
    if picked.empty:
        # Typed empty index: an untyped one turns the combined frame's dates
        # into plain objects (e.g. companies with no GrossProfit tag).
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="end"))
    if combine == "max":
        # Revenue: different tags can describe the same total; the largest
        # is the most complete. Using the same rule every year keeps the
        # series consistent when a company switches tags.
        return picked.groupby("end")["val"].max()
    order = {t: i for i, t in enumerate(tags)}
    picked = picked.assign(rank=picked["tag"].map(order)).sort_values("rank")
    return picked.groupby("end")["val"].first()


def annual_statements(facts: dict, cutoff: Optional[pd.Timestamp] = None, how: str = "latest") -> pd.DataFrame:
    """Annual income-statement lines in the column names the model code expects.

    Index: fiscal period end dates (oldest first).
    Columns: Total Revenue, Gross Profit, Operating Income, Net Income.
    """
    rev = _series(facts, REVENUE_TAGS, cutoff, how, "max")
    gp = _series(facts, GROSS_PROFIT_TAGS, cutoff, how, "first")
    cost = _series(facts, COST_OF_REVENUE_TAGS, cutoff, how, "first")
    op = _series(facts, OPERATING_INCOME_TAGS, cutoff, how, "first")
    ni = _series(facts, NET_INCOME_TAGS, cutoff, how, "first")

    df = pd.DataFrame({"Total Revenue": rev, "Gross Profit": gp,
                       "Operating Income": op, "Net Income": ni})
    if not cost.empty:
        derived = df["Total Revenue"] - cost.reindex(df.index)
        df["Gross Profit"] = df["Gross Profit"].fillna(derived)
    df = df[df["Total Revenue"].notna() & (df["Total Revenue"] > 0)]
    df.index = pd.DatetimeIndex(df.index)
    return df.sort_index()


def company_facts(client: SECClient, cik: str) -> dict:
    return client.get_json(FACTS_URL.format(cik=cik))
