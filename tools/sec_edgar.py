"""Fetch SEC EDGAR filings (10-K, 10-Q) for a given ticker."""

import re

import requests
# import json
from bs4 import BeautifulSoup
from typing import Optional
from config import SEC_EDGAR_USER_AGENT

HEADERS = {"User-Agent": SEC_EDGAR_USER_AGENT}
BASE_URL = "https://efts.sec.gov/LATEST"
SUBMISSIONS_URL = "https://data.sec.gov/submissions"


def get_cik(ticker: str) -> Optional[str]:
    """Resolve ticker to CIK number."""
    url = "https://www.sec.gov/files/company_tickers.json"
    resp = requests.get(url, headers=HEADERS)
    resp.raise_for_status()
    data = resp.json()
    ticker_upper = ticker.upper()
    for entry in data.values():
        if entry["ticker"] == ticker_upper:
            return str(entry["cik_str"]).zfill(10)
    return None


def get_recent_filings(cik: str, form_type: str = "10-K", count: int = 3) -> list[dict]:
    """Get metadata for recent filings of a given type."""
    url = f"{SUBMISSIONS_URL}/CIK{cik}.json"
    resp = requests.get(url, headers=HEADERS)
    resp.raise_for_status()
    data = resp.json()

    recent = data.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    accessions = recent.get("accessionNumber", [])
    dates = recent.get("filingDate", [])
    primary_docs = recent.get("primaryDocument", [])

    filings = []
    for i, form in enumerate(forms):
        if form == form_type and len(filings) < count:
            filings.append({
                "form": form,
                "accession": accessions[i],
                "date": dates[i],
                "primary_doc": primary_docs[i],
                "url": (
                    f"https://www.sec.gov/Archives/edgar/data/"
                    f"{cik.lstrip('0')}/{accessions[i].replace('-', '')}/{primary_docs[i]}"
                ),
            })
    return filings


def fetch_filing_text(filing_url: str, max_chars: int = 80_000) -> str:
    """Download and extract plain text from an SEC filing HTML page.

    Truncates to max_chars to keep context manageable for the LLM.
    """
    resp = requests.get(filing_url, headers=HEADERS)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove scripts/styles
    for tag in soup(["script", "style"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    return text[:max_chars]


# A real section heading starts its own line: "Item 7." followed by the title,
# sometimes on the next line. Cross-references sit mid-sentence ("... see Part
# II, Item 7 of this Form 10-K", "... Notes to Financial Statements (Part II,
# Item 8 of this Form 10-K)") and must not be mistaken for section boundaries.
_MDNA_HEADING = re.compile(
    r"^[ \t]*item\s*7\s*[.:\-\u2013\u2014]?\s*(?:\n\s*)?(?:management.?s\s+discussion|md\s*&\s*a)",
    re.IGNORECASE | re.MULTILINE,
)
_NEXT_HEADING = re.compile(
    r"^[ \t]*item\s*(?:7a\s*[.:\-\u2013\u2014]?\s*(?:\n\s*)?quantitative"
    r"|8\s*[.:\-\u2013\u2014]?\s*(?:\n\s*)?(?:consolidated\s+)?financial\s+statements)",
    re.IGNORECASE | re.MULTILINE,
)


def extract_mdna(full_text: str, max_chars: int = 25_000) -> Optional[str]:
    """Extract the MD&A section (Item 7) from a 10-K filing's plain text.

    Finds every line that starts an "Item 7. Management's Discussion..."
    heading (the table of contents and the real section both qualify), runs
    each to the next "Item 7A. Quantitative..." or "Item 8. Financial
    Statements..." heading, and keeps the longest span. The table-of-contents
    entry is only a line long, so the real section wins.

    Earlier versions matched any "Item 7" and "Item 8" text, so cross-
    references inside the filing were taken as section boundaries. For Apple,
    Microsoft and Coca-Cola that returned the table of contents, risk-factor
    boilerplate or a few hundred characters instead of the MD&A.

    Returns the first max_chars characters, or None if no MD&A heading with
    at least 500 characters of content is found.
    """
    best = ""
    for heading in _MDNA_HEADING.finditer(full_text):
        nxt = _NEXT_HEADING.search(full_text, heading.end())
        stop = nxt.start() if nxt else len(full_text)
        section = full_text[heading.start():stop].strip()
        if len(section) > len(best):
            best = section
    if len(best) < 500:
        return None
    return best[:max_chars]


def get_10k_text(ticker: str, max_chars: int = 1_000_000) -> Optional[str]:
    """Convenience: get the most recent 10-K text for a ticker.

    Default max_chars is 1M so Item 7 (MD&A) is captured even in very large
    filings (Coca-Cola's MD&A starts past 250K characters).
    The extract_mdna() function trims to 25K before sending to LLM.
    """
    cik = get_cik(ticker)
    if not cik:
        return None
    filings = get_recent_filings(cik, form_type="10-K", count=1)
    if not filings:
        return None
    return fetch_filing_text(filings[0]["url"], max_chars=max_chars)