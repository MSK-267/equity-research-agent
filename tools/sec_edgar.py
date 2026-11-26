"""Fetch SEC EDGAR filings (10-K, 10-Q) for a given ticker."""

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


def extract_mdna(full_text: str, max_chars: int = 25_000) -> Optional[str]:
    """Extract the MD&A section (Item 7) from a 10-K filing's plain text.

    Searches for Item 7 header, then captures text until the next Item header
    (Item 7A or Item 8). Skips table-of-contents references (< 500 chars).
    Returns None if Item 7 can't be located.
    """
    import re

    text_lower = full_text.lower()

    # Collect ALL Item 7 start positions (TOC + actual content)
    item7_patterns = [
        r"item\s*7[.\s\-–—]*management[\u2019']?s\s+discussion",
        r"item\s*7[.\s\-–—]*md\s*&\s*a",
        r"item\s*7\b",
    ]
    start_positions = []
    for pattern in item7_patterns:
        for match in re.finditer(pattern, text_lower):
            start_positions.append(match.start())
    start_positions = sorted(set(start_positions))

    if not start_positions:
        return None

    # End-boundary patterns
    end_patterns = [
        r"item\s*7a[.\s\-–—]",
        r"item\s*8[.\s\-–—]",
    ]

    # Try each start position — skip TOC entries (< 500 chars until next Item)
    for start_idx in start_positions:
        end_idx = len(full_text)
        for pattern in end_patterns:
            match = re.search(pattern, text_lower[start_idx + 100:])
            if match:
                candidate = start_idx + 100 + match.start()
                end_idx = min(end_idx, candidate)
                break

        mdna = full_text[start_idx:end_idx].strip()
        if len(mdna) >= 500:
            return mdna[:max_chars]

    return None


def get_10k_text(ticker: str, max_chars: int = 300_000) -> Optional[str]:
    """Convenience: get the most recent 10-K text for a ticker.

    Default max_chars is 300K to ensure Item 7 (MD&A) is captured even in
    very large filings (e.g. NVDA's 10-K where MD&A starts past 80K chars).
    The extract_mdna() function trims to 25K before sending to LLM.
    """
    cik = get_cik(ticker)
    if not cik:
        return None
    filings = get_recent_filings(cik, form_type="10-K", count=1)
    if not filings:
        return None
    return fetch_filing_text(filings[0]["url"], max_chars=max_chars)