"""Hide company identity from the LLM.

Gemini was trained on text written after these filings, so it may already
"know" how, say, NVIDIA's revenue turned out in 2023. If the model recognizes
the company, its forecasts can look accurate for the wrong reason. Masking the
company name and ticker in the MD&A and prompt reduces (but cannot remove)
that look-ahead advantage: product names and figures may still give it away.
Comparing masked and named runs measures how much the model's memory helps.
"""

import re

MASK = "the Company"

_SUFFIXES = {
    "INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "LTD",
    "LIMITED", "PLC", "LLC", "LP", "HOLDINGS", "HOLDING", "GROUP", "NV", "SA",
    "AG", "SE", "THE", "DE", "NEW",
}
# First words too generic to mask on their own ("General" Electric, etc.)
_GENERIC_FIRST_WORDS = {
    "GENERAL", "INTERNATIONAL", "UNITED", "AMERICAN", "NATIONAL", "TEXAS",
    "HOME", "THE", "FIRST", "WESTERN", "EASTERN", "SOUTHERN", "NORTHERN",
    "ADVANCED", "APPLIED", "UNION", "PACIFIC", "DIGITAL", "BANK", "CONSOLIDATED",
}


def name_variants(name: str, former_names=(), ticker: str = "") -> list[str]:
    """Ways a company refers to itself, longest first."""
    variants = set()
    for n in [name, *former_names]:
        if not n:
            continue
        clean = re.sub(r"/[A-Z]{2}/?", " ", n)          # "APPLE INC /CA/" -> "APPLE INC"
        clean = re.sub(r"[.,]", " ", clean)
        words = [w for w in clean.split() if w]
        core = [w for w in words if w.upper() not in _SUFFIXES]
        if words:
            variants.add(" ".join(words))
        if core:
            variants.add(" ".join(core))
            first = core[0]
            if len(first) >= 4 and first.upper() not in _GENERIC_FIRST_WORDS:
                variants.add(first)
    variants = {v for v in variants if len(v) >= 3}
    return sorted(variants, key=len, reverse=True)


def mask_text(text: str, variants: list[str], ticker: str = "") -> str:
    """Replace every name variant (case-insensitive) and the ticker with 'the Company'."""
    if not text:
        return text
    for v in variants:
        pattern = r"\b" + r"\s+".join(re.escape(p) for p in v.split()) + r"\b"
        text = re.sub(pattern, MASK, text, flags=re.IGNORECASE)
    if ticker and len(ticker) >= 2:
        text = re.sub(r"\b" + re.escape(ticker.upper()) + r"\b", MASK, text)
    return text
