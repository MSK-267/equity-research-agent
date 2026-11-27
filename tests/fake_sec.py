"""A small simulated SEC EDGAR for tests: six companies, 10-Ks for 2014-2025."""

import json
import math

from backtest import sec_data

COMPANIES = {
    # ticker: (cik, name, base revenue $bn, growth, gross margin, op margin)
    "AAA": (1, "Alpha Widgets Inc.", 10.0, 0.08, 0.40, 0.15),
    "BBB": (2, "Beta Systems Corp", 25.0, 0.03, 0.55, 0.25),
    "CCC": (3, "Gamma Foods Company", 40.0, 0.02, 0.35, 0.10),
    "DDD": (4, "Delta Chips Holdings, Inc.", 5.0, 0.20, 0.60, 0.30),
    "EEE": (5, "Epsilon Energy Corp", 60.0, -0.02, 0.30, 0.12),
    "FFF": (6, "Zeta Retail Inc", 80.0, 0.05, 0.25, 0.05),
}
YEARS = range(2014, 2026)
RESTATED = ("AAA", 2019, 1.10)  # AAA's FY2019 revenue is restated +10% in the FY2021 10-K


def _revenue(t, year):
    _, _, base, g, *_ = COMPANIES[t]
    wobble = 1 + 0.03 * math.sin(year * 1.7 + len(t))
    return base * 1e9 * (1 + g) ** (year - 2014) * wobble


def _facts(t):
    _, _, _, _, gm, om = COMPANIES[t]
    rev, gp, op, ni = [], [], [], []
    for fy in YEARS:                       # 10-K for fiscal year fy, filed Feb fy+1
        filed = f"{fy + 1}-02-15"
        for py in (fy - 2, fy - 1, fy):    # each 10-K reports three years
            if py < 2012:
                continue
            r = _revenue(t, py)
            if (t, py) == RESTATED[:2] and fy >= RESTATED[1] + 2:
                r *= RESTATED[2]
            base = {"start": f"{py}-01-01", "end": f"{py}-12-31", "form": "10-K",
                    "filed": filed, "fy": fy, "fp": "FY"}
            rev.append({**base, "val": r})
            m = 1 + 0.08 * math.cos(py * 2.3 + len(t))   # margins drift year to year
            gp.append({**base, "val": r * gm * m})
            op.append({**base, "val": r * om * m * m})
            ni.append({**base, "val": r * om * m * m * 0.75})
            # a quarterly fact that must be ignored
            rev.append({**base, "start": f"{py}-10-01", "val": r / 4})
    tag = "Revenues" if t != "BBB" else "RevenueFromContractWithCustomerExcludingAssessedTax"
    # EEE reports cost of revenue instead of gross profit (like Alphabet and Walmart).
    gp_tag, gp_vals = ("GrossProfit", gp) if t != "EEE" else (
        "CostOfRevenue", [{**g, "val": r["val"] - g["val"]} for g, r in zip(gp, rev[::2])])
    return {"facts": {"us-gaap": {
        tag: {"units": {"USD": rev}},
        gp_tag: {"units": {"USD": gp_vals}},
        "OperatingIncomeLoss": {"units": {"USD": op}},
        "NetIncomeLoss": {"units": {"USD": ni}},
    }}}


def _submissions(t):
    cik, name, *_ = COMPANIES[t]
    forms, acc, fdate, rdate, docs = [], [], [], [], []
    for fy in YEARS:
        forms += ["10-K", "10-Q"]
        acc += [f"0000000{cik}-{fy % 100:02d}-000001", f"0000000{cik}-{fy % 100:02d}-000009"]
        fdate += [f"{fy + 1}-02-15", f"{fy}-05-01"]
        rdate += [f"{fy}-12-31", f"{fy}-03-31"]
        docs += [f"{t.lower()}{fy}10k.htm", f"{t.lower()}{fy}10q.htm"]
    return {"name": name, "formerNames": [], "sicDescription": "Test Industry",
            "filings": {"recent": {"form": forms, "accessionNumber": acc, "filingDate": fdate,
                                   "reportDate": rdate, "primaryDocument": docs}, "files": []}}


def _tenk_html(t, fy):
    _, name, *_ = COMPANIES[t]
    short = name.split()[0]
    body = (f"{name} ({t}) believes demand will remain strong. " * 8 +
            f"{short}'s management expects margins to expand next year. " * 8)
    if t == "FFF" and fy == 2020:
        body = "See Exhibit 13."   # MD&A incorporated by reference -> too short
    return (f"<html><body><p>Table of contents</p><p>Item 7. Management's Discussion and Analysis 25</p>"
            f"<p>Item 8. Financial Statements 40</p><p>PART II</p>"
            f"<p>Item 7. Management's Discussion and Analysis of Financial Condition</p><p>{body}</p>"
            f"<p>Item 7A. Quantitative and Qualitative Disclosures</p><p>Item 8. Financial</p></body></html>")


class FakeSECClient(sec_data.SECClient):
    def __init__(self, cache_dir):
        super().__init__(cache_dir, "Test tester@test.edu", min_interval=0)
        self.requests = 0

    def _download(self, url):
        self.requests += 1
        if url == sec_data.TICKERS_URL:
            return json.dumps({str(i): {"cik_str": c[0], "ticker": t, "title": c[1]}
                               for i, (t, c) in enumerate(COMPANIES.items())})
        for t, (cik, *_rest) in COMPANIES.items():
            if url.endswith(f"CIK{cik:010d}.json") and "companyfacts" in url:
                return json.dumps(_facts(t))
            if url.endswith(f"submissions/CIK{cik:010d}.json"):
                return json.dumps(_submissions(t))
            for fy in YEARS:
                if url.endswith(f"/{t.lower()}{fy}10k.htm"):
                    return _tenk_html(t, fy)
        raise AssertionError(f"unexpected URL {url}")


def fake_generate(prompts_seen=None, fail_on=None):
    """Deterministic stand-in for Gemini that varies its answers by prompt."""
    def generate(prompt):
        if prompts_seen is not None:
            prompts_seen.append(prompt)
        if fail_on and fail_on in prompt:
            raise RuntimeError("simulated quota error")
        import hashlib
        h = int(hashlib.md5(prompt.encode()).hexdigest()[:8], 16)
        if "extracting forward-looking signals" in prompt:
            tone = ["bullish", "neutral", "cautious"][h % 3]
            return "```json\n" + json.dumps({"revenue_guidance": "no explicit guidance",
                                             "management_tone": tone}) + "\n```"
        confs = ["high", "medium", "low"]
        return json.dumps({"proposals": {
            # Like the real model, copy the prompt's example value when it is shown.
            "revenue_growth_high": {"value": 0.28 if '"value": 0.28' in prompt else 0.02 + (h % 10) / 100,
                                    "confidence": confs[h % 3],
                                    "reasoning": "test"},
            "operating_margin_terminal": {"value": 0.10 + (h % 7) / 100,
                                          "confidence": confs[(h // 3) % 3], "reasoning": "test"},
            "made_up_key": {"value": 9, "confidence": "high"},
        }})
    return generate
