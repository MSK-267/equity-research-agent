from tools.sec_edgar import extract_mdna

BODY = "Revenue grew because demand for our products increased. " * 30

# Patterns seen in real 10-Ks (Apple, Microsoft, Coca-Cola FY2021-2022).
FILING = "\n".join([
    "Table of Contents",
    "Item 7.", "Management’s Discussion and Analysis of Financial Condition and Results of Operations", "20",
    "Item 7A.", "Quantitative and Qualitative Disclosures About Market Risk", "26",
    "Item 8.", "Financial Statements and Supplementary Data", "27",
    "PART I", "Item 1. Business",
    "Forward-looking statements are discussed in “Management’s Discussion and Analysis” "
    "(Part II, Item 7 of this Form 10-K) and market risk in Part II, Item 7A of this Form 10-K. "
    + "Risk factor boilerplate. " * 60,
    "see “Item 7. Management’s Discussion and Analysis of Financial Condition” of this report.",
    "More Part I text. " * 60,
    "PART II", "Item 7",                                   # running page header
    "ITEM 7. MANAGEMENT’S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF OPERATIONS",
    "OVERVIEW " + BODY[:600],
    "Refer to the Notes to Financial Statements (Part II, Item 8 of this Form 10-K) for details.",
    "39", "PART II", "Item 7",                             # running page header mid-section
    "OUTLOOK " + BODY,
    "PART II", "Item 7A",
    "ITEM 7A. QUANTITATIVE AND QUALITATIVE DISCLOSURES ABOUT MARKET RISK",
    "Market risk text.",
    "ITEM 8. FINANCIAL STATEMENTS AND SUPPLEMENTARY DATA",
])


def test_extract_mdna_finds_real_section_not_cross_references():
    md = extract_mdna(FILING)
    assert md.startswith("ITEM 7. MANAGEMENT")
    assert "OVERVIEW" in md and "OUTLOOK" in md          # not cut at the "Item 8 of this Form" reference
    assert "Risk factor boilerplate" not in md
    assert "QUANTITATIVE AND QUALITATIVE" not in md       # stops at the real Item 7A heading


def test_extract_mdna_respects_max_chars_and_missing_section():
    assert len(extract_mdna(FILING, max_chars=300)) == 300
    assert extract_mdna("Item 1. Business\n" + BODY) is None
    # MD&A incorporated by reference to an exhibit: heading exists but no content.
    assert extract_mdna("Item 7. Management's Discussion and Analysis\nSee Exhibit 13.\nItem 8. Financial Statements\n") is None
