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


def test_extract_mdna_handles_drop_cap_heading():
    # Tesla 2019: the "I" of "ITEM 7." is a separate element.
    text = "\n".join(["Item 7.", "Management's Discussion and Analysis", "38",
                      "I", "TEM 7.", "MANAGEMENT’S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION",
                      BODY, "ITEM 7A. QUANTITATIVE AND QUALITATIVE DISCLOSURES ABOUT MARKET RISK"])
    md = extract_mdna(text)
    assert md.startswith("ITEM 7.") and BODY[:50] in md


def test_extract_mdna_without_item_headings():
    # Honeywell / Intel: cross-reference index at the back, section titled only by name.
    text = "\n".join([
        "Table of Contents", "About the Company", "4",
        "Management’s Discussion and Analysis of Financial Condition and Results of Operations", "15",
        # Real tables of contents run 350-1,300 characters before any prose.
        *sum([[f"Review of Section {i}", str(16 + i)] for i in range(25)], []),
        "Risk Factors", "40",
        "PART I", "Business. " + "Business text. " * 40,
        "MANAGEMENT’S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF OPERATIONS",
        "(Dollars in millions)",
        "The following discussion should be read with the financial statements. " + BODY,
        "QUANTITATIVE AND QUALITATIVE DISCLOSURES ABOUT MARKET RISKS", "Market risk text.",
        "Form 10-K Cross-Reference Index",
        "Item 7", "Management’s Discussion and Analysis", "15-37",
        "Item 7A", "Quantitative and Qualitative Disclosures", "38",
    ])
    md = extract_mdna(text)
    assert md.startswith("MANAGEMENT’S DISCUSSION") and "(Dollars in millions)" in md
    assert "Business text" not in md and "Market risk text" not in md
