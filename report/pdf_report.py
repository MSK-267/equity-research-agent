"""Generate a polished PDF equity research report.

Uses ReportLab Platypus - pure Python, no Rust/Cargo/system deps.
Works on Render free tier. Add 'reportlab' to requirements.txt.
"""

import io
import logging
from datetime import date

logger = logging.getLogger(__name__)


def _fmt(v, decimals=2, prefix="$"):
    if v is None:
        return "N/A"
    try:
        v = float(v)
        if abs(v) >= 1e9:
            return f"{prefix}{v/1e9:,.1f}B"
        if abs(v) >= 1e6:
            return f"{prefix}{v/1e6:,.1f}M"
        return f"{prefix}{v:,.{decimals}f}"
    except (TypeError, ValueError):
        return str(v)


def _pct(v):
    if v is None:
        return "N/A"
    try:
        return f"{float(v):.1%}"
    except (TypeError, ValueError):
        return "N/A"


def generate_pdf_report(data: dict) -> bytes:
    """Generate a polished PDF report. Returns PDF bytes or b'' on failure."""
    try:
        from reportlab.platypus import SimpleDocTemplate
    except ImportError:
        logger.error("[pdf] reportlab not installed - add 'reportlab' to requirements.txt")
        return b""

    try:
        buf = io.BytesIO()
        _build_pdf(data, buf)
        pdf_bytes = buf.getvalue()
        logger.info(f"[pdf] Generated PDF ({len(pdf_bytes):,} bytes)")
        return pdf_bytes
    except Exception as e:
        import traceback
        logger.error(f"[pdf] Generation failed: {e}\n{traceback.format_exc()}")
        return b""


# ── Colour palette ───────────────────────────────────────────────────────────

def _colors():
    from reportlab.lib import colors
    return {
        "navy":  colors.HexColor("#0f172a"),
        "dark":  colors.HexColor("#1e293b"),
        "slate": colors.HexColor("#334155"),
        "mid":   colors.HexColor("#64748b"),
        "light": colors.HexColor("#94a3b8"),
        "ice":   colors.HexColor("#e2e8f0"),
        "teal":  colors.HexColor("#0d9488"),
        "amber": colors.HexColor("#f59e0b"),
        "green": colors.HexColor("#22c55e"),
        "red":   colors.HexColor("#ef4444"),
        "white": colors.white,
        "f8":    colors.HexColor("#f8fafc"),
        "fff7":  colors.HexColor("#fff7ed"),
    }


def _styles():
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_CENTER
    C = _colors()
    return {
        "title":   ParagraphStyle("title",   fontName="Helvetica-Bold", fontSize=22, textColor=C["white"],  spaceAfter=4),
        "sub":     ParagraphStyle("sub",     fontName="Helvetica",      fontSize=12, textColor=C["light"],  spaceAfter=14),
        "h2":      ParagraphStyle("h2",      fontName="Helvetica-Bold", fontSize=13, textColor=C["navy"],   spaceBefore=16, spaceAfter=6),
        "h3":      ParagraphStyle("h3",      fontName="Helvetica-Bold", fontSize=10, textColor=C["slate"],  spaceBefore=10, spaceAfter=4),
        "body":    ParagraphStyle("body",    fontName="Helvetica",      fontSize=9,  textColor=C["dark"],   spaceAfter=5,   leading=14),
        "small":   ParagraphStyle("small",   fontName="Helvetica",      fontSize=8,  textColor=C["mid"],    spaceAfter=4),
        "mono":    ParagraphStyle("mono",    fontName="Courier",        fontSize=8,  textColor=C["dark"]),
        "kpi_lbl": ParagraphStyle("kpi_lbl", fontName="Helvetica",      fontSize=7.5,textColor=C["light"],  alignment=TA_CENTER),
        "kpi_val": ParagraphStyle("kpi_val", fontName="Helvetica-Bold", fontSize=15, alignment=TA_CENTER,   spaceBefore=2),
        "akey":    ParagraphStyle("akey",    fontName="Helvetica",      fontSize=7.5,textColor=C["mid"],    spaceAfter=1),
        "aval":    ParagraphStyle("aval",    fontName="Helvetica-Bold", fontSize=11, textColor=C["teal"]),
        "gap":     ParagraphStyle("gap",     fontName="Helvetica",      fontSize=9,  textColor=C["amber"], leading=14),
        "footer":  ParagraphStyle("footer",  fontName="Helvetica",      fontSize=7.5,textColor=C["light"],  alignment=TA_CENTER),
    }


def _tbl_style_fn(header_bg=None):
    from reportlab.platypus import TableStyle
    from reportlab.lib import colors
    C = _colors()
    bg = header_bg or C["navy"]
    return TableStyle([
        ("BACKGROUND",     (0, 0), (-1, 0),  bg),
        ("TEXTCOLOR",      (0, 0), (-1, 0),  C["white"]),
        ("FONTNAME",       (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",       (0, 0), (-1, 0),  8),
        ("FONTNAME",       (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",       (0, 1), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [C["white"], C["f8"]]),
        ("GRID",           (0, 0), (-1, -1), 0.5, C["ice"]),
        ("TOPPADDING",     (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",  (0, 0), (-1, -1), 5),
        ("LEFTPADDING",    (0, 0), (-1, -1), 8),
        ("RIGHTPADDING",   (0, 0), (-1, -1), 8),
        ("VALIGN",         (0, 0), (-1, -1), "MIDDLE"),
    ])


# ── Section builders ─────────────────────────────────────────────────────────

def _cover(info, dcf, today):
    from reportlab.platypus import Table, TableStyle, Paragraph, Spacer
    from reportlab.lib.units import mm
    C = _colors()
    S = _styles()

    name   = info.get("name", "Unknown")
    ticker = info.get("ticker", "")
    sector = info.get("sector", "Unknown")

    meta = Table(
        [["Current Price", "Market Cap",   "WACC",                "Terminal Growth",            "Date"],
         [_fmt(info.get("current_price")), _fmt(info.get("market_cap")),
          _pct(dcf.get("wacc")), _pct(dcf.get("terminal_growth")), today]],
        colWidths=[35*mm]*5,
    )
    meta.setStyle(TableStyle([
        ("FONTNAME",       (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",       (0, 0), (-1, 0),  7),
        ("TEXTCOLOR",      (0, 0), (-1, 0),  C["light"]),
        ("FONTNAME",       (0, 1), (-1, 1),  "Helvetica-Bold"),
        ("FONTSIZE",       (0, 1), (-1, 1),  9),
        ("TEXTCOLOR",      (0, 1), (-1, 1),  C["white"]),
        ("TOPPADDING",     (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING",  (0, 0), (-1, -1), 3),
        ("LINEABOVE",      (0, 0), (-1, 0),  0.5, C["slate"]),
    ]))

    cover = Table(
        [[Paragraph(name, S["title"])],
         [Paragraph(f"({ticker})  ·  {sector}", S["sub"])],
         [Spacer(1, 8)],
         [meta]],
        colWidths=[175*mm],
    )
    cover.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), C["navy"]),
        ("LEFTPADDING",   (0, 0), (-1, -1), 14),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 14),
        ("TOPPADDING",    (0, 0), (0, 0),   18),
        ("BOTTOMPADDING", (0,-1), (-1,-1),  18),
    ]))
    return cover


def _kpi_row(bear, base, bull, price):
    from reportlab.platypus import Table, TableStyle, Paragraph
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.lib.enums import TA_CENTER
    C = _colors()
    S = _styles()

    def kpi(lbl, val, col):
        style = ParagraphStyle("kv", fontName="Helvetica-Bold", fontSize=15,
                               textColor=col, alignment=TA_CENTER, spaceBefore=2)
        return [Paragraph(lbl, S["kpi_lbl"]), Paragraph(val, style)]

    cols = [kpi("Bear Case", _fmt(bear), C["red"]),
            kpi("Base Case", _fmt(base), C["navy"]),
            kpi("Bull Case", _fmt(bull), C["green"]),
            kpi("Market Price", _fmt(price), C["amber"])]

    tbl = Table(
        [[c[0] for c in cols], [c[1] for c in cols]],
        colWidths=[43*mm]*4,
    )
    tbl.setStyle(TableStyle([
        ("BOX",           (0, 0), (-1, -1), 0.5, C["ice"]),
        ("INNERGRID",     (0, 0), (-1, -1), 0.5, C["ice"]),
        ("BACKGROUND",    (0, 0), (-1, -1), C["f8"]),
        ("TOPPADDING",    (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    return tbl


def _assumptions_grid(assumptions, wacc, tg):
    from reportlab.platypus import Table, TableStyle, Paragraph
    from reportlab.lib.units import mm
    C = _colors()
    S = _styles()

    def cell(lbl, val):
        return Table([[Paragraph(lbl, S["akey"])], [Paragraph(val, S["aval"])]],
                     colWidths=[55*mm])

    cells = [
        cell("Revenue Growth (Y1)",       _pct(assumptions.get("revenue_growth_high"))),
        cell("Revenue Growth (Terminal)", _pct(assumptions.get("revenue_growth_terminal"))),
        cell("WACC",                      _pct(wacc)),
        cell("Gross Margin",              _pct(assumptions.get("gross_margin"))),
        cell("Operating Margin",          _pct(assumptions.get("operating_margin"))),
        cell("Net Margin",                _pct(assumptions.get("net_margin"))),
    ]

    rows = [cells[0:3], cells[3:6]]
    tbl = Table(rows, colWidths=[58*mm]*3)
    tbl.setStyle(TableStyle([
        ("BOX",           (0, 0), (-1, -1), 0.5, C["ice"]),
        ("INNERGRID",     (0, 0), (-1, -1), 0.5, C["ice"]),
        ("BACKGROUND",    (0, 0), (-1, -1), C["f8"]),
        ("TOPPADDING",    (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 8),
    ]))
    return tbl


def _proposals_tbl(proposals, applied=None):
    from reportlab.platypus import Table, Paragraph
    from reportlab.lib.units import mm
    C = _colors()
    S = _styles()
    if not proposals:
        return None

    rows = [["", "Assumption", "Value", "Confidence", "Reasoning"]]
    for key, p in proposals.items():
        if not isinstance(p, dict):
            continue
        conf = p.get("confidence", "low")
        val  = p.get("value")
        rsn  = (p.get("reasoning") or "")[:110]
        mark = "YES" if applied is not None and key in applied else "no"
        val_s = _pct(val) if val is not None else "-"
        rows.append([mark, key.replace("_", " "), val_s, conf, rsn])

    tbl = Table(rows, colWidths=[9*mm, 42*mm, 20*mm, 20*mm, 79*mm])
    st = _tbl_style_fn()
    st.add("TEXTCOLOR", (0, 1), (0, -1), C["teal"])
    tbl.setStyle(st)
    return tbl


def _comps_tbl(comps_df):
    from reportlab.platypus import Table, Paragraph
    from reportlab.lib.units import mm
    S = _styles()
    if comps_df is None or comps_df.empty:
        return None

    want = ["Ticker", "Name", "Market Cap ($B)", "P/E", "EV/EBITDA", "EV/Revenue", "Profit Margin"]
    cols = [c for c in want if c in comps_df.columns]
    if not cols:
        return None

    w = {"Ticker": 16*mm, "Name": 38*mm, "Market Cap ($B)": 24*mm,
         "P/E": 14*mm, "EV/EBITDA": 22*mm, "EV/Revenue": 22*mm, "Profit Margin": 22*mm}
    col_w = [w.get(c, 20*mm) for c in cols]

    rows = [cols]
    for _, row in comps_df.iterrows():
        r = []
        for c in cols:
            v = row.get(c)
            if v is None or (isinstance(v, float) and str(v) == "nan"):
                r.append("N/A")
            elif c in ("P/E", "EV/EBITDA", "EV/Revenue"):
                r.append(f"{v:.1f}x" if v else "N/A")
            elif c == "Profit Margin":
                r.append(_pct(v))
            else:
                r.append(str(v))
        rows.append(r)

    tbl = Table(rows, colWidths=col_w)
    tbl.setStyle(_tbl_style_fn())
    return tbl


def _md_to_paras(md, S):
    import re
    from reportlab.platypus import Spacer, Paragraph
    out = []
    for line in (md or "").split("\n"):
        line = line.strip()
        if not line:
            out.append(Spacer(1, 4))
            continue
        line = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', line)
        if line.startswith("# ") or line.startswith("## "):
            out.append(Paragraph(line.lstrip("# "), S["h2"]))
        elif line.startswith("### "):
            out.append(Paragraph(line[4:], S["h3"]))
        elif line.startswith(("- ", "* ")):
            out.append(Paragraph(f"• {line[2:]}", S["body"]))
        else:
            out.append(Paragraph(line, S["body"]))
    return out


# ── Main ─────────────────────────────────────────────────────────────────────

def _build_pdf(data: dict, buf):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        HRFlowable, PageBreak,
    )
    C = _colors()
    S = _styles()

    info           = dict(data.get("info", {}))
    info["ticker"] = data.get("ticker", "")
    dcf            = data.get("dcf", {})
    assumptions    = data.get("assumptions", {})
    comps_val      = data.get("comps_valuation", {})
    comps_df       = data.get("comps_table")
    analyst_trace  = data.get("analyst_trace", {})
    gap            = data.get("dcf_gap_analysis", "")
    report_md      = data.get("report", "")
    today          = date.today().strftime("%B %d, %Y")

    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=18*mm, rightMargin=18*mm,
        topMargin=14*mm, bottomMargin=14*mm,
        title=f"{info.get('name','Unknown')} Equity Research",
        author="Autonomous Equity Research Agent",
    )

    def hr():
        return HRFlowable(width="100%", thickness=2, color=C["teal"], spaceAfter=8)

    story = []

    # Cover
    story.append(_cover(info, dcf, today))
    story.append(Spacer(1, 14))

    # DCF Valuation
    story.append(Paragraph("DCF Valuation", S["h2"]))
    story.append(hr())
    story.append(_kpi_row(dcf.get("bear_price"), dcf.get("base_price"),
                          dcf.get("bull_price"), info.get("current_price")))

    mc = dcf.get("monte_carlo")
    if mc:
        prob = mc.get("prob_above_market")
        story.append(Spacer(1, 6))
        story.append(Paragraph(
            f"<b>Monte Carlo ({mc['n_sims']:,} draws):</b> median fair value {_fmt(mc['median'])}; "
            f"80% interval {_fmt(mc['p10'])} to {_fmt(mc['p90'])}"
            + (f"; probability above market price {prob:.0%}" if prob is not None else "") + ".",
            S["body"]))
        story.append(Paragraph(
            f"Revenue and net-margin paths resample the model's measured forecast errors from "
            f"{mc['calibration_cases']} past cases ({mc['calibration_companies']} companies); "
            f"WACC and terminal growth also vary.", S["small"]))

    if gap:
        story.append(Spacer(1, 8))
        gap_tbl = Table([[Paragraph(gap, S["gap"])]], colWidths=[175*mm])
        gap_tbl.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (-1,-1), C["fff7"]),
            ("LEFTPADDING",   (0,0), (-1,-1), 12),
            ("RIGHTPADDING",  (0,0), (-1,-1), 12),
            ("TOPPADDING",    (0,0), (-1,-1), 8),
            ("BOTTOMPADDING", (0,0), (-1,-1), 8),
            ("LINEBEFORE",    (0,0), (0,-1),  3, C["amber"]),
        ]))
        story.append(gap_tbl)

    # Assumptions
    story.append(Spacer(1, 4))
    story.append(Paragraph("Key Assumptions", S["h2"]))
    story.append(hr())
    story.append(_assumptions_grid(assumptions, dcf.get("wacc"), dcf.get("terminal_growth")))

    # Analyst Layer
    story.append(Spacer(1, 4))
    story.append(Paragraph("AI Analyst Layer", S["h2"]))
    story.append(hr())

    signals   = analyst_trace.get("forward_signals", {})
    proposals = analyst_trace.get("proposals", {})
    applied   = analyst_trace.get("applied_override_count", 0)
    tone      = signals.get("management_tone", "N/A")

    story.append(Paragraph(
        f"Management Tone: <b>{tone.title()}</b>    "
        f"Overrides Applied: <b>{applied}/5</b>    Source: 10-K MD&amp;A (Item 7)",
        S["body"]
    ))
    if signals.get("revenue_guidance") not in (None, "not discussed", "no explicit guidance"):
        story.append(Paragraph(f"<b>Revenue Guidance:</b> {signals['revenue_guidance']}", S["body"]))
    if isinstance(signals.get("key_risks"), list) and signals["key_risks"]:
        story.append(Paragraph(f"<b>Key Risks:</b> {' • '.join(signals['key_risks'][:3])}", S["body"]))

    from agent.assumption_analyst import applied_keys_from_trace
    pt = _proposals_tbl(proposals, applied_keys_from_trace(analyst_trace))
    if pt:
        story.append(Spacer(1, 6))
        story.append(pt)

    # Comps
    story.append(Spacer(1, 4))
    story.append(Paragraph("Comparable Company Analysis", S["h2"]))
    story.append(hr())
    ct = _comps_tbl(comps_df)
    story.append(ct if ct else Paragraph("Comparable company data unavailable.", S["small"]))

    implied = [(k, l) for k, l in [
        ("ev_ebitda_implied_price", "EV/EBITDA"),
        ("ev_revenue_implied_price", "EV/Revenue"),
        ("pe_implied_price", "P/E"),
    ] if comps_val.get(k) is not None]
    if implied:
        story.append(Spacer(1, 6))
        story.append(Paragraph("Implied Prices from Peer Multiples", S["h3"]))
        impl_tbl = Table(
            [["Method", "Implied Price"]] + [[l, _fmt(comps_val[k])] for k, l in implied],
            colWidths=[60*mm, 40*mm],
        )
        impl_tbl.setStyle(_tbl_style_fn())
        story.append(impl_tbl)

    # Narrative
    story.append(PageBreak())
    story.append(Paragraph("Research Report", S["h2"]))
    story.append(hr())
    story.extend(_md_to_paras(report_md, S))

    # Footer
    story.append(Spacer(1, 20))
    story.append(HRFlowable(width="100%", thickness=0.5, color=C["ice"]))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        f"Generated by Autonomous Equity Research Agent  ·  {today}  ·  "
        "For educational purposes only. Not financial advice.",
        S["footer"],
    ))

    doc.build(story)