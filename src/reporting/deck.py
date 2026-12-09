"""
Period PowerPoint deck, one per period folder.

Storyline (same skeleton for every period type):
    1  Cover (colour by period type)
    2  Headline: KPI tiles, what the data says (auto), your takeaways (notes.md)
    3  Scorecard: country x network, vs same period last year
    4  Total: weekly net sentiment with normal range and flagged weeks
    5  Month by month (periods longer than one month)
    6  Watchlist: flagged weeks for the social media team
    7  Divider + one slide per country (networks side by side, notes.md)
    8  Same period across the years
    9  Appendix: interaction mix by content type, methodology
    10 Thank you / contact

All charts are native PowerPoint charts (editable, small embedded data).
Slides are drawn in code by src/reporting/theme.py (no template file), so the
look is neutral and defined in one place.
"""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from src.reporting.notes import COUNTRIES, COUNTRY_LABELS
from src.reporting import theme
from src.reporting.theme import COL, FONT, FONT_BOLD, GRANULARITY_ACCENT


# ---------------------------------------------------------------- style
# COL, fonts and slide builders live in theme.py
NETWORKS = ["instagram", "tiktok", "facebook"]
NETWORK_LABELS = {"ALL": "All networks", "instagram": "Instagram", "tiktok": "TikTok", "facebook": "Facebook"}
NETWORK_COLORS = {"instagram": COL["blue"], "tiktok": COL["pink"], "facebook": COL["teal"], "ALL": COL["purple"]}
COUNTRY_COLORS = {"ALL": COL["black"], "UK&IE": COL["blue"], "SPAIN": COL["pink"],
                  "ITALY": COL["teal"], "FRANCE": COL["purple"]}
CONTENT_COLORS = {"Comment": COL["blue"], "Reply": COL["lblue"], "Post": COL["teal"], "DM": COL["pink"]}
YEAR_COLORS = [COL["mauve"], COL["teal"], COL["lblue"], COL["purple"]]  # older -> newer; current = blue

PERIOD_NOUN = {"monthly": "months", "bimonthly": "bimonthly periods", "quarterly": "quarters",
               "tertial": "tertials", "halfyearly": "half-years", "yearly": "years"}
Z_BAND = 1.5  # overwritten from settings


def _rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


def _tint(hexc: str, t: float) -> str:
    a = np.array([int(hexc[i:i + 2], 16) for i in (0, 2, 4)])
    m = (255 + (a - 255) * t).astype(int)
    return "".join(f"{v:02X}" for v in m)


# ---------------------------------------------------------------- formatting
def _pct(v) -> str:
    return "n/a" if v is None or pd.isna(v) else f"{v:.0%}"


def _pp(v) -> str:
    if v is None or pd.isna(v):
        return "n/a"
    arrow = "▲" if v > 0.05 else "▼" if v < -0.05 else "="
    return f"{arrow} {v:+.1f} pp"


def _pp_short(v) -> str:
    return "" if v is None or pd.isna(v) else f"{v:+.1f} pp"


def _cmp(r, labels):
    """(value, label) of the main comparison: last year if available, else previous period."""
    if r is None:
        return None, None
    ly = r["net_sentiment_vs_ly_pp"]
    if not pd.isna(ly):
        return ly, labels["ly"]
    pv = r["net_sentiment_vs_prev_pp"]
    if not pd.isna(pv):
        return pv, labels["prev"]
    return None, None


def _rel(v) -> str:
    return "n/a" if v is None or pd.isna(v) else f"{v:+.0%}"


def _delta_color(v) -> str:
    if v is None or pd.isna(v) or abs(v) < 0.05:
        return COL["text2"]
    return COL["green"] if v > 0 else COL["red"]


def _level_color(pctile, n_hist) -> str:
    """Big number colour: top 25% of the cut's own history green, bottom 25% red."""
    if pctile is None or pd.isna(pctile) or n_hist is None or n_hist < 4:
        return COL["black"]
    if pctile >= 0.75:
        return COL["green"]
    if pctile <= 0.25:
        return COL["red"]
    return COL["black"]


def _cname(c: str) -> str:
    return COUNTRY_LABELS.get(c, str(c).title())


# ---------------------------------------------------------------- shapes
def _text(slide, runs, x, y, w, h, size=10, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
          line_spacing=None):
    """runs: str, or list of paragraphs; each paragraph a list of (text, dict(style))."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.03)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    if isinstance(runs, str):
        runs = [[(line, {})] for line in runs.split("\n")]
    for i, para in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if line_spacing:
            p.space_after = Pt(line_spacing)
        for txt, st in para:
            r = p.add_run()
            r.text = txt
            r.font.size = Pt(st.get("size", size))
            r.font.bold = st.get("bold", False)
            r.font.name = st.get("font", FONT_BOLD if st.get("bold") else FONT)
            r.font.color.rgb = _rgb(st.get("color", COL["black"]))
    return tb


def _rect(slide, x, y, w, h, fill, alpha=None, line=None, shape=MSO_SHAPE.RECTANGLE):
    r = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    r.fill.solid()
    r.fill.fore_color.rgb = _rgb(fill)
    if alpha is not None:
        clr = r.fill._xPr.find(qn("a:solidFill"))[0]
        a = etree.SubElement(clr, qn("a:alpha"))
        a.set("val", str(int(alpha * 100000)))
    if line:
        r.line.color.rgb = _rgb(line)
        r.line.width = Pt(0.75)
    else:
        r.line.fill.background()
    r.shadow.inherit = False
    if r.has_text_frame:
        r.text_frame.text = ""
    return r


# ---------------------------------------------------------------- chart helpers
def _manual_plot(chart, x, y, w, h):
    pa = chart._chartSpace.chart.plotArea
    lay = pa.find(qn("c:layout"))
    if lay is None:
        lay = etree.Element(qn("c:layout"))
        pa.insert(0, lay)
    for ch in list(lay):
        lay.remove(ch)
    ml = etree.SubElement(lay, qn("c:manualLayout"))
    for tag, val in (("layoutTarget", "inner"), ("xMode", "edge"), ("yMode", "edge"),
                     ("x", x), ("y", y), ("w", w), ("h", h)):
        etree.SubElement(ml, qn("c:" + tag)).set("val", str(val))


def _tick_skip(chart, n_cats, max_labels=14):
    skip = max(1, math.ceil(n_cats / max_labels))
    if skip == 1:
        return
    cat_ax = chart._chartSpace.chart.plotArea.find(qn("c:catAx"))
    if cat_ax is None:
        return
    anchor = cat_ax.find(qn("c:noMultiLvlLbl"))
    for tag in ("tickLblSkip", "tickMarkSkip"):
        el = etree.Element(qn("c:" + tag))
        el.set("val", str(skip))
        if anchor is not None:
            anchor.addprevious(el)
        else:
            cat_ax.append(el)


def _style_axes(chart, pct=True, vmin=None, vmax=None, font=7):
    va, ca = chart.value_axis, chart.category_axis
    for ax in (va, ca):
        ax.tick_labels.font.size = Pt(font)
        ax.tick_labels.font.name = FONT
        ax.tick_labels.font.color.rgb = _rgb(COL["text2"])
        ax.format.line.color.rgb = _rgb(COL["axis"])
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = _rgb(COL["grid"])
    va.format.line.fill.background()
    va.tick_labels.number_format = "0%" if pct else "#,##0"
    va.tick_labels.number_format_is_linked = False
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax


def _legend(chart, size=7, hide_idx=()):
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.TOP
    chart.legend.include_in_layout = False
    chart.legend.font.size = Pt(size)
    chart.legend.font.name = FONT
    leg = chart.legend._element
    for i in hide_idx:
        le = etree.Element(qn("c:legendEntry"))
        etree.SubElement(le, qn("c:idx")).set("val", str(i))
        etree.SubElement(le, qn("c:delete")).set("val", "1")
        leg.insert(1, le)


def _clean(vals):
    return [None if v is None or pd.isna(v) else float(v) for v in vals]


# ---------------------------------------------------------------- deck
class _Deck:
    def __init__(self, period, settings):
        self.prs = theme.new_presentation()
        self.accent = GRANULARITY_ACCENT.get(period["granularity"], "blue")
        self.source = ""

    def content(self, title):
        return theme.content_slide(self.prs, title, self.source)

    def divider(self, title):
        return theme.divider_slide(self.prs, title, self.accent)


def _row(df, dim, country="ALL", network="ALL"):
    r = df[(df["dimension"] == dim) & (df["country"] == country) & (df["network"] == network)]
    return r.iloc[0] if len(r) else None


def _cut(P, country, network):
    if country == "ALL" and network == "ALL":
        return _row(P, "global")
    if country == "ALL":
        return _row(P, "network", network=network)
    if network == "ALL":
        return _row(P, "country", country=country)
    return _row(P, "country_network", country, network)


def _weekly_cut(weekly, country, network):
    if country == "ALL" and network == "ALL":
        d = "global"
    elif network == "ALL":
        d = "country"
    elif country == "ALL":
        d = "network"
    else:
        d = "country_network"
    return weekly[(weekly["dimension"] == d) & (weekly["country"] == country)
                  & (weekly["network"] == network)]


# ---------------------------------------------------------------- slides
def _cover(deck, period, settings):
    markets = settings.get("market_labels") or ", ".join(COUNTRY_LABELS[c] for c in COUNTRIES)
    theme.cover_slide(
        deck.prs,
        "Social Sentiment Report",
        f"{period['period_label']}  ·  {markets}  ·  Instagram, TikTok, Facebook",
        date.today().strftime("%d/%m/%Y"),
        deck.accent,
    )


def _facts(P, W_flags, period, labels):
    g = _cut(P, "ALL", "ALL")
    facts = []
    same = labels["prev"] == labels["ly"]
    vs = f"{_rel(g['volume_vs_prev_pct'])} vs {labels['prev']}"
    if not same:
        vs += f", {_rel(g['volume_vs_ly_pct'])} vs {labels['ly']}"
    facts.append(("neutral", f"{int(g['volume']):,} interactions", vs))
    rank = ""
    if not pd.isna(g["net_sentiment_rank"]):
        rank = (f"; {int(g['net_sentiment_rank'])} of {int(g['periods_in_history'])} "
                f"{PERIOD_NOUN[period['granularity']]} since {labels['first']}")
    v, lab = _cmp(g, labels)
    facts.append(("neutral" if lab is None else "pos" if v > 0 else "neg",
                  f"Net sentiment {_pct(g['net_sentiment'])}",
                  (f"{_pp(v)} vs {lab}" if lab else "first period in the data") + rank))
    col = "net_sentiment_vs_ly_pp" if lab == labels["ly"] else "net_sentiment_vs_prev_pp"
    ctry = P[P["dimension"] == "country"].dropna(subset=["net_sentiment"])
    if len(ctry):
        best, worst = ctry.loc[ctry["net_sentiment"].idxmax()], ctry.loc[ctry["net_sentiment"].idxmin()]
        facts.append(("neutral", f"{_cname(best['country'])} strongest ({_pct(best['net_sentiment'])})",
                      f"{_cname(worst['country'])} weakest ({_pct(worst['net_sentiment'])})"))
        mv = ctry.dropna(subset=[col])
        if lab and len(mv):
            m = mv.loc[mv[col].abs().idxmax()]
            facts.append(("pos" if m[col] > 0 else "neg",
                          f"{_cname(m['country'])} {_pp(m[col])}",
                          f"largest country change vs {lab}"))
    cn = P[(P["dimension"] == "country_network") & (~P["low_volume"].astype(bool))]
    cn = cn.dropna(subset=[col])
    if lab and len(cn):
        m = cn.loc[cn[col].abs().idxmax()]
        facts.append(("pos" if m[col] > 0 else "neg",
                      f"{_cname(m['country'])} {NETWORK_LABELS[m['network']]} {_pp(m[col])}",
                      f"largest network change with enough volume (n = {int(m['volume']):,})"))
    f = W_flags[W_flags["level"] != "Country x Network"]
    n_all = len(W_flags)
    if n_all == 0:
        facts.append(("neutral", "No unusual weeks", "no week outside its normal range"))
    else:
        neg = int((W_flags["flag_sentiment"] == "negative").sum())
        detail = f"{neg} negative, {n_all - neg} positive"
        if len(f):
            t = f.loc[f["ns_z"].abs().idxmax()]
            where = "Total" if t["level"] == "Total" else _cname(t["country"])
            detail += (f"; strongest: {t['week_label'][-3:]} {where} "
                       f"({_pct(t['net_sentiment'])} vs normal {_pct(t['ns_baseline'])})")
        facts.append(("neg" if neg else "pos", f"{n_all} flagged weeks", detail))
    return facts


def _headline(deck, period, P, W_flags, notes, labels):
    g = _cut(P, "ALL", "ALL")
    v, lab = _cmp(g, labels)
    title = f"{period['period_label']}: net sentiment {_pct(g['net_sentiment'])}"
    if lab:
        title += f", {_pp_short(v)} vs {lab}"
    s = deck.content(title)
    tiles = [
        ("Interactions", f"{int(g['volume']):,}", COL["black"],
         [(f"{_rel(g['volume_vs_prev_pct'])} vs {labels['prev']}", COL["text2"])]
         + ([] if labels["prev"] == labels["ly"] else
            [(f"{_rel(g['volume_vs_ly_pct'])} vs {labels['ly']}", COL["text2"])])),
        ("Net sentiment", _pct(g["net_sentiment"]),
         _level_color(g["net_sentiment_pctile"], g["periods_in_history"]),
         [(f"{_pp(g['net_sentiment_vs_prev_pp'])} vs {labels['prev']}", _delta_color(g["net_sentiment_vs_prev_pp"]))]
         + ([] if labels["prev"] == labels["ly"] else
            [(f"{_pp(g['net_sentiment_vs_ly_pp'])} vs {labels['ly']}", _delta_color(g["net_sentiment_vs_ly_pp"]))])),
        ("Positive / negative", f"{_pct(g['positive_ratio'])} / {_pct(g['negative_ratio'])}", COL["black"],
         [(f"neutral {_pct(g['neutral_ratio'])}", COL["text2"])]),
        ("History rank", "n/a" if pd.isna(g["net_sentiment_rank"]) else
         f"{int(g['net_sentiment_rank'])} of {int(g['periods_in_history'])}", COL["black"],
         [(f"{PERIOD_NOUN[period['granularity']]} since {labels['first']}", COL["text2"]),
          ("1 = best net sentiment", COL["text2"])]),
    ]
    tw, x0 = 2.17, 0.48
    for i, (lab, big, bigc, subs) in enumerate(tiles):
        x = x0 + i * (tw + 0.12)
        _rect(s, x, 1.18, tw, 1.12, COL["tile"])
        _text(s, lab, x + 0.1, 1.24, tw - 0.2, 0.22, 8.5, )
        _text(s, [[(big, {"size": 22, "bold": True, "color": bigc})]], x + 0.1, 1.44, tw - 0.2, 0.45)
        _text(s, [[(t, {"size": 7.5, "color": c})] for t, c in subs], x + 0.1, 1.9, tw - 0.2, 0.38)

    # left: what the data says
    _text(s, [[("What the data says", {"size": 11, "bold": True})]], 0.48, 2.48, 4.4, 0.28)
    y = 2.78
    for tone, lead, detail in _facts(P, W_flags, period, labels)[:6]:
        dot = {"pos": COL["green"], "neg": COL["red"]}.get(tone, COL["lblue"])
        _rect(s, 0.5, y + 0.07, 0.09, 0.09, dot, shape=MSO_SHAPE.OVAL)
        _text(s, [[(lead, {"size": 9, "bold": True})],
                  [(detail, {"size": 7.5, "color": COL["text2"]})]],
              0.65, y, 4.3, 0.38)
        y += 0.4
    # right: takeaways
    _rect(s, 5.25, 2.48, 4.27, 2.72, COL["tile"])
    _text(s, [[("Takeaways", {"size": 11, "bold": True})]], 5.37, 2.55, 4.0, 0.28)
    tk = notes.get("takeaways", [])
    if tk:
        _text(s, [[("•  " + t, {"size": 9})] for t in tk[:6]], 5.37, 2.88, 4.05, 2.25, line_spacing=4)
    else:
        _text(s, [[("Add your takeaways under '## Takeaways' in this period's notes.md; "
                    "they appear here on the next reporting run.", {"size": 8.5, "color": COL["text2"]})]],
              5.37, 2.88, 4.05, 0.8)


def _scorecard(deck, period, P, labels):
    g = _cut(P, "ALL", "ALL")
    use_ly = g is not None and not pd.isna(g["net_sentiment_vs_ly_pp"])
    col = "net_sentiment_vs_ly_pp" if use_ly else "net_sentiment_vs_prev_pp"
    short = "LY" if use_ly else "prev."
    s = deck.content(f"Scorecard vs {labels['ly'] if use_ly else labels['prev']}: country × network")
    rows = ["ALL"] + COUNTRIES
    cols = ["ALL"] + NETWORKS
    x, y, w, h = 0.48, 1.15, 9.05, 3.75
    tbl = s.shapes.add_table(len(rows) + 1, len(cols) + 1, Inches(x), Inches(y), Inches(w), Inches(h)).table
    tbl.first_row = False
    tbl.horz_banding = False
    tbl.columns[0].width = Inches(1.3)
    for j in range(1, len(cols) + 1):
        tbl.columns[j].width = Inches((w - 1.3) / len(cols))
    tbl.rows[0].height = Inches(0.35)
    for i in range(1, len(rows) + 1):
        tbl.rows[i].height = Inches((h - 0.35) / len(rows))

    def put(cell, paras, fill, align=PP_ALIGN.CENTER):
        cell.fill.solid()
        cell.fill.fore_color.rgb = _rgb(fill)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_top = cell.margin_bottom = Inches(0.02)
        tf = cell.text_frame
        tf.clear()
        for k, para in enumerate(paras):
            p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            p.alignment = align
            for txt, st in para:
                r = p.add_run()
                r.text = txt
                r.font.size = Pt(st.get("size", 9))
                r.font.bold = st.get("bold", False)
                r.font.name = FONT_BOLD if st.get("bold") else FONT
                r.font.color.rgb = _rgb(st.get("color", COL["black"]))

    put(tbl.cell(0, 0), [[("", {})]], COL["white"])
    for j, n in enumerate(cols, 1):
        put(tbl.cell(0, j), [[(NETWORK_LABELS[n], {"size": 10, "bold": True})]],
            _tint(NETWORK_COLORS[n], 0.55))
    for i, c in enumerate(rows, 1):
        put(tbl.cell(i, 0), [[(_cname(c), {"size": 10, "bold": True})]], COL["white"], PP_ALIGN.LEFT)
        for j, n in enumerate(cols, 1):
            r = _cut(P, c, n)
            fill = _tint(NETWORK_COLORS[n], 0.18)
            if r is None or pd.isna(r["net_sentiment"]):
                put(tbl.cell(i, j), [[("no data", {"size": 8, "color": COL["text2"]})]], fill)
                continue
            d = r[col]
            low = bool(r["low_volume"])
            put(tbl.cell(i, j), [
                [(_pct(r["net_sentiment"]), {"size": 17, "bold": True,
                                             "color": _level_color(r["net_sentiment_pctile"], r["periods_in_history"])})],
                [(_pp(d) + f" vs {short}", {"size": 8, "color": _delta_color(d)})],
                [(f"n = {int(r['volume']):,}", {"size": 7, "color": COL["text2"]}),
                 ("  ·  low volume" if low else "", {"size": 7, "color": COL["orange"]})],
            ], fill)
    _text(s, [[("Big number = net sentiment (positive − negative share); ", {"size": 7, "color": COL["text2"]}),
               ("green", {"size": 7, "color": COL["green"], "bold": True}),
               (" / ", {"size": 7, "color": COL["text2"]}),
               ("red", {"size": 7, "color": COL["red"], "bold": True}),
               (" = top / bottom 25% of that cut's own history. Arrow = change vs "
                + ("same period last year. " if use_ly else "previous period (no data a year earlier). "),
                {"size": 7, "color": COL["text2"]}),
               ("Low volume", {"size": 7, "color": COL["orange"], "bold": True}),
               (" = below 50 interactions per week.", {"size": 7, "color": COL["text2"]})]],
          0.48, 4.95, 9.05, 0.3)


def _trend_chart(slide, sub, period_col, pid, x, y, w, h, color, n_before, title=None,
                 legend=False, vol=True, z=None):
    z = Z_BAND if z is None else z
    sub = sub.sort_values("week_start")
    sub = sub.assign(**{period_col: sub[period_col].astype(str)})
    pid = str(pid)
    in_p = sub[sub[period_col] == pid]
    if in_p.empty:
        _text(slide, "no data", x, y + h / 2, w, 0.3, 8, align=PP_ALIGN.CENTER)
        return
    first, last = in_p["week_start"].min(), in_p["week_start"].max()
    sub = sub[(sub["week_start"] <= last) & (sub["week_start"] >= first - pd.Timedelta(weeks=n_before))]
    # fill missing weeks so the x axis is continuous
    idx = pd.date_range(sub["week_start"].min(), last, freq="7D")
    sub = sub.set_index("week_start").reindex(idx)
    sub.index.name = "week_start"
    sub = sub.reset_index()
    iso = sub["week_start"].dt.isocalendar()
    cats = [f"W{int(wk):02d}" for wk in iso.week]
    hi = (sub["ns_baseline"] + z * sub["ns_baseline_std"]).clip(upper=1)
    lo = (sub["ns_baseline"] - z * sub["ns_baseline_std"]).clip(lower=-1)
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("Net sentiment", _clean(sub["net_sentiment"]))
    cd.add_series("Normal range", _clean(hi))
    cd.add_series("_lo", _clean(lo))
    flag = sub["flag_sentiment"].fillna("")
    cd.add_series("Negative week", [float(v) if f == "negative" else None for v, f in zip(sub["net_sentiment"], flag)])
    cd.add_series("Positive week", [float(v) if f == "positive" else None for v, f in zip(sub["net_sentiment"], flag)])
    vh = h * (0.68 if vol else 1.0)
    ch = slide.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(vh), cd).chart
    ch.has_title = False
    if legend:
        _legend(ch, 7, hide_idx=(2,))
    else:
        ch.has_legend = False
    for i, ser in enumerate(ch.plots[0].series):
        ser.smooth = False
        if i == 0:
            ser.format.line.color.rgb = _rgb(color)
            ser.format.line.width = Pt(2)
            ser.marker.style = XL_MARKER_STYLE.CIRCLE
            ser.marker.size = 4
            ser.marker.format.fill.solid()
            ser.marker.format.fill.fore_color.rgb = _rgb(color)
            ser.marker.format.line.color.rgb = _rgb(color)
        elif i in (1, 2):
            ser.format.line.color.rgb = _rgb("BFBFBF")
            ser.format.line.width = Pt(0.75)
            ser.format.line.dash_style = 4
            ser.marker.style = XL_MARKER_STYLE.NONE
        else:
            c = COL["red"] if i == 3 else COL["green"]
            ser.format.line.fill.background()
            ser.marker.style = XL_MARKER_STYLE.CIRCLE
            ser.marker.size = 9
            ser.marker.format.fill.solid()
            ser.marker.format.fill.fore_color.rgb = _rgb(c)
            ser.marker.format.line.color.rgb = _rgb(COL["white"])
    vals = pd.concat([sub["net_sentiment"], hi, lo]).dropna()
    vmin = max(-1.0, math.floor(vals.min() * 10) / 10) if len(vals) else 0
    vmax = min(1.0, math.ceil(vals.max() * 10) / 10) if len(vals) else 1
    if vmax - vmin < 0.2:
        vmax = min(1.0, vmin + 0.2)
    _style_axes(ch, True, vmin, vmax)
    ch.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    _tick_skip(ch, len(cats))
    px, pw = 0.1, 0.87
    top = 0.14 if legend else 0.05
    ph = 0.76 if legend else 0.83
    _manual_plot(ch, px, top, pw, ph)
    inper = list(sub[period_col] == pid)
    if any(inper):
        i0 = inper.index(True)
        i1 = len(inper) - 1 - inper[::-1].index(True)
        step = pw * w / len(cats)
        _rect(slide, x + px * w + i0 * step, y + top * vh, (i1 - i0 + 1) * step, ph * vh,
              COL["lblue"], alpha=0.22)
    if title:
        _text(slide, [[(title, {"size": 9, "bold": True})]], x, y - 0.24, w, 0.24)
    if vol:
        cd2 = CategoryChartData()
        cd2.categories = cats
        cd2.add_series("Interactions", [0.0 if pd.isna(v) else float(v) for v in sub["volume"]])
        c2 = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y + vh),
                                    Inches(w), Inches(h - vh), cd2).chart
        c2.has_title = False
        c2.has_legend = False
        ser = c2.plots[0].series[0]
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = _rgb(COL["lblue"])
        c2.plots[0].gap_width = 50
        for k, lv in enumerate(sub["low_volume"].eq(True)):
            if lv:
                pt = ser.points[k]
                pt.format.fill.solid()
                pt.format.fill.fore_color.rgb = _rgb(COL["orange"])
        _style_axes(c2, False, 0, None, font=6)
        c2.value_axis.has_major_gridlines = False
        c2.category_axis.visible = False
        _manual_plot(c2, px, 0.05, pw, 0.85)


def _context_weeks(granularity):
    return {"monthly": 12, "yearly": 0}.get(granularity, 8)


def _total_trend(deck, period, weekly, W_flags, notes):
    gran, pid = period["granularity"], period["period_id"]
    col = f"period_{gran}"
    s = deck.content(f"Total: weekly net sentiment ({period['period_label']} shaded)")
    _trend_chart(s, _weekly_cut(weekly, "ALL", "ALL"), col, pid, 0.48, 1.2, 6.3, 3.75,
                 COL["purple"], _context_weeks(gran), legend=True)
    x = 7.0
    _text(s, [[("How to read", {"size": 10, "bold": True})]], x, 1.2, 2.5, 0.25)
    _text(s, [[("Line: weekly net sentiment", {"size": 7.5, "color": COL["text2"]})],
              [("Dashed: normal range (previous 26 weeks ± 1.5 sd)", {"size": 7.5, "color": COL["text2"]})],
              [("●", {"size": 7.5, "color": COL["red"]}), (" / ", {"size": 7.5, "color": COL["text2"]}),
               ("●", {"size": 7.5, "color": COL["green"]}),
               ("  week below / above its normal range", {"size": 7.5, "color": COL["text2"]})],
              [("Bars: interactions (", {"size": 7.5, "color": COL["text2"]}),
               ("orange", {"size": 7.5, "color": COL["orange"], "bold": True}),
               (" = low volume)", {"size": 7.5, "color": COL["text2"]})]],
          x, 1.45, 2.55, 1.0)
    notes_all = notes.get("ALL", [])
    if notes_all:
        _text(s, [[("Notes", {"size": 10, "bold": True})]], x, 2.55, 2.5, 0.25)
        _text(s, [[("•  " + t, {"size": 8})] for t in notes_all[:6]], x, 2.8, 2.55, 2.1, line_spacing=3)
    else:
        f = W_flags[W_flags["level"] == "Country"]
        f = f.assign(_a=f["ns_z"].abs()).sort_values("_a", ascending=False).head(9).sort_values("week_start")
        _text(s, [[("Country flags", {"size": 10, "bold": True})]], x, 2.55, 2.55, 0.25)
        lines = [[(f"{r.week_label[-3:]}  {_cname(r.country)}  ", {"size": 8, "bold": True}),
                  (f"{_pct(r.net_sentiment)} vs {_pct(r.ns_baseline)}",
                   {"size": 8, "color": COL["red"] if r.flag_sentiment == "negative" else COL["green"]})]
                 for r in f.head(9).itertuples()] or [[("none in this period", {"size": 8, "color": COL["text2"]})]]
        _text(s, lines, x, 2.82, 2.55, 2.1)


def _month_by_month(deck, period, K):
    months = K[(K["granularity"] == "monthly") & (K["start"] >= period["start"]) & (K["end"] <= period["end"])]
    ids = sorted(months["period_id"].unique())
    if len(ids) < 2:
        return
    s = deck.content(f"Month by month: net sentiment in {period['period_label']}")
    labels = {pid: months[months["period_id"] == pid]["period_label"].iloc[0] for pid in ids}
    series = ["ALL"] + COUNTRIES

    def val(pid, c):
        m = months[months["period_id"] == pid]
        r = _row(m, "global") if c == "ALL" else _row(m, "country", c)
        return None if r is None else r["net_sentiment"]

    cd = CategoryChartData()
    if len(ids) <= 4:
        cd.categories = [_cname(c) for c in series]
        for pid in ids:
            cd.add_series(labels[pid], _clean([val(pid, c) for c in series]))
        ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.48), Inches(1.15),
                                Inches(9.05), Inches(3.8), cd).chart
        shades = [COL["lblue"], COL["blue"], COL["teal"], COL["purple"]]
        for ser, c in zip(ch.plots[0].series, shades):
            ser.format.fill.solid()
            ser.format.fill.fore_color.rgb = _rgb(c)
        pl = ch.plots[0]
        pl.gap_width = 70
        pl.has_data_labels = True
        pl.data_labels.number_format = "0%"
        pl.data_labels.number_format_is_linked = False
        pl.data_labels.font.size = Pt(7)
    else:
        cd.categories = [labels[p].split(" ")[0] for p in ids]
        for c in series:
            cd.add_series(_cname(c), _clean([val(p, c) for p in ids]))
        ch = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.48), Inches(1.15),
                                Inches(9.05), Inches(3.8), cd).chart
        for ser, c in zip(ch.plots[0].series, series):
            ser.smooth = False
            ser.format.line.color.rgb = _rgb(COUNTRY_COLORS[c])
            ser.format.line.width = Pt(2.5 if c == "ALL" else 1.75)
            ser.marker.style = XL_MARKER_STYLE.CIRCLE
            ser.marker.size = 5
            ser.marker.format.fill.solid()
            ser.marker.format.fill.fore_color.rgb = _rgb(COUNTRY_COLORS[c])
            ser.marker.format.line.color.rgb = _rgb(COUNTRY_COLORS[c])
    ch.has_title = False
    _legend(ch, 8)
    _style_axes(ch, True, None, None, font=8)


def _watchlist(deck, period, W):
    s = deck.content(f"Watchlist: weeks outside their normal range ({period['period_label']})")
    if W.empty:
        _text(s, "No week in this period was outside its normal range (±1.5 sd vs the previous 26 weeks).",
              0.48, 1.3, 9, 0.4, 11)
        return
    order = {"Total": 0, "Country": 1, "Country x Network": 2}
    W = W.assign(_o=W["level"].map(order), _a=W["ns_z"].abs())
    max_rows = 11
    # most important first (total > country > network, enough volume, strongest), shown by week
    shown = (W.sort_values(["_o", "low_volume", "_a"], ascending=[True, True, False])
             .head(max_rows).sort_values(["week_start", "_o"]))
    hdr = ["Week", "Where", "Signal", "Net sentiment", "Normal", "z", "Interactions", "Volume vs normal"]
    widths = [0.8, 1.9, 1.05, 1.05, 0.85, 0.6, 1.1, 1.7]
    tbl = s.shapes.add_table(len(shown) + 1, len(hdr), Inches(0.48), Inches(1.12), Inches(sum(widths)),
                             Inches(0.28 * (len(shown) + 1))).table
    tbl.first_row = False
    tbl.horz_banding = False
    for j, wd in enumerate(widths):
        tbl.columns[j].width = Inches(wd)

    def put(i, j, txt, color=COL["black"], bold=False, fill=COL["white"], size=8):
        cell = tbl.cell(i, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = _rgb(fill)
        cell.margin_top = cell.margin_bottom = Inches(0.01)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.clear()
        r = tf.paragraphs[0].add_run()
        r.text = txt
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.name = FONT_BOLD if bold else FONT
        r.font.color.rgb = _rgb(color)

    for j, hname in enumerate(hdr):
        put(0, j, hname, bold=True, fill=_tint(COL["blue"], 0.35))
    for i, r in enumerate(shown.itertuples(), 1):
        fill = COL["white"] if i % 2 else COL["tile"]
        if r.level == "Total":
            where = "Total"
        elif r.network == "ALL":
            where = _cname(r.country)
        else:
            where = f"{_cname(r.country)} · {NETWORK_LABELS[r.network]}"
        neg = r.flag_sentiment == "negative"
        put(i, 0, r.week_label[-3:], fill=fill, bold=True)
        put(i, 1, where, fill=fill)
        put(i, 2, ("▼ negative" if neg else "▲ positive"), COL["red"] if neg else COL["green"], True, fill)
        put(i, 3, _pct(r.net_sentiment), fill=fill)
        put(i, 4, _pct(r.ns_baseline), COL["text2"], fill=fill)
        put(i, 5, f"{r.ns_z:+.1f}", COL["text2"], fill=fill)
        put(i, 6, f"{int(r.volume):,}" + ("  low" if r.low_volume else ""),
            COL["orange"] if r.low_volume else COL["black"], fill=fill)
        spike = "spike" if bool(r.flag_volume_spike) else ""
        vb = "" if pd.isna(r.volume_baseline) else f"normal ≈ {int(round(r.volume_baseline)):,}"
        put(i, 7, (vb + ("  ·  " + spike if spike else "")).strip(" ·"), COL["text2"], fill=fill)
    more = len(W) - len(shown)
    note = "Share this list with the social media team to check what happened in these weeks. "
    if more > 0:
        note += f"{more} more flagged weeks are in the flagged_weeks sheet of this period's Excel file."
    _text(s, [[(note, {"size": 7, "color": COL["text2"]})]], 0.48, 5.0, 9.05, 0.25)


def _country(deck, period, P, weekly, country, notes, labels):
    gran, pid = period["granularity"], period["period_id"]
    col = f"period_{gran}"
    r = _cut(P, country, "ALL")
    head = f"{_cname(country)}: weekly net sentiment by network"
    s = deck.content(head)
    if r is not None:
        _text(s, [[(f"{_cname(country)} {period['period_label']}: ", {"size": 9, "bold": True}),
                   (f"net sentiment {_pct(r['net_sentiment'])}", {"size": 9,
                    "color": _level_color(r["net_sentiment_pctile"], r["periods_in_history"])}),
                   (f"  ·  {_pp(r['net_sentiment_vs_prev_pp'])} vs {labels['prev']}"
                    if labels["prev"] != labels["ly"] else "",
                    {"size": 9, "color": _delta_color(r["net_sentiment_vs_prev_pp"])}),
                   (f"  ·  {_pp(r['net_sentiment_vs_ly_pp'])} vs {labels['ly']}",
                    {"size": 9, "color": _delta_color(r["net_sentiment_vs_ly_pp"])}),
                   (f"  ·  {int(r['volume']):,} interactions", {"size": 9, "color": COL["text2"]})]],
              0.48, 1.05, 9.05, 0.25)
    cn = notes.get(country, [])
    chart_h = 2.55 if cn else 3.3
    wd = 2.92
    for j, net in enumerate(NETWORKS):
        x = 0.48 + j * (wd + 0.145)
        rr = _cut(P, country, net)
        t = NETWORK_LABELS[net]
        if rr is not None:
            v, lab = _cmp(rr, labels)
            t += f"   {_pct(rr['net_sentiment'])}"
            if lab:
                t += f" ({_pp_short(v)} vs {'LY' if lab == labels['ly'] else 'prev.'})"
        _trend_chart(s, _weekly_cut(weekly, country, net), col, pid, x, 1.62, wd, chart_h,
                     NETWORK_COLORS[net], _context_weeks(gran), title=t)
    if cn:
        _text(s, [[("Notes  ", {"size": 9, "bold": True})]] +
              [[("•  " + t, {"size": 8})] for t in cn[:4]], 0.48, 4.3, 9.05, 0.9)


def _across_years(deck, period, K, calendar):
    gran = period["granularity"]
    same = calendar[(calendar["granularity"] == gran) & (calendar["period_index"] == period["period_index"])
                    & (calendar["year"] <= period["year"])].sort_values("year")
    if len(same) < 2:
        return
    same = same.tail(4)
    what = period["period_label"].replace(str(period["year"]), "").strip()
    s = deck.content(f"{what} across the years: net sentiment by country" if what
                     else "Year over year: net sentiment by country")
    series = ["ALL"] + COUNTRIES
    cd = CategoryChartData()
    cd.categories = [_cname(c) for c in series]
    vols = []
    for pid, yr in zip(same["period_id"], same["year"]):
        Q = K[(K["granularity"] == gran) & (K["period_id"] == pid)]
        vals = []
        for c in series:
            r = _row(Q, "global") if c == "ALL" else _row(Q, "country", c)
            vals.append(None if r is None else r["net_sentiment"])
            if c == "ALL":
                vols.append((yr, None if r is None else int(r["volume"])))
        cd.add_series(str(yr), _clean(vals))
    ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.48), Inches(1.15),
                            Inches(9.05), Inches(3.6), cd).chart
    ch.has_title = False
    colors = YEAR_COLORS[-(len(same) - 1):] + [COL["blue"]] if len(same) > 1 else [COL["blue"]]
    for ser, c in zip(ch.plots[0].series, colors):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = _rgb(c)
    pl = ch.plots[0]
    pl.gap_width = 70
    pl.has_data_labels = True
    pl.data_labels.number_format = "0%"
    pl.data_labels.number_format_is_linked = False
    pl.data_labels.font.size = Pt(7)
    _legend(ch, 8)
    _style_axes(ch, True, None, None, font=8)
    vt = "   ".join(f"{y}: {v:,}" for y, v in vols if v is not None)
    _text(s, [[("All interactions  ", {"size": 7, "bold": True}), (vt, {"size": 7, "color": COL["text2"]}),
               (f"   ·   {period['period_label']} in blue", {"size": 7, "color": COL["text2"]})]],
          0.48, 4.85, 9.05, 0.25)


def _content_mix(deck, period, P):
    base = P[P["dimension"].isin(["network_content_type", "country_network_content_type"])].copy()
    if base.empty:
        return
    base["pos_n"] = base["positive_ratio"] * base["volume"]
    base["neg_n"] = base["negative_ratio"] * base["volume"]
    base["ctry"] = np.where(base["dimension"] == "network_content_type", "ALL", base["country"])
    agg = base.groupby(["ctry", "content_type"])[["volume", "pos_n", "neg_n"]].sum().reset_index()
    agg["ns"] = (agg["pos_n"] - agg["neg_n"]) / agg["volume"].replace(0, np.nan)
    types = [t for t in ["Comment", "Reply", "Post", "DM"] if t in set(agg["content_type"])]
    series = ["ALL"] + COUNTRIES
    s = deck.content("Appendix: interaction mix by content type")
    cd = CategoryChartData()
    cd.categories = [_cname(c) for c in series]
    for t in types:
        vals = []
        for c in series:
            a = agg[agg["ctry"] == c]
            tot = a["volume"].sum()
            v = a[a["content_type"] == t]["volume"].sum()
            vals.append(float(v / tot) if tot else None)
        cd.add_series(t, vals)
    ch = s.shapes.add_chart(XL_CHART_TYPE.BAR_STACKED_100, Inches(0.48), Inches(1.15),
                            Inches(5.4), Inches(3.7), cd).chart
    ch.has_title = False
    for ser, t in zip(ch.plots[0].series, types):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = _rgb(CONTENT_COLORS.get(t, COL["lblue"]))
    pl = ch.plots[0]
    pl.gap_width = 60
    pl.has_data_labels = True
    pl.data_labels.number_format = "0%"
    pl.data_labels.number_format_is_linked = False
    pl.data_labels.font.size = Pt(7)
    _legend(ch, 8)
    _style_axes(ch, True, 0, 1, font=8)
    ch.category_axis.reverse_order = True
    # net sentiment by content type
    _text(s, [[("Net sentiment by content type", {"size": 10, "bold": True})]], 6.1, 1.15, 3.4, 0.25)
    tbl = s.shapes.add_table(len(series) + 1, len(types) + 1, Inches(6.1), Inches(1.45),
                             Inches(3.43), Inches(0.3 * (len(series) + 1))).table
    tbl.first_row = False
    tbl.horz_banding = False
    tbl.columns[0].width = Inches(0.85)
    for j in range(1, len(types) + 1):
        tbl.columns[j].width = Inches((3.43 - 0.85) / len(types))
    def put(i, j, txt, color=COL["black"], bold=False, fill=COL["white"]):
        cell = tbl.cell(i, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = _rgb(fill)
        cell.margin_top = cell.margin_bottom = Inches(0.01)
        tf = cell.text_frame
        tf.clear()
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = txt
        r.font.size = Pt(7 if (bold and i == 0) else 8)
        r.font.bold = bold
        r.font.name = FONT_BOLD if bold else FONT
        r.font.color.rgb = _rgb(color)
    put(0, 0, "", fill=COL["white"])
    for j, t in enumerate(types, 1):
        put(0, j, t, bold=True, fill=_tint(CONTENT_COLORS.get(t, COL["lblue"]), 0.45))
    for i, c in enumerate(series, 1):
        put(i, 0, _cname(c), bold=True)
        for j, t in enumerate(types, 1):
            a = agg[(agg["ctry"] == c) & (agg["content_type"] == t)]
            if a.empty or not a["volume"].iloc[0]:
                put(i, j, "–", COL["text2"])
            else:
                put(i, j, _pct(a["ns"].iloc[0]))
    _text(s, [[("Share of interactions per content type (left) and their net sentiment (right). "
                "DMs and replies often carry service questions rather than reactions to posts.",
                {"size": 7, "color": COL["text2"]})]], 6.1, 3.45, 3.43, 0.8)


def _methodology(deck, settings):
    s = deck.content("Methodology")
    left = [
        [("Data", {"size": 10, "bold": True})],
        [("Social media conversations (Brandwatch Engage export format) on the brand's "
          "Instagram, TikTok and Facebook channels per market (non-brand content).", {"size": 8.5})],
        [("Sentiment model", {"size": 10, "bold": True})],
        [("Transformer sentiment models (English RoBERTa, multilingual XLM-RoBERTa) for social "
          "media comments in English, Spanish, Italian and French. Read results as directional "
          "signals of conversation health, not exact measurements.", {"size": 8.5})],
        [("KPIs", {"size": 10, "bold": True})],
        [("Net sentiment = positive share − negative share. Period values are volume-weighted "
          "from daily data, so they are exact for any date range.", {"size": 8.5})],
    ]
    right = [
        [("Weeks", {"size": 10, "bold": True})],
        [("ISO weeks (Monday to Sunday). A week belongs to the period that contains its Thursday. "
          "Period totals use exact calendar dates.", {"size": 8.5})],
        [("Flagged weeks", {"size": 10, "bold": True})],
        [(f"A week is flagged when its net sentiment is at least {settings['flag_z']} standard "
          f"deviations away from the previous {settings['flag_window_weeks']} weeks of the same "
          "country / network (below = negative, above = positive).", {"size": 8.5})],
        [("Low volume", {"size": 10, "bold": True})],
        [(f"Below {settings['low_volume_weekly']:g} interactions per week (scaled by days / 7 for "
          "periods). Shown in orange; numbers are never hidden, but read them with care.", {"size": 8.5})],
    ]
    _text(s, left, 0.48, 1.15, 4.3, 3.9, line_spacing=3)
    _text(s, right, 5.23, 1.15, 4.3, 3.9, line_spacing=3)


def _end(deck, contact):
    theme.end_slide(deck.prs, contact)


# ---------------------------------------------------------------- entry point
def build_period_deck(
    path: Path,
    period: pd.Series,
    period_kpis: pd.DataFrame,
    weekly: pd.DataFrame,
    watchlist: pd.DataFrame,
    calendar: pd.DataFrame,
    notes: dict,
    manifest: dict,
    settings: dict,
) -> None:
    gran, pid = period["granularity"], period["period_id"]
    K = period_kpis
    P = K[(K["granularity"] == gran) & (K["period_id"].astype(str) == str(pid))]
    cal_ids = calendar.set_index(["granularity", "period_id"])["period_label"].to_dict()
    first = calendar[calendar["granularity"] == gran].sort_values("start")["period_label"].iloc[0]
    ly_label = cal_ids.get((gran, period["ly_period_id"]), period["ly_period_id"])
    labels = {
        "prev": cal_ids.get((gran, period["prev_period_id"]), period["prev_period_id"]),
        "ly": ly_label,
        "ly_short": "LY",
        "first": first,
    }
    wcol = f"period_{gran}"
    W_flags = watchlist[watchlist[wcol].astype(str) == str(pid)]
    deck = _Deck(period, settings)
    deck.source = (f"Source: SIS (Brandwatch conversations, in-house sentiment model) · data to "
                   f"{manifest.get('last_complete_day')} · generated {date.today():%d/%m/%Y}")
    global Z_BAND
    Z_BAND = float(settings.get("flag_z", 1.5))

    _cover(deck, period, settings)
    _headline(deck, period, P, W_flags, notes, labels)
    _scorecard(deck, period, P, labels)
    _total_trend(deck, period, weekly, W_flags, notes)
    if gran != "monthly":
        _month_by_month(deck, period, K)
    _watchlist(deck, period, W_flags)
    deck.divider("Countries")
    for c in COUNTRIES:
        _country(deck, period, P, weekly, c, notes, labels)
    _across_years(deck, period, K, calendar)
    deck.divider("Appendix")
    _content_mix(deck, period, P)
    _methodology(deck, settings)
    _end(deck, settings.get("ppt_contact", ""))
    path.parent.mkdir(parents=True, exist_ok=True)
    deck.prs.save(str(path))
