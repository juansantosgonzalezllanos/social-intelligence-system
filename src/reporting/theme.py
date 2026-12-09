"""
Slide theme shared by the period deck (reporting/deck.py) and the story slide
(wordclouds/slide.py).

No template file: every slide is drawn in code on a 16:9 canvas (10 x 5.625 in),
so the decks carry no third-party branding and the look is defined in one place.
"""

from __future__ import annotations

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

SLIDE_W, SLIDE_H = 10.0, 5.625

FONT = "Segoe UI"
FONT_BOLD = "Segoe UI Semibold"
FONT_MONO = "Consolas"

# Neutral, slate-based palette. Keys are shared with the chart code.
COL = {
    "blue": "2563EB", "lblue": "93C5FD", "pink": "DB2777", "mauve": "C4B5FD",
    "teal": "0D9488", "orange": "D97706", "red": "DC2626", "green": "16A34A",
    "purple": "4F46E5", "black": "0F172A", "white": "FFFFFF",
    "text2": "64748B", "grid": "E2E8F0", "axis": "CBD5E1", "tile": "F1F5F9",
    "ink": "0F172A", "ink2": "1E293B", "muted": "94A3B8",
}

# Accent per period type (cover bar, divider bar)
GRANULARITY_ACCENT = {"monthly": "blue", "bimonthly": "pink", "quarterly": "teal",
                      "tertial": "purple", "halfyearly": "orange", "yearly": "green"}

_BLANK, _TITLE_ONLY = 6, 5   # layout indices in python-pptx's default template
CONTENT_TOP = 1.15            # content zone: x 0.48-9.52, y 1.15-5.15


def rgb(hexc: str) -> RGBColor:
    return RGBColor.from_string(hexc)


def new_presentation() -> Presentation:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SLIDE_W), Inches(SLIDE_H)
    return prs


def textbox(slide, text, x, y, w, h, size=10, color="black", bold=False, font=None,
            align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.name = font or (FONT_BOLD if bold else FONT)
    r.font.color.rgb = rgb(COL.get(color, color))
    return tb


def rect(slide, x, y, w, h, color):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(COL.get(color, color))
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def _dark(slide):
    rect(slide, 0, 0, SLIDE_W, SLIDE_H, "ink")


def content_slide(prs, title: str, source: str = "", tag: str = "SIS"):
    """White slide: title, source line and a small tag."""
    s = prs.slides.add_slide(prs.slide_layouts[_TITLE_ONLY])
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.48), Inches(0.32), Inches(9.04), Inches(0.6)
    t.text = title
    tf = t.text_frame
    tf.vertical_anchor = MSO_ANCHOR.BOTTOM
    for p in tf.paragraphs:
        p.alignment = PP_ALIGN.LEFT
        for r in p.runs:
            r.font.size, r.font.name, r.font.bold = Pt(20), FONT_BOLD, False
            r.font.color.rgb = rgb(COL["ink"])
    if source:
        textbox(s, source, 0.48, 5.28, 8.2, 0.22, size=6.5, color="text2")
    textbox(s, tag, 8.9, 5.28, 0.62, 0.22, size=6.5, color="muted", font=FONT_MONO, align=PP_ALIGN.RIGHT)
    return s


def cover_slide(prs, title: str, subtitle: str, date_text: str, accent: str = "blue"):
    s = prs.slides.add_slide(prs.slide_layouts[_BLANK])
    _dark(s)
    textbox(s, "SOCIAL INTELLIGENCE SYSTEM", 0.6, 1.55, 8.8, 0.3, size=9, color=accent, font=FONT_MONO)
    textbox(s, title, 0.6, 1.9, 8.8, 0.8, size=32, color="white", bold=True)
    textbox(s, subtitle, 0.6, 2.85, 8.8, 0.4, size=12, color="axis")
    textbox(s, date_text, 0.6, 4.9, 4.0, 0.25, size=8, color="muted", font=FONT_MONO)
    return s


def divider_slide(prs, title: str, accent: str = "blue"):
    s = prs.slides.add_slide(prs.slide_layouts[_BLANK])
    _dark(s)
    textbox(s, "SECTION", 0.6, 1.95, 8.8, 0.3, size=9, color=accent, font=FONT_MONO)
    textbox(s, title, 0.6, 2.3, 8.8, 0.9, size=30, color="white", bold=True)
    return s


def end_slide(prs, contact: str = ""):
    s = prs.slides.add_slide(prs.slide_layouts[_BLANK])
    _dark(s)
    textbox(s, "Thank you", 0.6, 2.1, 8.8, 0.7, size=30, color="white", bold=True)
    if contact:
        textbox(s, contact, 0.6, 2.85, 8.8, 0.35, size=11, color="axis")
    return s
