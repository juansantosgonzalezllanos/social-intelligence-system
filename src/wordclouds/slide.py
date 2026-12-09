"""
Story one-pager: SIS_<period_id>_story.pptx, one slide per period.

    left   the period's wordcloud (GLOBAL, without its own title) + colour key and the
           share of comments about us
    right  story.md: "What's going well", "What's going badly", "The wider conversation"
           (concept names in bold, as written with Claude)

Built from story.md and concepts.csv in the period folder; the slide frame comes
from src/reporting/theme.py (no template file).
"""

from __future__ import annotations

import io
import re
from datetime import date
from pathlib import Path

import pandas as pd
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from src.reporting import theme
from src.reporting.theme import FONT, FONT_BOLD
from src.wordclouds.render import SHADES, cloud
from src.wordclouds import review
from src.wordclouds.review import HIDDEN, NOT_OPERATIONAL
from src.wordclouds.tables import NEG_NET, POS_NET, about_us

GREY = "595959"
SECTIONS = ("What's going well", "What's going badly", "The wider conversation")

# content zone (slide 10 x 5.625 in): x 0.48-9.52, y 1.15-5.15
CLOUD_BOX = (0.48, 1.30, 3.80, 2.375)     # x, y, w, h (cloud image is 1.6:1)
STORY_BOX = (4.50, 1.22, 5.03, 3.80)


def parse_story(text: str) -> tuple[str | None, dict[str, list[str]]]:
    """Title ('# ...') and bullets per '### ' section of story.md."""
    title, sections, current = None, {}, None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("# ") and title is None:
            title = s[2:].strip()
        elif s.startswith("###") or s.startswith("## "):
            current = s.lstrip("#").strip().replace("’", "'")
            sections[current] = []
        elif current and s[:2] in ("- ", "* "):
            sections[current].append(s[2:].strip())
        elif current and s and sections[current]:
            sections[current][-1] += " " + s          # wrapped bullet line
        elif current and s:
            sections[current].append(s)
    return title, sections


def _runs(paragraph, text: str, size: float, color: str = "000000") -> None:
    """Text with **bold** parts in the bold font."""
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not part:
            continue
        r = paragraph.add_run()
        r.text = part
        r.font.size = Pt(size)
        r.font.name = FONT_BOLD if i % 2 else FONT
        r.font.color.rgb = RGBColor.from_string(color.lstrip("#"))


def _fit_size(blocks: list[list[str]], width_in: float, height_in: float) -> float:
    """Largest body size (pt) at which the sections fit the box. Estimate: the body font averages about
    0.5 em per character; line height 1.2 x size; spacing as set in build_story_slide."""
    import math
    for size in (9, 8.5, 8, 7.5, 7):
        chars_per_line = width_in * 72 / (0.5 * size)
        height = 0.0
        for bullets in blocks:
            height += 1.2 * (size + 1.5) + 2 + 5                   # heading + spacing
            for b in bullets or ["-"]:
                height += math.ceil((len(b) + 3) / chars_per_line) * 1.2 * size + 2
        if height <= height_in * 72:
            return size
    return 7


def _textbox(slide, x, y, w, h):
    tf = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = Inches(0.03)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    return tf


def build_story_slide(path: Path, period: pd.Series, story_md: Path, concepts_csv: Path,
                      min_period_comments: int, last_complete_day: str, max_per_cloud: int = 40) -> None:
    title, sections = parse_story(story_md.read_text(encoding="utf-8"))
    table = pd.read_csv(concepts_csv, encoding="utf-8-sig", keep_default_na=False)
    table = table[table["scope"] == "GLOBAL"] if "scope" in table else table
    items = table[~table["category"].isin([NOT_OPERATIONAL, HIDDEN])
                  & (pd.to_numeric(table["comments"]) >= min_period_comments)]
    items = items.assign(comments=pd.to_numeric(items["comments"])).sort_values("comments", ascending=False)

    prs = theme.new_presentation()
    s = theme.content_slide(
        prs,
        title or f"{review.CATEGORY_SET['title']} · {period['period_label']}",
        f"Source: SIS (social conversations, external) · concepts and sentiment: SIS models · "
        f"story drafted by an LLM (Claude) from the period's comments, reviewed by an analyst · "
        f"data to {last_complete_day} · generated {date.today():%d/%m/%Y}",
    )

    # left: cloud, key, share about us
    x, y, w, h = CLOUD_BOX
    if len(items):
        buf = io.BytesIO()
        cloud(items.head(max_per_cloud), width=1520, height=950).to_image().save(buf, format="PNG")
        buf.seek(0)
        s.shapes.add_picture(buf, Inches(x), Inches(y), Inches(w), Inches(h))
    key = _textbox(s, x, y + h + 0.08, w, 0.22).paragraphs[0]
    for label, cls in ((f"positive (net ≥ {POS_NET:+.2f})", "positive"), ("neutral", "neutral"),
                       (f"negative (net ≤ {NEG_NET:+.2f})", "negative")):
        _runs(key, "■ ", 8, SHADES[cls][1])
        _runs(key, label + "   ", 7, GREY)
    n_oper, n_creator = about_us(table.assign(comments=pd.to_numeric(table["comments"])))
    total = int(pd.to_numeric(table["period_comments"]).iloc[0]) if "period_comments" in table and len(table) else 0
    share = f" ({n_oper / total:.0%} of {total:,} external comments)" if total else ""
    note = _textbox(s, x, y + h + 0.32, w, 0.8)
    about = review.CATEGORY_SET["about"]
    _runs(note.paragraphs[0], f"**{n_oper:,} {about}**{share}, the same base as the story. "
                              f"Creator content ({n_creator:,} comments: hauls, showcases and giveaways by "
                              f"creators) appears in the cloud as context but is not counted in the {about}; "
                              "non-operational chat is left out. One item per concept · size = comments · "
                              f"colour = net sentiment · {min(len(items), max_per_cloud)} of {len(items)} concepts "
                              "shown. Details: concepts.csv in the period folder.", 7, GREY)

    # right: the story
    x, y, w, h = STORY_BOX
    tf = _textbox(s, x, y, w, h)
    blocks = [next((v for k, v in sections.items() if k.lower().startswith(n.lower()[:15])), [])
              for n in SECTIONS]
    size = _fit_size(blocks, w - 0.06, h)
    first = True
    for name, bullets in zip(SECTIONS, blocks):
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        p.space_before = Pt(0 if first else 5)
        p.space_after = Pt(2)
        _runs(p, f"**{name}**", size + 1.5)
        first = False
        for b in bullets or ["–"]:
            p = tf.add_paragraph()
            p.alignment = PP_ALIGN.LEFT
            p.space_after = Pt(2)
            _runs(p, "•  " + b, size)

    path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(path))
