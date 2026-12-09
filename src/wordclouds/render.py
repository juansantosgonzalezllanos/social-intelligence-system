"""Wordcloud PNG: one item per concept, size = comments, colour = net sentiment."""

from __future__ import annotations

import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import pandas as pd
from wordcloud import WordCloud

from src.wordclouds.tables import NEG_NET, POS_NET

MAX_WORDS = 80
SEED = 42
FONT_PATH = font_manager.findfont("DejaVu Sans")   # ships with matplotlib, renders every script
SHADES = {
    "positive": ["#1B5E20", "#2E7D32", "#43A047"],
    "negative": ["#B71C1C", "#C62828", "#E53935"],
    "neutral": ["#0D47A1", "#1565C0", "#1E88E5"],
}


def _colour(item: str, cls: str) -> str:
    shades = SHADES[cls]
    return shades[zlib.crc32(item.encode("utf-8")) % len(shades)]


def cloud(items: pd.DataFrame, width: int = 1600, height: int = 1000) -> WordCloud:
    """The cloud itself: one item per concept (label_en), size = comments, colour = colour_class."""
    top = items.head(MAX_WORDS)
    freqs = dict(zip(top["label_en"], top["comments"].astype(float)))
    colours = {r.label_en: _colour(r.label_en, r.colour_class) for r in top.itertuples()}
    return WordCloud(
        width=width, height=height, background_color="white", max_words=MAX_WORDS,
        collocations=False, prefer_horizontal=1.0, random_state=SEED, margin=6,
        font_path=FONT_PATH, relative_scaling=0.6, min_font_size=12,
        color_func=lambda word, **_: colours.get(word, "#555555"),
    ).generate_from_frequencies(freqs)


def render_wordcloud(items: pd.DataFrame, title: str, subtitle: str, path: Path) -> None:
    wc = cloud(items)

    fig = plt.figure(figsize=(16, 11), dpi=120)
    ax = fig.add_axes((0.02, 0.07, 0.96, 0.83))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    fig.suptitle(title, fontsize=22, fontweight="bold", y=0.975)
    fig.text(0.5, 0.915, subtitle, ha="center", fontsize=11, color="#444444")
    legend = [
        Patch(color=SHADES["positive"][1], label=f"positive (net sentiment ≥ {POS_NET:+.2f})"),
        Patch(color=SHADES["neutral"][1], label="neutral"),
        Patch(color=SHADES["negative"][1], label=f"negative (net sentiment ≤ {NEG_NET:+.2f})"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
