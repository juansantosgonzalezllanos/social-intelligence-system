"""
Period tables and story inputs for the wordclouds layer.

period_table: one row per concept (concepts with the same English name merged) for the
comments of one period and scope: comments, share, sentiment split, net sentiment, colour,
content-type and country mix, examples. story_input: the markdown the LLM turns into story.md
(task B), with computed key facts and, per concept, what the comments scored positive and
negative actually say (the "why").
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.wordclouds import review as _review
from src.wordclouds.review import CREATOR, HIDDEN, NOT_OPERATIONAL
from src.wordclouds.text import mask_pii

POS_NET = 0.25              # net sentiment >= this -> green
NEG_NET = -0.05             # net sentiment <= this -> red, otherwise blue
WHY_EXAMPLES = 4            # positive and negative example comments per concept
STORY_TOP_CONCEPTS = 20     # largest operational concepts with their "why" (plus every red one)
FACT_MIN_COMMENTS = 10      # min. comments to appear in key facts / red "why" list


def sentiment_stats(labels: np.ndarray) -> dict:
    n = len(labels)
    if n == 0:
        return {"positive": 0.0, "neutral": 0.0, "negative": 0.0, "net": 0.0, "colour_class": "neutral"}
    pos = float(np.mean(labels == "POSITIVE"))
    neu = float(np.mean(labels == "NEUTRAL"))
    neg = float(np.mean(labels == "NEGATIVE"))
    net = pos - neg
    cls = "positive" if net >= POS_NET else "negative" if net <= NEG_NET else "neutral"
    return {"positive": pos, "neutral": neu, "negative": neg, "net": net, "colour_class": cls}


def _mix(values: np.ndarray, top: int = 3) -> str:
    shares = pd.Series(values).value_counts(normalize=True).head(top)
    return " · ".join(f"{k} {v:.0%}" for k, v in shares.items())


def pick_examples(cands: np.ndarray, k: int, close: np.ndarray, is_post: np.ndarray, raw: np.ndarray) -> list[int]:
    """Customers' own words first (comments, replies, DMs), then posts; closest to the concept
    centre first; no duplicate texts."""
    order = cands[np.lexsort((-close[cands], is_post[cands]))]
    picked, seen = [], set()
    for i in order:
        key = " ".join(raw[i].lower().split())[:120]
        if key in seen:
            continue
        seen.add(key)
        picked.append(int(i))
        if len(picked) == k:
            break
    return picked


def period_table(docs: pd.DataFrame, topics: np.ndarray, close: np.ndarray, concepts: pd.DataFrame,
                 in_period: np.ndarray) -> pd.DataFrame:
    labels = docs["sentiment_active"].to_numpy()
    is_post = (docs["content_type"].astype(str).str.lower() == "post").to_numpy()
    raw = docs["content"].to_numpy()
    ctype, country = docs["content_type"].to_numpy(), docs["country"].to_numpy()
    rows = []
    for _, grp in concepts[concepts["category"] != HIDDEN].groupby("group"):
        idx = in_period[np.isin(topics[in_period], grp["topic"].to_numpy())]
        if len(idx) == 0:
            continue
        ex = pick_examples(idx, 3, close, is_post, raw)
        pos_ex = pick_examples(idx[labels[idx] == "POSITIVE"], WHY_EXAMPLES, close, is_post, raw)
        neg_ex = pick_examples(idx[labels[idx] == "NEGATIVE"], WHY_EXAMPLES, close, is_post, raw)
        rows.append({
            "label_en": grp["label_en"].iloc[0],
            "category": grp["category"].iloc[0],
            "comments": len(idx),
            "share": len(idx) / max(len(in_period), 1),
            **sentiment_stats(labels[idx]),
            "content_types": _mix(ctype[idx]),
            "countries": _mix(country[idx]),
            "topics": ",".join(str(t) for t in grp["topic"]),
            **{f"example_{k + 1}": mask_pii(raw[i]) for k, i in enumerate(ex)},
            "positive_examples": " || ".join(mask_pii(raw[i]) for i in pos_ex),
            "negative_examples": " || ".join(mask_pii(raw[i]) for i in neg_ex),
        })
    cols = ["label_en", "category", "comments", "share", "positive", "neutral", "negative", "net",
            "colour_class", "content_types", "countries", "topics", "positive_examples", "negative_examples"]
    out = pd.DataFrame(rows, columns=None if rows else cols)
    return out.sort_values("comments", ascending=False).reset_index(drop=True)


def add_changes(table: pd.DataFrame, prev: pd.DataFrame | None, ly: pd.DataFrame | None) -> pd.DataFrame:
    for col, other in (("change_vs_prev", prev), ("change_vs_ly", ly)):
        if other is None or other.empty:
            table[col] = np.nan
            continue
        base = dict(zip(other["label_en"], other["comments"]))
        table[col] = [(n / base[lbl] - 1) if base.get(lbl) else np.nan
                      for lbl, n in zip(table["label_en"], table["comments"])]
    return table


def about_us(table: pd.DataFrame) -> tuple[int, int]:
    """(comments about us, creator content comments). "About us" = operational concepts only: not
    creator content (shown in the cloud as context), not non-operational chat, not hidden names.
    The one base used by the cloud subtitle, the story input and the slide."""
    cat = table["category"]
    oper = ~cat.isin([NOT_OPERATIONAL, HIDDEN, CREATOR])
    return int(table.loc[oper, "comments"].sum()), int(table.loc[cat == CREATOR, "comments"].sum())


def story_input(period: dict, table: pd.DataFrame, n_total: int, reviewed: bool) -> str:
    shown = table[table["category"] != NOT_OPERATIONAL]
    creator = shown[shown["category"] == CREATOR]
    oper = shown[shown["category"] != CREATOR]   # main findings: what customers say, without creator content
    big = oper[oper["comments"] >= FACT_MIN_COMMENTS]
    n_oper, _ = about_us(table)

    def fmt(r) -> str:
        changes = [f"{getattr(r, c):+.0%} {lbl}" for c, lbl in
                   (("change_vs_prev", "vs previous"), ("change_vs_ly", "vs last year"))
                   if not pd.isna(getattr(r, c))]
        return (f"{r.label_en} [{r.category}]: {r.comments} comments, net {r.net:+.2f}"
                + (f", {', '.join(changes)}" if changes else ""))

    lines = [
        f"# Story input · {period['period_label']}",
        "",
        f"Scope: global, external comments. Comments analysed: {n_total:,}; "
        f"{_review.CATEGORY_SET['about_base']}: {n_oper:,} ({n_oper / max(n_total, 1):.0%}).",
        f"Previous period: {period['prev_period_id']}; same period last year: {period['ly_period_id']} "
        "(changes are given where those periods have data).",
        "Net sentiment runs from -1 to +1 (share positive minus share negative, automatic model).",
    ]
    if not reviewed:
        lines.append("NOTE: concept names and categories are drafts (concepts_review.csv not reviewed yet).")

    lines += ["", "## Key facts (computed; use them to choose and order, do not print the numbers)"]
    lines.append("- Largest operational concepts: " + "; ".join(fmt(r) for r in oper.head(5).itertuples()))
    lines.append(f"- Most positive (min. {FACT_MIN_COMMENTS} comments): "
                 + "; ".join(fmt(r) for r in big.sort_values("net", ascending=False).head(3).itertuples()))
    lines.append(f"- Most negative (min. {FACT_MIN_COMMENTS} comments): "
                 + "; ".join(fmt(r) for r in big.sort_values("net").head(3).itertuples()))
    rising = big.dropna(subset=["change_vs_prev"]).sort_values("change_vs_prev", ascending=False).head(3)
    if len(rising):
        lines.append("- Biggest increases vs previous period: " + "; ".join(fmt(r) for r in rising.itertuples()))

    lines += ["", "## Categories (operational): comments, net sentiment"]
    for cat, g in oper.groupby("category"):
        net = float((g["net"] * g["comments"]).sum() / g["comments"].sum())
        lines.append(f"- {cat}: {int(g['comments'].sum())}, net {net:+.2f}")

    lines += ["", "## Why: what customers say, per operational concept (masked, original language)",
              "Examples are customers' comments, replies and DMs first, posts only when there are too few.",
              "The positive/negative split is the automatic model's: judge each example by its text "
              "(polite complaints are sometimes scored positive)."]
    why = oper.head(STORY_TOP_CONCEPTS)
    red = big[(big["colour_class"] == "negative") & ~big.index.isin(why.index)]
    for r in pd.concat([why, red]).itertuples():
        lines += ["", f"### {fmt(r)}", f"Positive {r.positive:.0%} · neutral {r.neutral:.0%} · "
                  f"negative {r.negative:.0%} · {r.content_types} · {r.countries}"]
        for kind, text in (("Scored negative by the model", r.negative_examples),
                           ("Scored positive by the model", r.positive_examples)):
            if isinstance(text, str) and text:
                lines.append(f"{kind}:")
                lines += [f'- "{t}"' for t in text.split(" || ")]

    lines += ["", "## Creator content (context only: reviews, hauls and giveaways by creators)"]
    for r in creator.head(5).itertuples():
        lines.append(f"- {fmt(r)}")
        for kind, text in (("Scored negative", r.negative_examples), ("Scored positive", r.positive_examples)):
            if isinstance(text, str) and text:
                lines += [f'  - {kind}: "{t}"' for t in text.split(" || ")[:2]]
    if creator.empty:
        lines.append("- none")

    lines += ["", "## Largest concepts overall (including not operational)"]
    for r in table.head(10).itertuples():
        lines.append(f"- {r.label_en} [{r.category}]: {r.comments} comments, net {r.net:+.2f}")
    return "\n".join(lines) + "\n"
