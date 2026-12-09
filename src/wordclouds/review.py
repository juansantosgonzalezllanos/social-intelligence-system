"""
Concept review for the wordclouds layer: _review/concepts_review.csv.

One row per concept with draft English name and category (made here, locally) and three
columns filled in a Claude session (llm_instructions.md, task A): label_en, category,
exclude_posts. The file is created once per set of concepts and never overwritten. After a
refit the old file is archived and a new one is created; concepts that closely match an old
reviewed concept get its name, category and exclude_posts already filled in (carried_from),
so only new concepts need a review.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from config import WORDCLOUDS_CATEGORY_SET
from src.wordclouds.concepts import UNASSIGNED, unit
from src.wordclouds.text import make_vectorizer, mask_pii

NOT_OPERATIONAL = "Not operational"
HIDDEN = "Hidden (names)"
CREATOR = "Creator content"
DROPPED = -2                 # comments left out on purpose (exclude_posts posts, leftovers)
CARRY_OVER_MIN_SIM = 0.9     # new concept takes an old reviewed name when its centre is this close
SPLIT_BASE = 1000            # topic ids of split-off concepts (concept_splits.csv); never a fitted id

# Draft categories: English example sentences per category; a concept gets the closest one.
# Two sets (WORDCLOUDS_CATEGORY_SET in config.py): "retail" is the production set for brand
# comments; "sample" fits the bundled public tweets, which are not about any brand.
RETAIL_EXAMPLES = {
    "Product quality": [
        "the product broke after one day", "poor quality, it does not work", "cheap junk, a waste of money",
    ],
    "Product range & design": [
        "I love these cute Christmas decorations", "the new collection is so pretty",
        "look at the products I bought, my haul",
    ],
    "Price & promotions": [
        "the prices are too expensive", "discounts, promotions and sales", "great value for the price",
    ],
    "Stock & availability": [
        "it is out of stock, sold out everywhere", "is this product available in store",
        "when will it be back in stock",
    ],
    "Online orders & delivery": [
        "my online order has not arrived", "the delivery is late", "shipping and tracking of my parcel",
    ],
    "Returns & refunds": [
        "I want a refund for my order", "how can I return the product", "I am still waiting for my money back",
    ],
    "Stores & staff": [
        "the staff in the shop were lovely", "where is the nearest store, opening hours",
        "so happy a new store opened in my city",
    ],
    "Website & app": [
        "the app does not work", "I cannot find the product on the website", "problem paying on the website",
    ],
    "Customer service": [
        "nobody answers my messages", "I am still waiting for a reply from customer service",
        "sorry to bother you again, I wrote several times",
    ],
    "Gift cards & loyalty": [
        "gift card", "loyalty card and points", "voucher or gift ticket",
    ],
    "Brand perception": [
        "I love this brand, my favourite shop", "this shop always makes me happy",
        "this brand is terrible, never again",
    ],
    CREATOR: [
        "my haul from the store today, look at everything I bought", "giveaway: follow and tag a friend to win",
        "outfit of the day", "new in at the shop, which one would you pick",
    ],
    NOT_OPERATIONAL: [
        "now open at the shopping centre, come and discover the new store",
        "I am a content creator and would love to collaborate with your brand",
        "invitation to our event, would you like to attend",
        "sponsorship or donation request for our charity",
        "people arguing and insulting each other in the comments",
        "religion, politics or personal stories unrelated to shopping",
        "a TV series, music or film",
    ],
}
SAMPLE_EXAMPLES = {
    "Politics & government": [
        "the new government and its ministers", "elections, parliament and politicians",
        "economic reforms and the national budget",
    ],
    "Environment & energy": [
        "climate change and global warming", "renewable energy, solar panels and wind farms",
        "protecting biodiversity and endangered species",
    ],
    "Education": [
        "the school reform", "teachers, students and classes", "the public school system",
    ],
    "Sports": [
        "the game last night and the final score", "my team won the league", "players, coaches and transfers",
    ],
    "TV, music & events": [
        "the new episode tonight", "this song is amazing, the concert", "going to the show this weekend",
    ],
    "Technology": [
        "the new smartphone and its apps", "Android, iPhone and Windows Phone", "the internet and websites",
    ],
    CREATOR: [
        "watch my new video, link in bio", "giveaway: follow and tag a friend to win",
        "my outfit of the day",
    ],
    NOT_OPERATIONAL: [
        "good morning, good night, see you tomorrow", "short reactions and chat replies with no common subject",
        "people arguing and insulting each other", "religion and personal stories",
    ],
}

CATEGORY_SETS = {
    "retail": {"examples": RETAIL_EXAMPLES, "title": "What customers say about us",
               "about": "comments about us", "about_base": "about the brand's operations"},
    "sample": {"examples": SAMPLE_EXAMPLES, "title": "What the conversation is about",
               "about": "comments on the shown topics", "about_base": "on the shown topics"},
}
if WORDCLOUDS_CATEGORY_SET not in CATEGORY_SETS:
    raise ValueError(f"WORDCLOUDS_CATEGORY_SET = {WORDCLOUDS_CATEGORY_SET!r} is not valid. "
                     f"Use one of: {', '.join(CATEGORY_SETS)}")
CATEGORY_SET = CATEGORY_SETS[WORDCLOUDS_CATEGORY_SET]
CATEGORY_EXAMPLES = CATEGORY_SET["examples"]
CATEGORIES = list(CATEGORY_EXAMPLES)
REVIEW_COLUMNS = ["label_en", "category", "exclude_posts"]


# ------------------------------------------------------------------ drafts
def _draft_english_label(phrases: list[str], idx: np.ndarray, docs: pd.DataFrame, analyze) -> str | None:
    """Best-ranked phrase (up to 2 words) used mainly in the concept's English comments."""
    candidates = {p for p in phrases if len(p.split()) <= 2}
    en, other = Counter(), Counter()
    sample = idx[:5000] if len(idx) > 5000 else idx
    for doc, lang in zip(docs["doc"].iloc[sample], docs["language_final"].iloc[sample]):
        found = candidates.intersection(analyze(doc))
        (en if lang == "ENGLISH" else other).update(found)
    return next((p for p in phrases if p in candidates and en[p] >= 2 and en[p] >= other[p]), None)


def _draft_categories(model, centres: np.ndarray) -> list[str]:
    sims = np.zeros((len(centres), len(CATEGORIES)))
    for j, cat in enumerate(CATEGORIES):
        ex = unit(model.encode(CATEGORY_EXAMPLES[cat], convert_to_numpy=True))
        sims[:, j] = (centres @ ex.T).max(axis=1)
    return [CATEGORIES[j] for j in sims.argmax(axis=1)]


def build_review_table(table: pd.DataFrame, docs: pd.DataFrame, topics: np.ndarray, get_model,
                       stop_words: set[str], concepts_id: str) -> pd.DataFrame:
    analyze = make_vectorizer(stop_words).build_analyzer()
    cats = _draft_categories(get_model(), np.stack(table["centre"].to_numpy()))
    content = dict(zip(docs["item_id"], docs["content"]))
    ctype = docs["content_type"].to_numpy()
    rows = []
    for r, cat in zip(table.itertuples(), cats):
        idx = np.where(topics == r.topic)[0]
        en_label = _draft_english_label(r.phrases, idx, docs, analyze)
        types = pd.Series(ctype[idx]).value_counts(normalize=True).head(3)
        rows.append({
            "topic": r.topic,
            "comments": r.size,
            "net": round(r.net, 2),
            "content_types": " · ".join(f"{k} {v:.0%}" for k, v in types.items()),
            "top_phrases": ", ".join(r.phrases),
            **{f"example_{k + 1}": mask_pii(content.get(i, "")) for k, i in enumerate(r.example_ids)},
            "draft_label": en_label or r.label_local,
            "draft_label_language": "english" if en_label else "original",
            "draft_category": HIDDEN if r.hidden else cat,
            "label_en": "",
            "category": "",
            "exclude_posts": "",
            "carried_from": "",
            "concepts_id": concepts_id,
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ file
def review_matches(path: Path, concepts_id: str) -> bool:
    if not path.exists():
        return False
    ids = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, usecols=["concepts_id"])
    return set(ids["concepts_id"].astype(str)) == {concepts_id}


def load_review(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype={"topic": int})


def carry_over(draft: pd.DataFrame, table: pd.DataFrame, previous: dict | None,
               old_review: pd.DataFrame | None) -> pd.DataFrame:
    """Fill label_en / category / exclude_posts of new concepts that match an old reviewed one."""
    if previous is None or old_review is None or old_review.empty:
        return draft
    reviewed = old_review[old_review["label_en"].astype(str).str.strip() != ""].set_index("topic")
    old = previous["table"]
    old = old[old["topic"].isin(reviewed.index)]
    if old.empty:
        return draft
    old_centres = np.stack(old["centre"].to_numpy())
    new_centres = np.stack(table.set_index("topic").loc[draft["topic"], "centre"].to_numpy())
    sims = new_centres @ old_centres.T
    best, best_sim = sims.argmax(axis=1), sims.max(axis=1)
    out = draft.copy()
    n = 0
    for i in np.where(best_sim >= CARRY_OVER_MIN_SIM)[0]:
        old_topic = int(old["topic"].iloc[best[i]])
        for col in REVIEW_COLUMNS:
            out.loc[out.index[i], col] = str(reviewed.at[old_topic, col]) if col in reviewed else ""
        out.loc[out.index[i], "carried_from"] = f"{old_topic} ({best_sim[i]:.2f})"
        n += 1
    print(f"   {n} of {len(out)} concepts matched an old reviewed concept; names carried over")
    return out


def create_review(draft: pd.DataFrame, path: Path) -> None:
    """Archive an existing review file, write the new draft."""
    if path.exists():
        archive_dir = path.parent / "archive"
        archive_dir.mkdir(exist_ok=True)
        target = archive_dir / f"concepts_review_{time.strftime('%Y%m%d-%H%M%S')}.csv"
        path.rename(target)
        print(f"   Previous review archived: archive/{target.name}")
    draft.to_csv(path, index=False, encoding="utf-8-sig")
    todo = int((draft["label_en"].astype(str).str.strip() == "").sum())
    print(f"   ✔ {path.name} created: {todo} concepts to review with Claude (task A)")


def final_concepts(review: pd.DataFrame) -> pd.DataFrame:
    out = review[["topic"]].copy()
    out["topic"] = out["topic"].astype(int)
    label = review["label_en"].astype(str).str.strip()
    cat = review["category"].astype(str).str.strip()
    out["label_en"] = np.where(label != "", label, review["draft_label"].astype(str))
    out["category"] = np.where(cat != "", cat, review["draft_category"].astype(str))
    out["reviewed"] = (label != "") | (cat != "")
    excl = review["exclude_posts"] if "exclude_posts" in review else pd.Series("", index=review.index)
    out["exclude_posts"] = excl.astype(str).str.strip().str.lower().isin(["yes", "y", "true", "1", "x"])
    unknown = sorted(set(out["category"]) - set(CATEGORIES) - {HIDDEN})
    if unknown:
        print(f"   WARNING: unknown categories in concepts_review.csv: {unknown} (treated as {NOT_OPERATIONAL})")
        out.loc[out["category"].isin(unknown), "category"] = NOT_OPERATIONAL
    # concepts with the same English name are one concept (often the same topic in two languages)
    out["group"] = out["label_en"].str.strip().str.lower()
    return out


# ------------------------------------------------------------------ exclude_posts
def apply_exclude_posts(topics: np.ndarray, close: np.ndarray, concepts: pd.DataFrame, table: pd.DataFrame,
                        emb: np.ndarray, docs: pd.DataFrame, min_sim: float):
    """For concepts marked exclude_posts: drop their posts and move each remaining comment, reply
    or DM to the nearest other concept (the posts held the group together, so the rest is
    usually about something else). Comments close to no concept are left out. The embeddings
    are brand-free, so comments addressing the brand by name are matched on their content."""
    excl = set(concepts.loc[concepts["exclude_posts"], "topic"].astype(int))
    topics, close = topics.copy(), close.copy()
    if not excl:
        return topics, close
    is_post = (docs["content_type"].astype(str).str.lower() == "post").to_numpy()
    others = table[~table["topic"].isin(excl)]
    centres, other_ids = np.stack(others["centre"].to_numpy()), others["topic"].to_numpy()
    names = dict(zip(concepts["topic"], concepts["label_en"]))
    for t in sorted(excl):
        idx = np.where(topics == t)[0]
        posts, rest = idx[is_post[idx]], idx[~is_post[idx]]
        topics[posts] = DROPPED
        moved = Counter()
        if len(rest):
            sims = unit(emb[rest]) @ centres.T
            best, best_sim = sims.argmax(axis=1), sims.max(axis=1)
            ok = best_sim >= min_sim
            topics[rest[ok]] = other_ids[best[ok]]
            close[rest[ok]] = best_sim[ok]
            topics[rest[~ok]] = DROPPED
            moved = Counter(names.get(int(x), str(x)) for x in other_ids[best[ok]])
        top = ", ".join(f"{k} {v}" for k, v in moved.most_common(4)) or "none"
        print(f"   exclude_posts · {names.get(t, t)}: {len(posts)} posts dropped, {sum(moved.values())} "
              f"comments moved ({top}), {len(rest) - sum(moved.values())} left out")
    return topics, close


def is_dropped(topics: np.ndarray) -> np.ndarray:
    return (topics == DROPPED) | (topics == UNASSIGNED)


# ------------------------------------------------------------------ concept_splits
SPLIT_COLUMNS = ["topic", "match", "label_en", "category"]


def load_splits(path: Path) -> pd.DataFrame | None:
    """_review/concept_splits.csv: optional rules that split a mixed concept by its text."""
    if not path.exists():
        return None
    s = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype=str)
    missing = set(SPLIT_COLUMNS) - set(s.columns)
    if missing:
        raise ValueError(f"concept_splits.csv is missing columns: {sorted(missing)}")
    s = s[s["topic"].str.strip() != ""].copy()
    for col in SPLIT_COLUMNS:
        s[col] = s[col].str.strip()
    s["topic"] = s["topic"].astype(int)
    for r in s.itertuples():
        re.compile(r.match)   # a broken pattern fails the run here, not halfway
        if r.category not in CATEGORIES:
            raise ValueError(f"concept_splits.csv: unknown category {r.category!r} for {r.label_en!r}")
    return s.reset_index(drop=True)


def apply_splits(topics: np.ndarray, concepts: pd.DataFrame, docs: pd.DataFrame, splits: pd.DataFrame | None):
    """Rule-based split of a concept that mixes chat with real issues (e.g. "Time & duration
    remarks": jokes about hours of massage next to orders that never arrived). Per row, the
    comments, replies and DMs of `topic` whose text matches `match` (regex, case-insensitive) move
    to their own concept `label_en` / `category`; posts never move. Rows run in file order and a
    comment moves once (first match wins); the rest stays in `topic`. A label equal to an existing
    concept's merges with it, like two review rows with the same name."""
    if splits is None or splits.empty:
        return topics, concepts
    topics = topics.copy()
    text = docs["content"].astype(str).to_numpy()
    is_post = (docs["content_type"].astype(str).str.lower() == "post").to_numpy()
    rows = []
    for k, r in enumerate(splits.itertuples()):
        new_id = SPLIT_BASE + k
        pat = re.compile(r.match, re.IGNORECASE)
        idx = np.where((topics == r.topic) & ~is_post)[0]
        hit = idx[[bool(pat.search(text[i])) for i in idx]] if len(idx) else idx
        topics[hit] = new_id
        rows.append({"topic": new_id, "label_en": r.label_en, "category": r.category, "reviewed": True,
                     "exclude_posts": False, "group": r.label_en.lower()})
        print(f"   concept_splits · topic {r.topic} -> {r.label_en} [{r.category}]: {len(hit)} comments moved")
    return topics, pd.concat([concepts, pd.DataFrame(rows)], ignore_index=True)
