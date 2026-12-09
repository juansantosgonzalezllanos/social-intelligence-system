"""Word clouds: synthetic checks, no models, no real data (seconds).

Text cleaning and brand removal, PII masking, phrase building, example picking,
the review file (create, archive, carry-over, final names), exclude_posts
reassignment, period tables and changes, the story input, story.md parsing and
the story slide.
"""
import numpy as np
import pandas as pd
import pytest

from src.wordclouds.concepts import UNASSIGNED, unit
from src.wordclouds.review import (
    DROPPED, SPLIT_BASE, apply_exclude_posts, apply_splits, carry_over, create_review, final_concepts,
    load_review, review_matches,
)
from src.wordclouds.tables import add_changes, period_table, pick_examples, story_input
from src.wordclouds.text import clean_doc, embed_text, make_vectorizer, mask_pii

STOP = {"the", "of", "la", "el", "de", "out", "is", "my", "a"}


@pytest.fixture(autouse=True)
def retail_categories(monkeypatch):
    """These tests use the production (retail) categories, whatever WORDCLOUDS_CATEGORY_SET says."""
    from src.wordclouds import review
    retail = review.CATEGORY_SETS["retail"]
    monkeypatch.setattr(review, "CATEGORY_SET", retail)
    monkeypatch.setattr(review, "CATEGORY_EXAMPLES", retail["examples"])
    monkeypatch.setattr(review, "CATEGORIES", list(retail["examples"]))


def test_category_sets():
    from src.wordclouds.review import CATEGORY_SETS, CREATOR, NOT_OPERATIONAL
    for name, cs in CATEGORY_SETS.items():
        assert CREATOR in cs["examples"] and NOT_OPERATIONAL in cs["examples"], name
        assert all(len(v) >= 3 for v in cs["examples"].values()), name
        assert {"title", "about", "about_base"} <= set(cs), name
    assert "Online orders & delivery" in CATEGORY_SETS["retail"]["examples"]
    assert "Politics & government" in CATEGORY_SETS["sample"]["examples"]


def test_sample_set_slide_wording(tmp_path, monkeypatch):
    """With the sample set, the slide says 'comments on the shown topics', not 'about us'."""
    from pptx import Presentation
    from src.wordclouds import review
    from src.wordclouds.slide import build_story_slide
    monkeypatch.setattr(review, "CATEGORY_SET", review.CATEGORY_SETS["sample"])
    (tmp_path / "story.md").write_text(STORY.replace("# What customers say about us", "# What the conversation is about"),
                                       encoding="utf-8")
    pd.DataFrame({"scope": "GLOBAL", "label_en": ["Italian government", "Renewable energy"],
                  "category": ["Politics & government", "Environment & energy"], "comments": [300, 120],
                  "colour_class": ["negative", "positive"], "period_comments": 1000}
                 ).to_csv(tmp_path / "concepts.csv", index=False, encoding="utf-8-sig")
    period = pd.Series({"period_id": "2025", "period_label": "2025", "granularity": "yearly"})
    out = tmp_path / "s.pptx"
    build_story_slide(out, period, tmp_path / "story.md", tmp_path / "concepts.csv", 5, "2025-12-31")
    text = " ".join(sh.text_frame.text for sh in Presentation(str(out)).slides[0].shapes if sh.has_text_frame)
    assert "comments on the shown topics" in text and "comments about us" not in text, text


# ── Text ─────────────────────────────────────────────────────────────────────
def test_clean_and_brand():
    d = clean_doc("Adorooooo la tienda #fyp @jsginces https://x.co/a")
    assert d == "Adoro la tienda", d
    assert embed_text("JSG Inc la cucina non si trova") == "la cucina non si trova"
    assert embed_text("JSG Inc") == "JSG Inc"   # nothing else left -> keep


def test_mask():
    m = mask_pii("pedido 1272230B, ana.lopez@gmail.com, +34 612 345 678, https://x.co @jsginces")
    assert "[number]" in m and "[email]" in m and "[phone]" in m and "[link]" in m and "@user" in m, m
    assert "1272230B" not in m and "gmail" not in m


def test_phrases():
    grams = make_vectorizer(STOP).build_analyzer()("my order is out of stock again jajaja jsgincuk")
    assert "order" in grams and "stock again" in grams
    assert not any(g.startswith(("out", "is ")) or g.endswith(" of") for g in grams), grams
    assert not any("jajaja" in g or "jsginc" in g for g in grams), grams


def test_pick_examples():
    raw = np.array(["Promo post!", "Order never arrived", "order never  arrived", "Still waiting", "Another post"])
    is_post = np.array([True, False, False, False, True])
    close = np.array([0.99, 0.5, 0.5, 0.4, 0.98])
    picked = [raw[i] for i in pick_examples(np.arange(5), 3, close, is_post, raw)]
    assert picked == ["Order never arrived", "Still waiting", "Promo post!"], picked


def test_names_vs_places():
    from src.wordclouds.concepts import _capitalised_share, _is_names_concept
    tags = ["Rachel Smith look", "Emily Jones this one", "Kate Brown we need it", "Rachel Smith haha"] * 5
    places = ["Hay tienda en Sevilla?", "La tienda de Madrid tiene stock?", "Abrís en Valencia pronto?",
              "Is the store in Liverpool open"] * 5
    # capital share is a corpus statistic: ordinary words also appear lower-case in other comments
    everyday = ["no hay stock hoy", "cuando abrís la tienda", "it is open now", "la tienda está cerrada"] * 5
    cap = _capitalised_share(tags + places + everyday)
    assert _is_names_concept(["rachel", "emily", "kate", "smith", "jones"], tags, cap)
    assert not _is_names_concept(["sevilla", "madrid", "valencia", "liverpool"], places, cap)


# ── Review ───────────────────────────────────────────────────────────────────
def _draft(concepts_id, topics=(0, 1, 2)):
    return pd.DataFrame({
        "topic": list(topics), "draft_label": ["christmas decor", "order number", "precios"][:len(topics)],
        "draft_category": ["Product range & design", "Online orders & delivery", "Price & promotions"][:len(topics)],
        "label_en": "", "category": "", "exclude_posts": "", "carried_from": "", "concepts_id": concepts_id,
    })


def test_review_file(tmp_path):
    path = tmp_path / "concepts_review.csv"
    create_review(_draft("A"), path)
    assert review_matches(path, "A") and not review_matches(path, "B")
    r = load_review(path)
    r.loc[1, "label_en"], r.loc[2, "category"] = "Late online deliveries", "Pricing"
    r.to_csv(path, index=False, encoding="utf-8-sig")
    c = final_concepts(load_review(path))
    assert c.loc[1, "label_en"] == "Late online deliveries" and bool(c.loc[1, "reviewed"])
    assert c.loc[0, "label_en"] == "christmas decor" and not bool(c.loc[0, "reviewed"])
    assert c.loc[2, "category"] == "Not operational"            # unknown category
    create_review(_draft("B"), path)                             # refit: old file archived
    assert review_matches(path, "B") and len(list((tmp_path / "archive").glob("*.csv"))) == 1


def test_carry_over():
    rng = np.random.default_rng(0)
    old_c = unit(rng.normal(size=(2, 8)))
    previous = {"table": pd.DataFrame({"topic": [10, 11], "centre": list(old_c)})}
    old_review = _draft("A", (10, 11))
    old_review.loc[0, ["label_en", "category"]] = ["Christmas decorations", "Product range & design"]
    new_c = unit(np.vstack([old_c[0] + 0.01, rng.normal(size=8)]))   # 0 matches old 10; 1 is new
    table = pd.DataFrame({"topic": [0, 1], "centre": list(new_c)})
    out = carry_over(_draft("B", (0, 1)), table, previous, old_review)
    assert out.loc[0, "label_en"] == "Christmas decorations" and out.loc[0, "carried_from"].startswith("10")
    assert out.loc[1, "label_en"] == ""


def test_exclude_posts():
    c = unit(np.eye(4)[:3])
    table = pd.DataFrame({"topic": [0, 1, 2], "centre": list(c)})
    concepts = pd.DataFrame({"topic": [0, 1, 2], "label_en": ["Store openings", "Stock", "Delivery"],
                             "exclude_posts": [True, False, False]})
    docs = pd.DataFrame({"content_type": ["Post", "Comment", "DM", "Comment"]})
    emb = np.array([[1, 0, 0, 0], [0.1, 1, 0, 0], [0.1, 0, 1, 0], [0.1, 0, 0, 1]], dtype=float)
    topics, _ = apply_exclude_posts(np.array([0, 0, 0, 0]), np.zeros(4), concepts, table, emb, docs, 0.5)
    assert topics.tolist() == [DROPPED, 1, 2, DROPPED], topics   # post dropped, moved, moved, left out


def test_splits():
    concepts = pd.DataFrame({"topic": [0, 1], "label_en": ["Time remarks", "Late or missing orders"],
                             "category": ["Not operational", "Online orders & delivery"],
                             "reviewed": [True, True], "exclude_posts": [False, False],
                             "group": ["time remarks", "late or missing orders"]})
    docs = pd.DataFrame({"content_type": ["Comment", "DM", "Post", "Comment", "Comment"],
                         "content": ["10 hours of massage", "my ORDER is late", "sold out order post",
                                     "sold out, restock?", "order sold out"]})
    splits = pd.DataFrame({"topic": [0, 0], "match": [r"\border", "sold out|restock"],
                           "label_en": ["Late or missing orders", "Restock waiting times"],
                           "category": ["Online orders & delivery", "Stock & availability"]})
    topics, out = apply_splits(np.zeros(5, dtype=int), concepts, docs, splits)
    assert topics.tolist() == [0, SPLIT_BASE, 0, SPLIT_BASE + 1, SPLIT_BASE], topics   # post stays, first rule wins
    assert out.loc[out["topic"] == SPLIT_BASE, "group"].item() == "late or missing orders"   # same name merges
    assert apply_splits(topics, concepts, docs, None)[1] is concepts


# ── Tables ───────────────────────────────────────────────────────────────────
def test_period_table_and_story():
    docs = pd.DataFrame({
        "sentiment_active": ["NEGATIVE", "NEGATIVE", "POSITIVE", "POSITIVE", "NEUTRAL", "NEGATIVE"],
        "content_type": ["DM", "Comment", "Post", "Comment", "Comment", "Comment"],
        "country": ["SPAIN"] * 6,
        "content": ["Mi pedido no ha llegado", "Order 1272230B never arrived", "my haul",
                    "love these mugs", "hi", "blah"],
    })
    concepts = pd.DataFrame({"topic": [0, 1, 2], "label_en": ["Late deliveries", "Creator hauls", "Chat"],
                             "category": ["Online orders & delivery", "Creator content", "Not operational"],
                             "group": ["late deliveries", "creator hauls", "chat"]})
    topics = np.array([0, 0, 1, 1, 2, UNASSIGNED])
    t = period_table(docs, topics, np.linspace(1, 0, 6), concepts, np.arange(6))
    assert t["comments"].sum() == 5 and "[number]" in t.loc[t["label_en"] == "Late deliveries", "negative_examples"].iloc[0]
    from src.wordclouds.tables import about_us
    assert about_us(t) == (2, 2)   # about us = operational only; creator content counted apart
    prev = pd.DataFrame({"label_en": ["Late deliveries", "Creator hauls"], "comments": [1, 4]})
    t = add_changes(t, prev, None)
    assert t.loc[t["label_en"] == "Late deliveries", "change_vs_prev"].iloc[0] == 1.0
    assert t["change_vs_ly"].isna().all()
    s = story_input({"period_label": "Oct 2025", "prev_period_id": "2025-09", "ly_period_id": "2024-10"}, t, 6, True)
    assert "### Late deliveries [Online orders & delivery]" in s
    assert "## Creator content" in s and "Creator hauls" in s.split("## Creator content")[1]
    assert "1272230B" not in s


# ── Story slide ──────────────────────────────────────────────────────────────
STORY = """# What customers say about us · Oct 2025

### What’s going well
- **Halloween products** are loved: "a goldmine".

### What's going badly
- **Late deliveries**: orders not arrived
  after two weeks.

### The wider conversation
- 45% of comments are about us, mostly Halloween and deliveries.
"""


def test_parse_story():
    from src.wordclouds.slide import parse_story
    title, sections = parse_story(STORY)
    assert title == "What customers say about us · Oct 2025"
    assert sections["What's going well"] == ['**Halloween products** are loved: "a goldmine".']
    assert sections["What's going badly"] == ["**Late deliveries**: orders not arrived after two weeks."]


def test_story_slide(tmp_path):
    from pptx import Presentation
    from src.wordclouds.slide import build_story_slide
    folder = tmp_path / "2025-10"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "story.md").write_text(STORY, encoding="utf-8")
    pd.DataFrame({"scope": "GLOBAL", "label_en": ["Halloween products", "Late deliveries", "Chat"],
                  "category": ["Product range & design", "Online orders & delivery", "Not operational"],
                  "comments": [300, 120, 500], "colour_class": ["positive", "negative", "neutral"]}
                 ).to_csv(folder / "concepts.csv", index=False, encoding="utf-8-sig")
    period = pd.Series({"period_id": "2025-10", "period_label": "Oct 2025", "granularity": "monthly"})
    out = folder / "SIS_2025-10_story.pptx"
    build_story_slide(out, period, folder / "story.md", folder / "concepts.csv", 5, "2025-10-31")
    prs = Presentation(str(out))
    assert len(prs.slides) == 1
    text = " ".join(sh.text_frame.text for sh in prs.slides[0].shapes if sh.has_text_frame)
    assert "Late deliveries" in text and "What's going badly" in text and "2 concepts" in text, text
