"""
Concepts for the wordclouds layer: BERTopic on the full history, nearest-concept for new comments.

_model/concepts.pkl holds the concept table (phrases, centre vector, example ids, ...), the
assignment of every comment (by conversation_item_id) and a concepts_id. The concepts are
only learned again when there are none yet, the fit settings changed, or FORCE_REFIT_CONCEPTS.
Between refits, new comments join the concept whose centre is closest (min. similarity),
otherwise they stay unassigned (-1). The unassigned share per month is printed: if it rises,
a refit is worth it.
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.wordclouds.text import WORD_RE, make_vectorizer

UNASSIGNED = -1
NAME_CAP_SHARE = 0.9        # a word written with a capital this often is treated as a name
NAME_CONCEPT_SHARE = 0.6    # concept phrases look like names when this share of its words are names
TAG_CONCEPT_SHARE = 0.5     # concept hidden only when this share of its comments start with a name
                            # ("Rachel Smith we need this!"): 87% in real tagging concepts, 11-19% in
                            # place concepts ("¿Hay tienda en Sevilla?"), which are capitalised too


def unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def _capitalised_share(docs: list[str]) -> dict[str, float]:
    total, upper = Counter(), Counter()
    for doc in docs:
        for tok in WORD_RE.findall(doc):
            low = tok.lower()
            total[low] += 1
            if tok[0].isupper():
                upper[low] += 1
    return {w: upper[w] / n for w, n in total.items()}


def _is_tag_comment(doc: str, cap_share: dict[str, float]) -> bool:
    """Starts with a name-like word (a word almost always written with a capital in the corpus)."""
    m = WORD_RE.search(doc)
    return bool(m) and cap_share.get(m.group(0).lower(), 0.0) >= NAME_CAP_SHARE


def _is_names_concept(phrases: list[str], docs: list[str], cap_share: dict[str, float]) -> bool:
    """People tagging friends: the phrases look like names AND most comments start with a name."""
    words = [p for p in phrases[:10] if " " not in p]
    if not words or sum(cap_share.get(w, 0.0) >= NAME_CAP_SHARE for w in words) / len(words) < NAME_CONCEPT_SHARE:
        return False
    sample = docs[:2000]
    return sum(_is_tag_comment(d, cap_share) for d in sample) / max(len(sample), 1) >= TAG_CONCEPT_SHARE


def _fit(docs: pd.DataFrame, emb: np.ndarray, model, stop_words: set[str],
         settings: dict) -> tuple[np.ndarray, dict[int, list[str]]]:
    from bertopic import BERTopic
    from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
    from bertopic.vectorizers import ClassTfidfTransformer
    from hdbscan import HDBSCAN
    from umap import UMAP

    seed = settings["seed"]
    texts = docs["doc"].tolist()
    print(f"▶ Wordclouds: learning concepts from {len(texts):,} comments "
          f"(min. size {settings['min_concept_size']}, max. {settings['max_concepts']} concepts)...")
    vectorizer = make_vectorizer(stop_words, min_df=1)   # c-TF-IDF: min_df counts concepts, keep 1
    ctfidf = ClassTfidfTransformer(reduce_frequent_words=True)
    representation = [KeyBERTInspired(top_n_words=15, random_state=seed),
                      MaximalMarginalRelevance(diversity=0.3, top_n_words=15)]
    topic_model = BERTopic(
        embedding_model=model,
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed),
        hdbscan_model=HDBSCAN(min_cluster_size=settings["min_concept_size"], metric="euclidean",
                              cluster_selection_method="eom", prediction_data=True),
        vectorizer_model=vectorizer, ctfidf_model=ctfidf, representation_model=representation,
        nr_topics=settings["max_concepts"] + 1,   # +1: the unassigned group counts as a topic here
        top_n_words=15, verbose=True,
    )
    topics, _ = topic_model.fit_transform(texts, embeddings=emb)
    before = float(np.mean(np.array(topics) == UNASSIGNED))
    topics = topic_model.reduce_outliers(texts, topics, strategy="embeddings", embeddings=emb,
                                         threshold=settings["outlier_threshold"])
    topic_model.update_topics(texts, topics=topics, vectorizer_model=vectorizer,
                              ctfidf_model=ctfidf, representation_model=representation)
    topics = np.array(topics)
    print(f"   {len(set(topics) - {UNASSIGNED})} concepts; unassigned comments "
          f"{before:.0%} -> {np.mean(topics == UNASSIGNED):.0%} after outlier reduction")
    phrases = {int(t): [w for w, _ in (topic_model.get_topic(int(t)) or []) if w]
               for t in set(topics) - {UNASSIGNED}}
    return topics, phrases


def _concept_table(docs: pd.DataFrame, emb: np.ndarray, topics: np.ndarray, phrases: dict) -> pd.DataFrame:
    texts = docs["doc"].tolist()
    cap_share = _capitalised_share(texts)
    labels = docs["sentiment_active"].to_numpy()
    rows = []
    for t in sorted(phrases, key=lambda t: -int(np.sum(topics == t))):
        idx = np.where(topics == t)[0]
        centre = unit(emb[idx].mean(axis=0))
        sims = unit(emb[idx]) @ centre
        ph = phrases[t]
        rows.append({
            "topic": int(t),
            "label_local": next((p for p in ph if len(p.split()) <= 2), ph[0] if ph else f"concept {t}"),
            "hidden": _is_names_concept(ph, [texts[i] for i in idx[np.argsort(-sims)]], cap_share),
            "size": len(idx),
            "net": float(np.mean(labels[idx] == "POSITIVE") - np.mean(labels[idx] == "NEGATIVE")),
            "phrases": ph,
            "example_ids": docs["item_id"].iloc[idx[np.argsort(-sims)[:5]]].tolist(),
            "centre": centre,
        })
    return pd.DataFrame(rows)


def load_or_fit_concepts(docs: pd.DataFrame, emb: np.ndarray, get_model, stop_words: set[str],
                         settings: dict, model_dir: Path, force_refit: bool, min_assign_sim: float):
    """Returns (topics aligned with docs, concept table, concepts_id, refitted)."""
    path = model_dir / "concepts.pkl"
    saved = pd.read_pickle(path) if path.exists() else None
    refit = force_refit or saved is None or saved.get("settings") != settings
    if saved is not None and saved.get("settings") != settings and not force_refit:
        print("▶ Wordclouds: concept settings changed in config.py, learning the concepts again")

    if refit:
        if saved is not None:  # kept so reviewed names can be carried over to matching new concepts
            pd.to_pickle(saved, model_dir / "concepts_previous.pkl")
        topics, phrases = _fit(docs, emb, get_model(), stop_words, settings)
        table = _concept_table(docs, emb, topics, phrases)
        concepts_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{len(table)}"
        assign = pd.Series(topics, index=docs["item_id"].to_numpy())
    else:
        table, concepts_id = saved["table"], saved["concepts_id"]
        assign = saved["assign"]
        known = assign.reindex(docs["item_id"].to_numpy())
        new = np.where(known.isna().to_numpy())[0]
        topics = known.fillna(UNASSIGNED).astype(int).to_numpy()
        if len(new):
            centres = np.stack(table["centre"].to_numpy())
            sims = unit(emb[new]) @ centres.T
            best, best_sim = sims.argmax(axis=1), sims.max(axis=1)
            topics[new] = np.where(best_sim >= min_assign_sim, table["topic"].to_numpy()[best], UNASSIGNED)
            print(f"▶ Wordclouds: {len(new):,} new comments assigned to existing concepts "
                  f"({np.mean(topics[new] == UNASSIGNED):.0%} unassigned)")
        assign = pd.Series(topics, index=docs["item_id"].to_numpy())

    pd.to_pickle({"settings": settings, "concepts_id": concepts_id, "table": table, "assign": assign}, path)
    _print_drift(docs, topics)
    return topics, table, concepts_id, refit


def _print_drift(docs: pd.DataFrame, topics: np.ndarray) -> None:
    month = docs["date"].dt.strftime("%Y-%m")
    share = pd.Series(topics == UNASSIGNED).groupby(month.to_numpy()).mean().tail(6)
    print("   Unassigned share, last months: " + " · ".join(f"{m} {s:.0%}" for m, s in share.items()))


def closeness(emb: np.ndarray, topics: np.ndarray, table: pd.DataFrame) -> np.ndarray:
    """Similarity of each comment to the centre of its concept (0 if unassigned); orders examples."""
    centres = dict(zip(table["topic"], table["centre"]))
    out = np.zeros(len(topics), dtype=np.float32)
    u = unit(emb)
    for t, c in centres.items():
        idx = np.where(topics == t)[0]
        out[idx] = u[idx] @ c
    return out
