"""
Comment store and incremental embedding cache for the wordclouds layer.

_model/docs.pkl        the external comments used here (one row per conversation_item_id),
                       with the cleaned text; lets "report" runs work without processed.pkl
_model/embeddings.npy  + embedding_ids.npy: one vector per conversation_item_id. Each comment
                       is embedded once; later runs only embed new comments.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.wordclouds.text import clean_doc, content_word_count, embed_text

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

DOC_COLUMNS = [
    "item_id", "date", "country", "network", "content_type", "language_final",
    "sentiment_active", "content", "doc",
]


def build_docs(df: pd.DataFrame, stop_words: set[str], include_posts: bool, min_tokens: int) -> pd.DataFrame:
    """External comments with enough content words, cleaned. Dates are UTC without timezone,
    like the reporting calendar."""
    ext = df[~df["is_brand"]]
    if not include_posts:
        ext = ext[ext["content_type"].astype(str).str.lower() != "post"]
    doc = ext["content"].fillna("").astype(str).map(clean_doc)
    keep = doc.map(lambda s: content_word_count(s, stop_words)) >= min_tokens
    out = pd.DataFrame({
        "item_id": ext["conversation_item_id"].astype(str),
        "date": pd.to_datetime(ext["date"], utc=True).dt.tz_localize(None),
        "country": ext["country"].astype(str),
        "network": ext["network"].astype(str),
        "content_type": ext["content_type"].astype(str),
        "language_final": ext["language_final"].astype(str),
        "sentiment_active": ext["sentiment_active"].astype(str),
        "content": ext["content"].fillna("").astype(str),
        "doc": doc,
    })[keep.to_numpy()]
    out = out.drop_duplicates("item_id", keep="last").sort_values("date").reset_index(drop=True)
    print(f"   {len(out):,} of {len(ext):,} external comments kept ({min_tokens}+ content words"
          f"{'' if include_posts else ', posts excluded'})")
    return out[DOC_COLUMNS]


def load_embedding_model():
    from sentence_transformers import SentenceTransformer
    token = (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
             or os.getenv("HUGGING_FACE_HUB_TOKEN"))
    print(f"▶ Wordclouds: loading embedding model {EMBEDDING_MODEL} ...")
    return SentenceTransformer(EMBEDDING_MODEL, token=token)


def sync_embeddings(docs: pd.DataFrame, get_model, model_dir: Path) -> np.ndarray:
    """Embeddings aligned with docs. Only comments not in the cache are embedded (the model is
    only loaded then); vectors of comments that are no longer in docs are dropped from the cache."""
    ids_path, emb_path = model_dir / "embedding_ids.npy", model_dir / "embeddings.npy"
    ids = docs["item_id"].to_numpy(dtype=str)
    if ids_path.exists() and emb_path.exists():
        old_ids = np.load(ids_path, allow_pickle=False)
        old_emb = np.load(emb_path)
    else:
        old_ids, old_emb = np.array([], dtype=str), np.zeros((0, 384), dtype=np.float32)
    pos = pd.Series(np.arange(len(old_ids)), index=old_ids)
    pos = pos[~pos.index.duplicated(keep="last")]
    found = pos.reindex(ids)
    missing = np.where(found.isna().to_numpy())[0]

    emb = np.zeros((len(ids), old_emb.shape[1] if len(old_emb) else 384), dtype=np.float32)
    have = np.where(found.notna().to_numpy())[0]
    if len(have):
        emb[have] = old_emb[found.iloc[have].astype(int).to_numpy()]
    if len(missing):
        print(f"▶ Wordclouds: embedding {len(missing):,} new comments "
              f"({len(have):,} cached){' - first run, this takes a while on CPU' if not len(have) else ''}...")
        texts = [embed_text(d) for d in docs["doc"].iloc[missing]]
        emb[missing] = get_model().encode(texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
    else:
        print(f"▶ Wordclouds: all {len(ids):,} embeddings cached")
    np.save(ids_path, ids)
    np.save(emb_path, emb)
    return emb
