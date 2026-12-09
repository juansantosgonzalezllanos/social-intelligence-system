"""
SIS wordclouds runner.

Groups the external comments into concepts (BERTopic, multilingual embeddings), lets them be
named and categorised in a Claude session, and writes per reporting period:

    <wordclouds_root>/
      _model/     comment store, embedding cache, concepts (+ previous set after a refit)
      _review/    concepts_review.csv (LLM task A), concept_splits.csv (optional), archive/,
                  llm_instructions.md
      _history/   concept_periods.csv, concepts_catalogue.csv, stories_todo.md, run_manifest.json
      <year>/<granularity>/<period_id>/      same periods and folders as data/reporting
                  wordcloud_<SCOPE>.png      operational concepts, size = comments, colour = net sentiment
                  concepts.csv               numbers and masked examples behind the clouds (all scopes)
                  story_input.md             input for story.md (LLM task B, GLOBAL)
                  story.md                   written with Claude; never touched here
                  SIS_<period_id>_story.pptx one slide: cloud + story (once story.md exists)

Only completed periods are written (the newest day in the data is treated as partial).
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.reporting.periods import build_period_calendar, validate_granularities
from src.wordclouds.concepts import closeness, load_or_fit_concepts
from src.wordclouds.embeddings import EMBEDDING_MODEL, build_docs, load_embedding_model, sync_embeddings
from src.wordclouds.render import render_wordcloud
from src.wordclouds.slide import build_story_slide
from src.wordclouds import review as review_mod
from src.wordclouds.review import (
    DROPPED, HIDDEN, NOT_OPERATIONAL, apply_exclude_posts, apply_splits, build_review_table, carry_over,
    create_review, final_concepts, load_review, load_splits, review_matches,
)
from src.wordclouds.tables import about_us, add_changes, period_table, story_input
from src.wordclouds.text import load_stopwords

LLM_INSTRUCTIONS = Path(__file__).with_name("llm_instructions.md")
GLOBAL = "GLOBAL"
SEED = 42


def _load_docs(df: pd.DataFrame | None, processed_pkl: Path, docs_path: Path, stop_words: set[str],
               include_posts: bool, min_tokens: int) -> pd.DataFrame:
    """Comment store: built from the dataset when the pipeline loaded it, otherwise reused, unless
    processed.pkl is newer (then processed.pkl is read to bring the store up to date)."""
    if df is None and docs_path.exists() and (
            not processed_pkl.exists() or docs_path.stat().st_mtime >= processed_pkl.stat().st_mtime):
        print("▶ Wordclouds: using the saved comment store (_model/docs.pkl)")
        return pd.read_pickle(docs_path)
    if df is None:
        print(f"▶ Wordclouds: reading {processed_pkl.name} (newer than the comment store)...")
        df = pd.read_pickle(processed_pkl)
    print("▶ Wordclouds: building the comment store...")
    docs = build_docs(df, stop_words, include_posts, min_tokens)
    docs.to_pickle(docs_path)
    return docs


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.4f", date_format="%Y-%m-%d")


def run_wordclouds(
    *,
    df: pd.DataFrame | None,
    processed_pkl: Path,
    wordclouds_root: Path,
    granularities: list[str] | tuple[str, ...] = ("monthly", "bimonthly", "quarterly", "tertial", "halfyearly",
                                                  "yearly"),
    start_year: int = 2023,
    scopes: list[str] | tuple[str, ...] = (GLOBAL,),
    story_scopes: list[str] | tuple[str, ...] = (GLOBAL,),
    include_posts: bool = True,
    min_tokens: int = 3,
    min_concept_size: int = 100,
    max_concepts: int = 40,
    outlier_threshold: float = 0.5,
    assign_min_sim: float = 0.5,
    min_period_comments: int = 5,
    max_per_cloud: int = 40,
    rebuild: str = "new",
    force_refit: bool = False,
    build_ppt: bool = True,
) -> dict:
    t0 = time.time()
    grans = validate_granularities(granularities)
    if rebuild not in ("new", "all"):
        raise ValueError("WORDCLOUDS_REBUILD must be 'new' or 'all'")
    root = Path(wordclouds_root)
    model_dir, review_dir, history_dir = root / "_model", root / "_review", root / "_history"
    for d in (model_dir, review_dir, history_dir):
        d.mkdir(parents=True, exist_ok=True)
    review_path = review_dir / "concepts_review.csv"
    if LLM_INSTRUCTIONS.exists():
        shutil.copyfile(LLM_INSTRUCTIONS, review_dir / LLM_INSTRUCTIONS.name)

    _model = {}

    def get_model():
        if "m" not in _model:
            _model["m"] = load_embedding_model()
        return _model["m"]

    # ---------------------------------------------------------- comments, embeddings, concepts
    stop_words = load_stopwords()
    docs = _load_docs(df, Path(processed_pkl), model_dir / "docs.pkl", stop_words, include_posts, min_tokens)
    emb = sync_embeddings(docs, get_model, model_dir)
    settings = {"min_concept_size": min_concept_size, "max_concepts": max_concepts,
                "outlier_threshold": outlier_threshold, "include_posts": include_posts,
                "min_tokens": min_tokens, "model": EMBEDDING_MODEL, "seed": SEED}
    topics, table, concepts_id, refit = load_or_fit_concepts(
        docs, emb, get_model, stop_words, settings, model_dir, force_refit, assign_min_sim)

    # ---------------------------------------------------------- review (LLM task A)
    if review_matches(review_path, concepts_id):
        review = load_review(review_path)
    else:
        print("▶ Wordclouds: drafting English names and categories (local)...")
        draft = build_review_table(table, docs, topics, get_model, stop_words, concepts_id)
        prev_path = model_dir / "concepts_previous.pkl"
        previous = pd.read_pickle(prev_path) if prev_path.exists() else None
        old_review = load_review(review_path) if review_path.exists() else None
        create_review(carry_over(draft, table, previous, old_review), review_path)
        review = load_review(review_path)
    concepts = final_concepts(review)
    reviewed = bool(concepts.loc[concepts["category"] != HIDDEN, "reviewed"].all())
    counts = concepts["category"].value_counts()
    print(f"   {len(concepts)} concepts: {int(counts.drop([NOT_OPERATIONAL, HIDDEN], errors='ignore').sum())} "
          f"shown, {int(counts.get(NOT_OPERATIONAL, 0))} not operational, {int(counts.get(HIDDEN, 0))} hidden; "
          + ("reviewed" if reviewed else "DRAFT names: review _review/concepts_review.csv with Claude (task A)"))

    close = closeness(emb, topics, table)
    topics, close = apply_exclude_posts(topics, close, concepts, table, emb, docs, assign_min_sim)
    splits_path = review_dir / "concept_splits.csv"
    topics, concepts = apply_splits(topics, concepts, docs, load_splits(splits_path))

    # ---------------------------------------------------------- periods
    last_complete = docs["date"].max().normalize() - pd.Timedelta(days=1)
    calendar = build_period_calendar(grans, int(docs["date"].min().year), last_complete)
    calendar["in_scope"] = calendar["year"] >= start_year
    dates = docs["date"].to_numpy()
    kept = topics != DROPPED
    country = docs["country"].to_numpy()
    review_mtime = max(p.stat().st_mtime for p in (review_path, splits_path) if p.exists())

    tables: dict[tuple[str, str, str], pd.DataFrame] = {}
    history, written, kept_periods = [], 0, 0
    for _, period in calendar.iterrows():
        gran, pid = period["granularity"], period["period_id"]
        in_dates = (dates >= np.datetime64(period["start"])) & \
                   (dates < np.datetime64(period["end"] + pd.Timedelta(days=1)))
        folder = root / period["folder"]
        csv_path = folder / "concepts.csv"
        # concepts.csv marks a built period (a cloud can be missing on purpose: no data in that scope)
        build = period["in_scope"] and (
            rebuild == "all" or refit or not csv_path.exists() or csv_path.stat().st_mtime < review_mtime)
        if build:
            folder.mkdir(parents=True, exist_ok=True)
        scope_tables = []
        for scope in scopes:
            in_period = np.where(in_dates & kept & ((country == scope) if scope != GLOBAL else True))[0]
            tbl = period_table(docs, topics, close, concepts, in_period)
            tbl = add_changes(tbl, tables.get((scope, gran, period["prev_period_id"])),
                              tables.get((scope, gran, period["ly_period_id"])))
            tables[(scope, gran, pid)] = tbl
            if not period["in_scope"]:
                continue
            if len(tbl):
                history.append(tbl.drop(columns=[c for c in tbl.columns if "example" in c])
                               .assign(scope=scope, granularity=gran, period_id=pid, period_comments=len(in_period)))
            if not build:
                continue
            items = tbl[~tbl["category"].isin([NOT_OPERATIONAL, HIDDEN])
                        & (tbl["comments"] >= min_period_comments)]
            n_oper, n_creator = about_us(tbl)   # same base as the story
            if len(items):
                where = "Global" if scope == GLOBAL else scope
                shown = items.head(max_per_cloud)   # biggest concepts of the period
                render_wordcloud(
                    shown,
                    f"{review_mod.CATEGORY_SET['title']} · {period['period_label']}"
                    + ("" if scope == GLOBAL else f" · {scope}") + ("" if reviewed else " (draft names)"),
                    f"{where} · {n_oper:,} {review_mod.CATEGORY_SET['about']} ({n_oper / max(len(in_period), 1):.0%} of "
                    f"{len(in_period):,} external) · creator content shown as context, not counted "
                    f"({n_creator:,}) · {len(shown)} of {len(items)} concepts shown",
                    folder / f"wordcloud_{scope}.png")
            if scope in story_scopes and len(items):   # no story without operational concepts
                si_path, text = folder / "story_input.md", story_input(period, tbl, len(in_period), reviewed)
                # rewritten only when its content changes, so stories_todo.md does not flag stories for nothing
                if not si_path.exists() or si_path.read_text(encoding="utf-8") != text:
                    si_path.write_text(text, encoding="utf-8")
            scope_tables.append(tbl.assign(scope=scope, period_comments=len(in_period)))
        if build:
            _write_csv(pd.concat(scope_tables, ignore_index=True), csv_path)
            written += 1
        elif period["in_scope"]:
            kept_periods += 1

    # ---------------------------------------------------------- history
    hist = pd.concat(history, ignore_index=True) if history else pd.DataFrame()
    if not hist.empty:
        front = ["scope", "granularity", "period_id", "period_comments"]
        _write_csv(hist[front + [c for c in hist.columns if c not in front]], history_dir / "concept_periods.csv")
    catalogue = concepts.merge(
        review.drop(columns=["label_en", "category", "exclude_posts"]), on="topic", how="left")
    _write_csv(catalogue.drop(columns=["group"]), history_dir / "concepts_catalogue.csv")

    todo = []
    # story one-pagers: built once story.md exists, rebuilt when the story or the period's numbers change
    slides_written = 0
    if build_ppt:
        for _, period in calendar[calendar["in_scope"]].iterrows():
            folder = root / period["folder"]
            st, cc = folder / "story.md", folder / "concepts.csv"
            deck = folder / f"SIS_{period['period_id']}_story.pptx"
            if not (st.exists() and cc.exists()):
                continue
            if deck.exists() and deck.stat().st_mtime >= max(st.stat().st_mtime, cc.stat().st_mtime):
                continue
            build_story_slide(deck, period, st, cc, min_period_comments, str(last_complete.date()), max_per_cloud)
            slides_written += 1

    newest_first = calendar[calendar["in_scope"]].sort_values(["end", "start"], ascending=[False, True])
    for _, period in newest_first.iterrows():
        folder = root / period["folder"]
        si, st = folder / "story_input.md", folder / "story.md"
        if si.exists() and (not st.exists() or st.stat().st_mtime < si.stat().st_mtime):
            todo.append(f"- [ ] {period['folder']}  ({period['period_label']})"
                        + ("  · story_input changed since story.md was written" if st.exists() else ""))
    (history_dir / "stories_todo.md").write_text(
        "# Stories to write (LLM task B), newest first\n\n" + ("\n".join(todo) or "Nothing to do.") + "\n",
        encoding="utf-8")

    manifest = {
        "finished_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - t0, 1),
        "comments": int(len(docs)),
        "data_until": str(docs["date"].max()),
        "last_complete_day": str(last_complete.date()),
        "concepts_id": concepts_id,
        "concepts_refitted": bool(refit),
        "concepts": int(len(concepts)),
        "reviewed": reviewed,
        "settings": {**settings, "granularities": grans, "start_year": start_year, "scopes": list(scopes),
                     "story_scopes": list(story_scopes), "assign_min_sim": assign_min_sim,
                     "min_period_comments": min_period_comments, "max_per_cloud": max_per_cloud,
                     "rebuild": rebuild},
        "periods_written": written,
        "periods_kept": kept_periods,
        "stories_todo": len(todo),
        "story_slides_written": slides_written,
    }
    (history_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"✔ Wordclouds done in {manifest['runtime_seconds']} s: {written} periods written, "
          f"{kept_periods} kept, {slides_written} story slides built, "
          f"{len(todo)} stories to write (_history/stories_todo.md).")
    print(f"  Output: {root}")
    return manifest
