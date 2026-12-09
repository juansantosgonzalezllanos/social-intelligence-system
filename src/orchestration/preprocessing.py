"""
Preprocessing orchestration.

This module owns the order of preprocessing calls while keeping the reusable
transformation functions in ``src.core.preprocessing`` and sentiment routing in
``src.core.sentiment``.

Incremental mode
----------------
When a preprocessing watermark exists and the processed master pkl is present,
the pipeline runs only on new rows and appends them to the master. Two cases:

* No channel changes: only rows newer than the watermark are processed.
* New channels detected: full history is processed for the new channels;
  existing channels are still handled incrementally from the watermark date.

New rows are appended to the master and deduplicated on ``conversation_item_id``
(one per message; ``conversation_id`` is the thread id and must not be used).
This keeps daily/weekly runs fast regardless of how large the archive grows.

Force a full reprocess by setting FORCE_FULL_PREPROCESSING = True in config.py
(e.g. after upgrading a sentiment model).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.core.preprocessing import (
    activate_language_source,
    apply_text_processing,
    assert_loaded_language_source_compatible,
    consolidate_language,
    derive_country,
    derive_structural_features,
    filter_channels,
    filter_language_by_country,
    filter_moderated_content,
    filter_networks,
    finalize_dataset,
    flag_brand_authors,
    load_raw_data,
    normalize_column_names,
    parse_dates,
    save_processed_data,
    select_and_rename_columns,
)
from src.core.sentiment import apply_sentiment_analysis

_WATERMARK_FILENAME = "preprocessing_watermark.json"


# ------------------------------------------------------------------
# Watermark helpers
# ------------------------------------------------------------------

def read_preprocessing_watermark(processed_dir: Path) -> tuple[datetime | None, list[str]]:
    """Return (last_processed_date, stored_channels). Both empty if no watermark exists."""
    path = processed_dir / _WATERMARK_FILENAME
    if not path.exists():
        return None, []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    ts = data.get("last_processed_date")
    stored_channels: list[str] = data.get("channels", [])
    if not ts:
        return None, stored_channels
    parsed = datetime.fromisoformat(ts)
    date = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    return date, stored_channels


def save_preprocessing_watermark(
    processed_dir: Path, max_date: pd.Timestamp, channels: list[str]
) -> None:
    """Persist the max processed date and active channel list for the next run."""
    ts = pd.Timestamp(max_date)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    payload = {
        "last_processed_date": ts.isoformat(),
        "channels": channels,
        "updated_at": datetime.now(tz=timezone.utc).isoformat(),
    }
    path = processed_dir / _WATERMARK_FILENAME
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Preprocessing watermark saved: {ts.date()} | channels: {len(channels)}")


# ------------------------------------------------------------------
# Shared pipeline steps (used by both full and incremental paths)
# ------------------------------------------------------------------

def _run_pipeline_steps(
    df: pd.DataFrame,
    *,
    allowed_channels: list[str],
    allowed_networks: list[str],
    use_our_language: bool,
    use_our_sentiment: bool,
) -> pd.DataFrame:
    """
    Run all preprocessing steps from filter_moderated_content onward.
    Input df must already have normalized + renamed columns.
    """
    df = filter_moderated_content(df)
    df = filter_channels(df, allowed_channels)
    df = filter_networks(df, allowed_networks)
    df = flag_brand_authors(df)
    df = consolidate_language(df)
    df = derive_country(df)
    df = parse_dates(df)
    valid_dates = df["date"].notna().sum()
    print(f"   Parsed dates: {valid_dates}/{len(df)}")
    if valid_dates == 0:
        raise ValueError(
            "All parsed dates are NaT. Check raw export date format in parse_dates()."
        )
    df = derive_structural_features(df)
    df = apply_text_processing(df)
    df = activate_language_source(df, use_our_language=use_our_language)
    df = filter_language_by_country(df, language_column="language_active")
    df = apply_sentiment_analysis(df, language_column="language_active")

    if use_our_sentiment:
        df["sentiment_active"] = df["sentiment_label"]
    else:
        df["sentiment_active"] = df["sentiment_brandwatch"]

    return finalize_dataset(df)


# ------------------------------------------------------------------
# Main entry point
# ------------------------------------------------------------------

def prepare_dataset(
    *,
    input_file: Path,
    processed_pkl: Path,
    processed_output_base: Path,
    run_preprocessing: bool,
    allowed_channels: list[str],
    allowed_networks: list[str],
    use_our_language: bool,
    use_our_sentiment: bool,
    force_full_preprocessing: bool = False,
) -> pd.DataFrame:
    """
    Load an existing processed dataset or rebuild it from the raw export.

    Modes
    -----
    Skip (run_preprocessing=False)
        Load processed_pkl directly. Fast: skips all model inference.

    Full (run_preprocessing=True, no watermark or force_full_preprocessing=True)
        Process the entire raw input from scratch. Use for the first historical
        run or after a model upgrade.

    Incremental (run_preprocessing=True, watermark exists, pkl exists)
        Load raw input, build the processing scope based on what changed:
        new channels → full history; existing channels → rows newer than
        the watermark. Run the pipeline, append + dedup on conversation_item_id,
        update the watermark with the current channel list.
    """
    if not run_preprocessing:
        # ── SKIP ──────────────────────────────────────────────────────
        print("▶ Loading processed dataset...")
        if not processed_pkl.exists():
            raise FileNotFoundError(
                f"\nProcessed file not found at:\n{processed_pkl}\n\n"
                "Run preprocessing first or check the processed folder."
            )
        df = pd.read_pickle(processed_pkl)
        print(f"   Rows: {df.shape[0]}")
        print(f"   Columns: {df.shape[1]}")
        assert_loaded_language_source_compatible(df, use_our_language=use_our_language)
        return activate_language_source(df, use_our_language=use_our_language)

    processed_dir = processed_pkl.parent
    watermark, stored_channels = read_preprocessing_watermark(processed_dir)

    # Detect channels added since the last run.
    # If the watermark has no channels recorded (old format), treat as no change
    # so existing watermarks continue to work as normal incremental runs.
    effective_stored = stored_channels if stored_channels else allowed_channels
    new_channels = sorted(set(allowed_channels) - set(effective_stored))

    incremental = (
        watermark is not None
        and not force_full_preprocessing
        and processed_pkl.exists()
    )

    if incremental:
        # ── INCREMENTAL ───────────────────────────────────────────────
        print(f"▶ Incremental preprocessing from {pd.Timestamp(watermark).date()}...")
        if new_channels:
            print(f"   New channels detected: {new_channels}")
            print("   Processing full history for new channels + incremental for existing channels...")

        df_raw = load_raw_data(input_file)
        df_raw = normalize_column_names(df_raw)
        df_raw = select_and_rename_columns(df_raw)

        raw_dates = pd.to_datetime(df_raw["date_created_utc"], utc=True, errors="coerce")
        cutoff = pd.Timestamp(watermark)
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize("UTC")
        else:
            cutoff = cutoff.tz_convert("UTC")

        if new_channels:
            existing_channels = [c for c in allowed_channels if c not in new_channels]
            # New channels: all history regardless of date
            df_new_ch = df_raw[df_raw["channel_name"].isin(new_channels)].copy()
            # Existing channels: only rows newer than watermark
            df_existing_inc = df_raw[
                df_raw["channel_name"].isin(existing_channels) & (raw_dates > cutoff)
            ].copy()
            df_to_process = pd.concat([df_new_ch, df_existing_inc], ignore_index=True)
            print(
                f"   {len(df_new_ch)} new-channel history rows + "
                f"{len(df_existing_inc)} incremental rows = {len(df_to_process)} total"
            )
            del df_raw, df_new_ch, df_existing_inc
        else:
            df_to_process = df_raw[raw_dates > cutoff].copy()
            del df_raw

        if df_to_process.empty:
            print("No new rows to process. Loading master...")
            df = pd.read_pickle(processed_pkl)
            assert_loaded_language_source_compatible(df, use_our_language=use_our_language)
            # Re-save watermark to record current channel list even with no new data.
            # Fall back to the existing watermark date if the pkl date column is all NaT.
            max_date = df["date"].max()
            if pd.isna(max_date):
                max_date = pd.Timestamp(watermark)
            save_preprocessing_watermark(processed_dir, max_date, allowed_channels)
            return activate_language_source(df, use_our_language=use_our_language)

        print(f"   {len(df_to_process)} rows to process")

        df_new = _run_pipeline_steps(
            df_to_process,
            allowed_channels=allowed_channels,
            allowed_networks=allowed_networks,
            use_our_language=use_our_language,
            use_our_sentiment=use_our_sentiment,
        )
        del df_to_process

        # Append to master + dedup (keep="last" so freshly processed rows win).
        # Key is conversation_item_id (one per message). conversation_id is the
        # thread id, shared by every comment under a post: deduplicating on it
        # collapses whole threads into one row.
        master_df = pd.read_pickle(processed_pkl)
        n_before = len(master_df) + len(df_new)
        combined = pd.concat([master_df, df_new], ignore_index=True)
        del master_df, df_new
        combined = combined.drop_duplicates(subset=["conversation_item_id"], keep="last")
        combined = combined.reset_index(drop=True)
        print(f"   Rows: {n_before:,} before dedup -> {len(combined):,} after "
              f"({n_before - len(combined):,} re-processed duplicates replaced)")

        save_processed_data(combined, processed_output_base)
        save_preprocessing_watermark(processed_dir, combined["date"].max(), allowed_channels)

        print("✅ Incremental preprocessing complete")
        print(f"   Total rows in master: {combined.shape[0]}")
        return activate_language_source(combined, use_our_language=use_our_language)

    # ── FULL ──────────────────────────────────────────────────────────
    if force_full_preprocessing:
        print("▶ Running full preprocessing (forced: watermark reset)...")
    else:
        print("▶ Running preprocessing pipeline (first run)...")

    df_raw = load_raw_data(input_file)
    df_raw = normalize_column_names(df_raw)
    df_raw = select_and_rename_columns(df_raw)

    df = _run_pipeline_steps(
        df_raw,
        allowed_channels=allowed_channels,
        allowed_networks=allowed_networks,
        use_our_language=use_our_language,
        use_our_sentiment=use_our_sentiment,
    )
    del df_raw

    save_processed_data(df, processed_output_base)
    save_preprocessing_watermark(processed_dir, df["date"].max(), allowed_channels)

    print("✅ Preprocessing complete")
    print(f"   Rows: {df.shape[0]}")
    print(f"   Columns: {df.shape[1]}")
    return df
