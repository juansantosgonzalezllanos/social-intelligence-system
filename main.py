"""
Main orchestration entry point.

All configuration lives in config.py: edit that file before running.
This file only wires up the pipeline stages and runs them in order.
"""

# ------------------------------------------------------------------
# IMPORTS
# ------------------------------------------------------------------
from pathlib import Path
import sys
import time

from config import (
    RUN_MODE,
    RAW_DATA_FILE,
    RUN_GLOBAL,
    RUN_PREPROCESSING, FORCE_FULL_PREPROCESSING, RUN_TIME_ANALYSIS,
    USE_OUR_SENTIMENT, USE_OUR_LANGUAGE,
    ANALYSIS_MODE, ACTIVE_SEGMENTS,
    ALLOWED_CHANNELS, ALLOWED_NETWORKS,
    RUN_BRANDWATCH_API_INGESTION, BRANDWATCH_HISTORICAL_START_DATE,
    BRANDWATCH_ALLOWED_NETWORKS, BRANDWATCH_CONTENT_TYPES,
    BRANDWATCH_CHANNEL_UUIDS, BRANDWATCH_INCREMENTAL_BUFFER_HOURS,
    BRANDWATCH_API_BASE_FOLDER,
    BRANDWATCH_POLL_INTERVAL_SECONDS, BRANDWATCH_MAX_POLL_ATTEMPTS,
    SIS_OUTPUTS_FOLDER, SIS_PROCESSED_FOLDER,
    RUN_REPORTING, REPORTING_GRANULARITIES, REPORTING_START_YEAR, REPORTING_REBUILD,
    REPORTING_FLAG_Z, REPORTING_FLAG_WINDOW_WEEKS, REPORTING_FLAG_MIN_HISTORY_WEEKS,
    REPORTING_FLAG_DIMENSIONS, REPORTING_LOW_VOLUME_WEEKLY, REPORTING_KEEP_SNAPSHOTS,
    REPORTING_BUILD_PPT, REPORTING_PPT_CONTACT,
    SIS_REPORTING_FOLDER,
    RUN_WORDCLOUDS, FORCE_REFIT_CONCEPTS, WORDCLOUDS_SCOPES, WORDCLOUDS_INCLUDE_POSTS,
    WORDCLOUDS_MAX_CONCEPTS, WORDCLOUDS_MIN_CONCEPT_SIZE, WORDCLOUDS_MIN_PERIOD_COMMENTS,
    WORDCLOUDS_REBUILD, WORDCLOUDS_BUILD_PPT, WORDCLOUDS_MAX_PER_CLOUD, SIS_WORDCLOUDS_FOLDER,
)

from src.core.preprocessing import get_raw_file_path
from src.paths import data_dir
from src.orchestration.preprocessing import prepare_dataset
from src.segments.brand_health import run_brand_health
from src.utils.flags import get_analysis_df

SEGMENT_RUNNERS = {
    "brand_health": run_brand_health,
}


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------

def _resolve_sis_folder(override, subfolder: str) -> Path:
    return data_dir(subfolder, override)


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except Exception:
                pass


def main():

    _configure_utf8_stdio()
    start_time = time.time()
    print(
        f"▶ RUN_MODE = {RUN_MODE!r} | API pull={RUN_BRANDWATCH_API_INGESTION} | "
        f"preprocessing={RUN_PREPROCESSING} | KPI export={RUN_GLOBAL} | reports={RUN_REPORTING} | "
        f"wordclouds={RUN_WORDCLOUDS}"
    )

    # --------------------------------------------------------------
    # Paths
    # --------------------------------------------------------------
    DATA_PROCESSED = _resolve_sis_folder(SIS_PROCESSED_FOLDER, "processed")
    OUTPUTS_ROOT = _resolve_sis_folder(SIS_OUTPUTS_FOLDER, "outputs")
    GLOBAL_SCOPE_ROOT = OUTPUTS_ROOT / "global"
    GLOBAL_SCOPE_ROOT.mkdir(parents=True, exist_ok=True)

    PROCESSED_SCOPE_DIR = DATA_PROCESSED / "GLOBAL"
    PROCESSED_PKL = PROCESSED_SCOPE_DIR / "processed.pkl"

    # --------------------------------------------------------------
    # Input file: API ingestion or manual CSV
    # --------------------------------------------------------------
    if RUN_BRANDWATCH_API_INGESTION:
        from src.integrations.brandwatch_engage import run_engage_ingestion
        print("▶ Brandwatch API ingestion enabled: pulling latest Engage export...")
        INPUT_FILE = run_engage_ingestion(
            historical_start_date=BRANDWATCH_HISTORICAL_START_DATE,
            networks=BRANDWATCH_ALLOWED_NETWORKS,
            content_types=BRANDWATCH_CONTENT_TYPES,
            channel_uuids=BRANDWATCH_CHANNEL_UUIDS,
            buffer_hours=BRANDWATCH_INCREMENTAL_BUFFER_HOURS,
            api_base_folder=BRANDWATCH_API_BASE_FOLDER,
            poll_interval_seconds=BRANDWATCH_POLL_INTERVAL_SECONDS,
            max_poll_attempts=BRANDWATCH_MAX_POLL_ATTEMPTS,
        )
        if not RUN_PREPROCESSING:
            print(
                "WARNING: RUN_BRANDWATCH_API_INGESTION=True but RUN_PREPROCESSING=False. "
                "Newly downloaded data will not be processed: set RUN_PREPROCESSING=True "
                "to rebuild the dataset from the updated master CSV."
            )
    else:
        INPUT_FILE = get_raw_file_path(RAW_DATA_FILE)
        if RUN_PREPROCESSING and not INPUT_FILE.exists():
            raise FileNotFoundError(
                f"\nFile not found at:\n{INPUT_FILE}\n\n"
                "Check that:\n"
                "- RAW_DATA_FILE in config.py matches a file in data/raw\n"
                "- for the sample run: python scripts/make_sample_data.py\n"
            )

    # --------------------------------------------------------------
    # Preprocessing
    # --------------------------------------------------------------
    # The processed dataset is only needed for preprocessing or segments.
    # A reporting-only run reads the saved KPI export.
    needs_dataset = RUN_PREPROCESSING or RUN_GLOBAL
    if not needs_dataset:
        print("▶ Skipping dataset load (no preprocessing or segments enabled).")

    df = None if not needs_dataset else prepare_dataset(
        input_file=INPUT_FILE,
        processed_pkl=PROCESSED_PKL,
        processed_output_base=PROCESSED_SCOPE_DIR / "processed",
        run_preprocessing=RUN_PREPROCESSING,
        force_full_preprocessing=FORCE_FULL_PREPROCESSING,
        allowed_channels=ALLOWED_CHANNELS,
        allowed_networks=ALLOWED_NETWORKS,
        use_our_language=USE_OUR_LANGUAGE,
        use_our_sentiment=USE_OUR_SENTIMENT,
    )

    df_analysis = get_analysis_df(df, ANALYSIS_MODE) if needs_dataset else None

    # --------------------------------------------------------------
    # Global segment runners
    # --------------------------------------------------------------
    if RUN_GLOBAL:
        for segment_name in ACTIVE_SEGMENTS:
            if segment_name not in SEGMENT_RUNNERS:
                available = ", ".join(sorted(SEGMENT_RUNNERS))
                raise ValueError(
                    f"Unknown segment '{segment_name}'. Available: {available}"
                )
            print(f"\n=== Running segment: {segment_name} ===")
            SEGMENT_RUNNERS[segment_name](
                df_analysis=df_analysis,
                output_root=GLOBAL_SCOPE_ROOT,
                run_time_analysis=RUN_TIME_ANALYSIS,
                time_frequencies=("D", "W", "M", "Y"),
            )

    # --------------------------------------------------------------
    # Reporting (period reports from the GLOBAL brand_health KPI export)
    # --------------------------------------------------------------
    if RUN_REPORTING:
        from src.reporting import run_reporting
        kpi_export_path = (
            GLOBAL_SCOPE_ROOT / "brand_health" / "GLOBAL" / "brand_health_time_kpis.xlsx"
        )
        if not RUN_GLOBAL:
            print("▶ RUN_GLOBAL = False: reporting on the last saved KPI export.")
        run_reporting(
            kpi_export_path=kpi_export_path,
            reporting_root=_resolve_sis_folder(SIS_REPORTING_FOLDER, "reporting"),
            granularities=REPORTING_GRANULARITIES,
            start_year=REPORTING_START_YEAR,
            rebuild=REPORTING_REBUILD,
            flag_z=REPORTING_FLAG_Z,
            flag_window_weeks=REPORTING_FLAG_WINDOW_WEEKS,
            flag_min_history_weeks=REPORTING_FLAG_MIN_HISTORY_WEEKS,
            flag_dimensions=REPORTING_FLAG_DIMENSIONS,
            low_volume_weekly=REPORTING_LOW_VOLUME_WEEKLY,
            keep_snapshots=REPORTING_KEEP_SNAPSHOTS,
            build_ppt=REPORTING_BUILD_PPT,
            ppt_contact=REPORTING_PPT_CONTACT,
        )

    # --------------------------------------------------------------
    # Wordclouds (concepts in what customers say, per period)
    # --------------------------------------------------------------
    # Uses the loaded dataset when there is one; otherwise its own comment store
    # (or processed.pkl when that is newer).
    if RUN_WORDCLOUDS:
        from src.wordclouds import run_wordclouds
        run_wordclouds(
            df=df,
            processed_pkl=PROCESSED_PKL,
            wordclouds_root=_resolve_sis_folder(SIS_WORDCLOUDS_FOLDER, "wordclouds"),
            granularities=REPORTING_GRANULARITIES,
            start_year=REPORTING_START_YEAR,
            scopes=WORDCLOUDS_SCOPES,
            include_posts=WORDCLOUDS_INCLUDE_POSTS,
            max_concepts=WORDCLOUDS_MAX_CONCEPTS,
            min_concept_size=WORDCLOUDS_MIN_CONCEPT_SIZE,
            min_period_comments=WORDCLOUDS_MIN_PERIOD_COMMENTS,
            max_per_cloud=WORDCLOUDS_MAX_PER_CLOUD,
            rebuild=WORDCLOUDS_REBUILD,
            force_refit=FORCE_REFIT_CONCEPTS,
            build_ppt=WORDCLOUDS_BUILD_PPT,
        )

    # --------------------------------------------------------------
    # Runtime
    # --------------------------------------------------------------
    elapsed = time.time() - start_time
    print(f"\n⏱ Total runtime: {int(elapsed // 60)} min {int(elapsed % 60)} sec")


if __name__ == "__main__":
    main()
