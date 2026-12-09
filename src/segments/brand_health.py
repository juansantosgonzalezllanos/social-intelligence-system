"""
Brand Health segment orchestration.

This is the first business-segment runner extracted from ``main.py``.
It keeps the validated Layer 1 scope lean: time-based KPI monitoring for the
current prepared dataset. Other analytical modules are intentionally left out
so they can be reassigned to their own segments later.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.analysis.time_analysis import run_time_kpi_engine


def build_brand_health_output_paths(
    segment_root: Path,
    country_name: str,
) -> dict[str, Path]:
    """
    Build only the paths Brand Health actually uses right now.
    """
    country_root = segment_root / country_name
    country_root.mkdir(parents=True, exist_ok=True)

    return {
        "country_root": country_root,
        "time_output_path": country_root / "brand_health_time_kpis.xlsx",
    }


def run_brand_health(
    *,
    df_analysis: pd.DataFrame,
    output_root: Path,
    run_time_analysis: bool = True,
    time_frequencies: list[str] | tuple[str, ...] = ("W", "M", "Y"),
    **_: object,
) -> None:
    """
    Run the current Brand Health output bundle.
    """
    segment_root = output_root / "brand_health"
    segment_root.mkdir(parents=True, exist_ok=True)

    countries_to_run = sorted(df_analysis["country"].dropna().unique().tolist())
    countries_to_run = ["GLOBAL"] + [
        country_name
        for country_name in countries_to_run
        if country_name != "GLOBAL"
    ]

    for country_name in countries_to_run:
        print(f"\nRunning Brand Health outputs for: {country_name}")

        if country_name == "GLOBAL":
            df_country_analysis = df_analysis.copy()
        else:
            df_country_analysis = df_analysis[
                df_analysis["country"] == country_name
            ].copy()

        if df_country_analysis.empty:
            print(f"No analysis rows for {country_name}, skipping.")
            continue

        paths = build_brand_health_output_paths(segment_root, country_name)

        time_output_path = paths["time_output_path"]

        if run_time_analysis:
            print(f"Running Brand Health time KPIs for {country_name}...")

            run_time_kpi_engine(
                df=df_country_analysis,
                frequencies=list(time_frequencies),
                output_path=time_output_path,
            )

            print(f"Brand Health time KPIs complete for {country_name}")
