"""
Time-based KPI aggregation module.

Purpose:
    Analyze how volume and sentiment evolve over time.

Capabilities:
    - Aggregate metrics at different frequencies (e.g., weekly, monthly)
    - Track:
        - Volume trends
        - Sentiment ratios
        - Net sentiment
        - Emotional intensity

This enables:
    - Campaign performance tracking
    - Detection of spikes or anomalies
    - Temporal pattern analysis
    
Design update:
    - Export one tidy long-table dataset instead of multiple overlapping sheets
    - Keep only business-relevant KPIs
    - Preserve safe rollups explicitly (GLOBAL / network / network-content rows)
"""


# ------------------------------------------------------------------
# IMPORTS
# ------------------------------------------------------------------
import pandas as pd
import numpy as np
from typing import List
from pathlib import Path

from src.utils.time_utils import ensure_datetime

WEEKLY_REPORTING_ALIAS = "W-SUN"


# ------------------------------------------------------------------
# Add Period Time Features (for aggregated data)
# ------------------------------------------------------------------
def add_period_time_features(
    df: pd.DataFrame,
    freq: str
) -> pd.DataFrame:

    df = df.copy()

    df["frequency"] = freq

    df["period_start"] = df["period"].dt.start_time
    # Use inclusive end dates at midnight to avoid Excel rounding them into
    # the following day when nanosecond end-times are exported.
    df["period_end"] = df["period"].dt.end_time.dt.normalize()

    df["calendar_year"] = df["period_start"].dt.year
    df["calendar_month"] = df["period_start"].dt.month
    df["quarter"] = df["period_start"].dt.quarter

    iso = df["period_start"].dt.isocalendar()
    df["iso_year"] = iso.year
    df["iso_week"] = iso.week

    df.drop(columns=["period"], inplace=True)

    return df


# ------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------
def _normalize_dimension_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    defaults = {
        "country": "ALL",
        "language_final": "ALL",
        "network": "ALL",
        "content_type": "ALL",
    }

    for col, default_value in defaults.items():
        if col not in df.columns:
            df[col] = default_value
        else:
            df[col] = (
                df[col]
                .fillna(default_value)
                .astype(str)
                .str.strip()
                .replace("", default_value)
            )

    return df


def _has_multiple_values(df: pd.DataFrame, column: str) -> bool:
    if column not in df.columns:
        return False

    values = (
        df[column]
        .dropna()
        .astype(str)
        .str.strip()
    )

    values = values[values != ""]

    return values.nunique() > 1

def _get_single_non_empty_value(df: pd.DataFrame, column: str) -> str | None:
    if column not in df.columns:
        return None

    values = (
        df[column]
        .dropna()
        .astype(str)
        .str.strip()
    )

    values = values[values != ""]

    if values.nunique() == 1:
        return values.iloc[0]

    return None


def _to_reporting_period(date_series: pd.Series, freq: str) -> pd.Series:
    """
    Convert timestamps into reporting periods.

    Pandas weekly aliases describe the period end day. Using ``W-SUN`` gives us
    Monday-start reporting weeks, which matches the business view.
    """
    if freq == "W":
        return date_series.dt.to_period(WEEKLY_REPORTING_ALIAS)

    return date_series.dt.to_period(freq)


# ------------------------------------------------------------------
# Generic Time KPI Computation
# ------------------------------------------------------------------
def compute_time_kpis(
    df: pd.DataFrame,
    group_cols: List[str]
) -> pd.DataFrame:
    df = df.copy()

    if "sentiment_score" in df.columns:
        df["sentiment_score"] = pd.to_numeric(
            df["sentiment_score"],
            errors="coerce"
        )
        df["sentiment_abs"] = df["sentiment_score"].abs()
    else:
        df["sentiment_abs"] = np.nan

    grouped = df.groupby(group_cols, dropna=False)

    kpi_df = grouped.agg(
        volume=("sentiment_active", "count"),
        unique_conversations=("conversation_id", "nunique"),
        emotional_intensity=("sentiment_abs", "mean"),
    ).reset_index()

    # -------------------------------
    # Sentiment distribution
    # -------------------------------
    sentiment_dist = (
        df.groupby(group_cols + ["sentiment_active"], dropna=False)
        .size()
        .unstack(fill_value=0)
    )

    sentiment_dist = sentiment_dist.reindex(
        columns=["POSITIVE", "NEUTRAL", "NEGATIVE"],
        fill_value=0
    )

    total = sentiment_dist.sum(axis=1).replace(0, np.nan)
    sentiment_ratio = sentiment_dist.div(total, axis=0).fillna(0)

    kpi_df = kpi_df.merge(
        sentiment_ratio.reset_index(),
        on=group_cols,
        how="left"
    )

    kpi_df.rename(columns={
        "POSITIVE": "positive_ratio",
        "NEUTRAL": "neutral_ratio",
        "NEGATIVE": "negative_ratio"
    }, inplace=True)

    # -------------------------------
    # Derived business KPIs
    # -------------------------------
    kpi_df["net_sentiment"] = (
        kpi_df["positive_ratio"] - kpi_df["negative_ratio"]
    )

    kpi_df["risk_score"] = (
        kpi_df["negative_ratio"] * kpi_df["volume"]
    )

    kpi_df["opportunity_score"] = (
        kpi_df["positive_ratio"] * kpi_df["volume"]
    )

    return kpi_df


# ------------------------------------------------------------------
# Standardize Output Shape
# ------------------------------------------------------------------
def standardize_time_output(
    df: pd.DataFrame,
    dimension: str
) -> pd.DataFrame:
    df = df.copy()
    df = _normalize_dimension_columns(df)

    df["dimension"] = dimension

    preferred_cols = [
        "frequency",
        "dimension",
        "period_start",
        "period_end",
        "calendar_year",
        "calendar_month",
        "quarter",
        "iso_year",
        "iso_week",
        "country",
        "language_final",
        "network",
        "content_type",
        "volume",
        "unique_conversations",
        "positive_ratio",
        "neutral_ratio",
        "negative_ratio",
        "net_sentiment",
        "emotional_intensity",
        "risk_score",
        "opportunity_score",
    ]

    existing_cols = [c for c in preferred_cols if c in df.columns]
    return df[existing_cols]


# ------------------------------------------------------------------
# Time KPI Engine (Multi-Level)
# ------------------------------------------------------------------
def run_time_kpi_engine(
    df: pd.DataFrame,
    frequencies: List[str],
    output_path: Path
) -> pd.DataFrame:
    df = df.copy()
    df = ensure_datetime(df)
    df = df[df["date"].notna()].copy()

    # Remove timezone safely for period conversion / Excel compatibility
    if getattr(df["date"].dt, "tz", None) is not None:
        df["date"] = df["date"].dt.tz_localize(None)

    # Defensive defaults for new multilingual / multi-country shape
    if "country" not in df.columns:
        df["country"] = "GLOBAL"
    else:
        df["country"] = (
            df["country"]
            .fillna("UNKNOWN")
            .astype(str)
            .str.strip()
            .replace("", "UNKNOWN")
        )

    single_country_value = _get_single_non_empty_value(df, "country")


    if "language_final" not in df.columns:
        df["language_final"] = "UNKNOWN"
    else:
        df["language_final"] = (
            df["language_final"]
            .fillna("UNKNOWN")
            .astype(str)
            .str.strip()
            .replace("", "UNKNOWN")
            .str.upper()
        )

    if "network" not in df.columns:
        df["network"] = "ALL"
    else:
        df["network"] = (
            df["network"]
            .fillna("ALL")
            .astype(str)
            .str.strip()
            .replace("", "ALL")
        )

    if "content_type" not in df.columns:
        df["content_type"] = "ALL"
    else:
        df["content_type"] = (
            df["content_type"]
            .fillna("ALL")
            .astype(str)
            .str.strip()
            .replace("", "ALL")
        )

    include_country_views = _has_multiple_values(df, "country")

    all_results = []

    for freq in frequencies:

        period = _to_reporting_period(df["date"], freq)

        df_temp = df.copy()
        df_temp["period"] = period

        # 1. GLOBAL
        global_df = compute_time_kpis(df_temp, ["period"])
        global_df = add_period_time_features(global_df, freq)
        global_df = standardize_time_output(global_df, dimension="global")
        if single_country_value is not None:
            global_df["country"] = single_country_value
        all_results.append(global_df)

        # 2. BY LANGUAGE
        language_df = compute_time_kpis(
            df_temp,
            ["period", "language_final"]
        )
        language_df = add_period_time_features(language_df, freq)
        language_df = standardize_time_output(
            language_df,
            dimension="language"
        )
        if single_country_value is not None:
            language_df["country"] = single_country_value
        all_results.append(language_df)

        # 3. BY NETWORK
        network_df = compute_time_kpis(
            df_temp,
            ["period", "network"]
        )
        network_df = add_period_time_features(network_df, freq)
        network_df = standardize_time_output(
            network_df,
            dimension="network"
        )
        if single_country_value is not None:
            network_df["country"] = single_country_value
        all_results.append(network_df)

        # 4. BY NETWORK x LANGUAGE
        network_language_df = compute_time_kpis(
            df_temp,
            ["period", "network", "language_final"]
        )
        network_language_df = add_period_time_features(network_language_df, freq)
        network_language_df = standardize_time_output(
            network_language_df,
            dimension="network_language"
        )
        if single_country_value is not None:
            network_language_df["country"] = single_country_value
        all_results.append(network_language_df)

        # 5. BY NETWORK x CONTENT TYPE
        network_type_df = compute_time_kpis(
            df_temp,
            ["period", "network", "content_type"]
        )
        network_type_df = add_period_time_features(network_type_df, freq)
        network_type_df = standardize_time_output(
            network_type_df,
            dimension="network_content_type"
        )
        if single_country_value is not None:
            network_type_df["country"] = single_country_value
        all_results.append(network_type_df)
        
        # 6. BY NETWORK x CONTENT TYPE x LANGUAGE
        network_type_language_df = compute_time_kpis(
            df_temp,
            ["period", "network", "content_type", "language_final"]
        )
        network_type_language_df = add_period_time_features(
            network_type_language_df,
            freq
        )
        network_type_language_df = standardize_time_output(
            network_type_language_df,
            dimension="network_content_type_language"
        )
        if single_country_value is not None:
            network_type_language_df["country"] = single_country_value
        all_results.append(network_type_language_df)

        # 7. GLOBAL-ONLY EXTRA VIEWS:
        # country and country_language are only useful when multiple
        # countries exist in the same input dataframe
        if include_country_views:
            country_df = compute_time_kpis(
                df_temp,
                ["period", "country"]
            )
            country_df = add_period_time_features(country_df, freq)
            country_df = standardize_time_output(
                country_df,
                dimension="country"
            )
            all_results.append(country_df)

            country_language_df = compute_time_kpis(
                df_temp,
                ["period", "country", "language_final"]
            )
            country_language_df = add_period_time_features(country_language_df, freq)
            country_language_df = standardize_time_output(
                country_language_df,
                dimension="country_language"
            )
            all_results.append(country_language_df)

            country_network_df = compute_time_kpis(
                df_temp,
                ["period", "country", "network"]
            )
            country_network_df = add_period_time_features(
                country_network_df,
                freq
            )
            country_network_df = standardize_time_output(
                country_network_df,
                dimension="country_network"
            )
            all_results.append(country_network_df)

            country_network_language_df = compute_time_kpis(
                df_temp,
                ["period", "country", "network", "language_final"]
            )
            country_network_language_df = add_period_time_features(
                country_network_language_df,
                freq
            )
            country_network_language_df = standardize_time_output(
                country_network_language_df,
                dimension="country_network_language"
            )
            all_results.append(country_network_language_df)

            country_network_content_type_df = compute_time_kpis(
                df_temp,
                ["period", "country", "network", "content_type"]
            )
            country_network_content_type_df = add_period_time_features(
                country_network_content_type_df,
                freq
            )
            country_network_content_type_df = standardize_time_output(
                country_network_content_type_df,
                dimension="country_network_content_type"
            )
            all_results.append(country_network_content_type_df)

            country_network_content_type_language_df = compute_time_kpis(
                df_temp,
                ["period", "country", "network", "content_type", "language_final"]
            )
            country_network_content_type_language_df = add_period_time_features(
                country_network_content_type_language_df,
                freq
            )
            country_network_content_type_language_df = standardize_time_output(
                country_network_content_type_language_df,
                dimension="country_network_content_type_language"
            )
            all_results.append(country_network_content_type_language_df)

    final_df = pd.concat(all_results, ignore_index=True)

    final_df = final_df.sort_values(
        by=[
            "frequency",
            "period_start",
            "dimension",
            "country",
            "language_final",
            "network",
            "content_type",
        ]
    ).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        final_df.to_excel(writer, sheet_name="trend_kpis", index=False)

    print(f"✅ Time KPI dataset exported to {output_path}")

    return final_df


# ------------------------------------------------------------------
# Hybrid Topic Time Series
# ------------------------------------------------------------------
def compute_topic_time_series(
    full_df: pd.DataFrame,
    campaign_df: pd.DataFrame,
    keywords: list[str] | None,
    top_n_dynamic: int = 5,
    frequency: str = "W"
) -> pd.DataFrame:
    """
    Hybrid topic tracking:
    - Includes provided keywords
    - Adds top N dynamic topics from campaign window
    - Tracks over full historical dataset

    Returns long-format dataframe:
    period | topic | volume | share | net_sentiment | emotional_intensity
    """

    full_df = ensure_datetime(full_df)

    # 1. Identify dynamic top N topics from campaign
    topic_counts = {}

    for tokens in campaign_df["topic_tokens"]:
        if isinstance(tokens, list):
            for t in tokens:
                topic_counts[t] = topic_counts.get(t, 0) + 1

    top_dynamic_topics = [
        topic for topic, _ in sorted(
            topic_counts.items(),
            key=lambda item: item[1],
            reverse=True
        )[:top_n_dynamic]
    ]

    # 2. Merge with provided keywords
    provided_keywords = keywords or []

    tracked_topics = set(
        [k.lower() for k in provided_keywords]
    ) | set(top_dynamic_topics)

    tracked_topics = list(tracked_topics)

    if not tracked_topics:
        return pd.DataFrame()

    # 3. Build period column
    period = _to_reporting_period(full_df["date"], frequency)

    full_df = full_df.copy()
    full_df["period"] = period

    # 4. Compute total volume per period
    total_volume = (
        full_df.groupby("period")
        .size()
        .rename("total_volume")
    )

    results = []

    # 5. Loop topics
    for topic in tracked_topics:

        topic_df = full_df[
            full_df["topic_tokens"].apply(
                lambda tokens: isinstance(tokens, list) and topic in tokens
            )
        ]

        if topic_df.empty:
            continue

        grouped = topic_df.groupby("period")

        topic_kpis = grouped.agg(
            volume=("sentiment_active", "count")
        ).reset_index()

        sentiment_dist = (
            topic_df.groupby(["period", "sentiment_active"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=["POSITIVE", "NEUTRAL", "NEGATIVE"], fill_value=0)
        )

        total = sentiment_dist.sum(axis=1).replace(0, np.nan)
        sentiment_ratio = sentiment_dist.div(total, axis=0).fillna(0).reset_index()

        topic_kpis = topic_kpis.merge(sentiment_ratio, on="period", how="left")

        topic_kpis = topic_kpis.rename(columns={
            "POSITIVE": "positive_ratio",
            "NEUTRAL": "neutral_ratio",
            "NEGATIVE": "negative_ratio"
        })

        topic_kpis["net_sentiment"] = (
            topic_kpis["positive_ratio"] - topic_kpis["negative_ratio"]
        )
        topic_kpis["topic"] = topic

        results.append(topic_kpis)

    if not results:
        return pd.DataFrame()

    final_df = pd.concat(results, ignore_index=True)

    # 6. Merge total volume for share
    final_df = final_df.merge(
        total_volume.reset_index(),
        on="period",
        how="left"
    )

    final_df["topic_share"] = np.where(
        final_df["total_volume"] > 0,
        final_df["volume"] / final_df["total_volume"],
        0
    )

    # 7. Add time features
    final_df["period_start"] = final_df["period"].dt.start_time

    iso = final_df["period_start"].dt.isocalendar()
    final_df["iso_year"] = iso.year
    final_df["iso_week"] = iso.week
    final_df["calendar_year"] = final_df["period_start"].dt.year
    final_df["calendar_month"] = final_df["period_start"].dt.month
    final_df["quarter"] = final_df["period_start"].dt.quarter

    final_df.drop(columns=["period", "total_volume"], inplace=True)

    return final_df
