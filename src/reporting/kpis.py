"""
Period KPIs rebuilt exactly from the Daily rows of the KPI export.

Every ratio in the export is a share of rows, so period values are rebuilt
from counts (ratio x volume) and divided by the period volume. This is exact:
it reproduces the export's own Monthly and Yearly rows (see checks.py), and
it works for any window (bimonthly, tertial, ...), not only the ones the
pipeline pre-aggregates.

``unique_conversations`` is not additive across days, so it is not carried
into period tables.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.reporting.periods import period_ids_for_dates
from src.reporting.snapshot import KEY_COLS

COUNT_COLS = ["volume", "pos_n", "neu_n", "neg_n", "ei_sum"]

CALENDAR_COLS = [
    "granularity", "period_id", "period_label", "year", "period_index",
    "start", "end", "n_days", "prev_period_id", "ly_period_id", "folder",
]


def with_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Add additive count columns derived from the ratio columns."""
    out = df[["frequency", "period_start"] + KEY_COLS + ["volume"]].copy()
    vol = df["volume"].astype(float)
    out["pos_n"] = df["positive_ratio"] * vol
    out["neu_n"] = df["neutral_ratio"] * vol
    out["neg_n"] = df["negative_ratio"] * vol
    out["ei_sum"] = df["emotional_intensity"] * vol
    return out


def finalize_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Turn summed counts back into the export's KPI columns."""
    df = df.copy()
    vol = df["volume"].replace(0, np.nan).astype(float)
    df["positive_ratio"] = df["pos_n"] / vol
    df["neutral_ratio"] = df["neu_n"] / vol
    df["negative_ratio"] = df["neg_n"] / vol
    df["net_sentiment"] = (df["pos_n"] - df["neg_n"]) / vol
    df["emotional_intensity"] = df["ei_sum"] / vol
    df["risk_score"] = df["neg_n"].round(6)
    df["opportunity_score"] = df["pos_n"].round(6)
    return df.drop(columns=["pos_n", "neu_n", "neg_n", "ei_sum"])


def build_period_kpis(
    daily: pd.DataFrame,
    calendar: pd.DataFrame,
    low_volume_weekly: float,
) -> pd.DataFrame:
    """
    One row per (granularity, period, dimension cut) for every period in the
    calendar, with comparisons vs previous period and same period last year,
    and the period's rank in the full history of that cut.
    """
    base = with_counts(daily)
    parts = []
    for gran, cal in calendar.groupby("granularity", sort=False):
        b = base.copy()
        b["period_id"] = period_ids_for_dates(b["period_start"], gran)
        b = b[b["period_id"].isin(cal["period_id"])]
        g = (
            b.groupby(["period_id"] + KEY_COLS, dropna=False)
            .agg(volume=("volume", "sum"), pos_n=("pos_n", "sum"),
                 neu_n=("neu_n", "sum"), neg_n=("neg_n", "sum"),
                 ei_sum=("ei_sum", "sum"),
                 days_with_data=("period_start", "nunique"))
            .reset_index()
        )
        g.insert(0, "granularity", gran)
        parts.append(g)

    kp = pd.concat(parts, ignore_index=True)
    kp = kp.merge(calendar[CALENDAR_COLS], on=["granularity", "period_id"], how="left")
    kp = finalize_ratios(kp)

    kp["low_volume_threshold"] = (low_volume_weekly * kp["n_days"] / 7).round(0)
    kp["low_volume"] = kp["volume"] < kp["low_volume_threshold"]

    kp = add_comparisons(kp)
    kp = add_history_rank(kp)
    kp = kp.sort_values(["granularity", "start"] + KEY_COLS).reset_index(drop=True)
    return kp


def add_comparisons(kp: pd.DataFrame) -> pd.DataFrame:
    """Previous period and same-period-last-year values and deltas."""
    keys = ["granularity"] + KEY_COLS
    ref_cols = ["volume", "net_sentiment", "positive_ratio", "negative_ratio", "neutral_ratio"]
    ref = kp[keys + ["period_id"] + ref_cols]
    for prefix, id_col in (("prev", "prev_period_id"), ("ly", "ly_period_id")):
        r = ref.rename(columns={"period_id": id_col,
                                **{c: f"{prefix}_{c}" for c in ref_cols}})
        kp = kp.merge(r, on=keys + [id_col], how="left")
        kp[f"volume_vs_{prefix}_pct"] = kp["volume"] / kp[f"{prefix}_volume"] - 1
        for c in ("net_sentiment", "positive_ratio", "negative_ratio", "neutral_ratio"):
            # percentage-point difference (0.05 -> 5.0)
            kp[f"{c}_vs_{prefix}_pp"] = (kp[c] - kp[f"{prefix}_{c}"]) * 100
        kp = kp.drop(columns=[f"{prefix}_{c}" for c in
                              ("positive_ratio", "negative_ratio", "neutral_ratio")])
    return kp


def add_history_rank(kp: pd.DataFrame) -> pd.DataFrame:
    """Rank of net sentiment among all periods of the same granularity and cut."""
    keys = ["granularity"] + KEY_COLS
    grp = kp.groupby(keys, dropna=False)["net_sentiment"]
    kp["net_sentiment_rank"] = grp.rank(ascending=False, method="min")
    kp["periods_in_history"] = grp.transform("count")
    kp["net_sentiment_pctile"] = grp.rank(pct=True)
    return kp
