"""
Weekly evolution and week flags.

Weekly values come straight from the export's W rows (ISO weeks, Monday
start). Each week is mapped to its reporting periods with the Thursday rule
(see periods.py).

Sentiment flag:
    z = (net sentiment this week - mean of the previous N weeks) / std of the
    previous N weeks, per dimension cut. |z| >= threshold -> flagged as a
    "negative" or "positive" week. Weeks without data are gaps: they do not
    count towards the baseline.

Volume spike:
    Same z logic on weekly volume (weeks without data count as 0), upward
    only. Shown as context next to the sentiment flag.

Low volume:
    Weekly volume below the threshold is flagged, never suppressed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.reporting.periods import week_period_ids
from src.reporting.snapshot import KEY_COLS

WEEK_METRICS = [
    "volume", "positive_ratio", "neutral_ratio", "negative_ratio",
    "net_sentiment", "emotional_intensity", "risk_score", "opportunity_score",
]

LEVEL_LABELS = {
    "global": "Total",
    "country": "Country",
    "country_network": "Country x Network",
}


def build_weekly_kpis(
    export: pd.DataFrame,
    last_complete_day: pd.Timestamp,
    granularities: list[str],
    low_volume_weekly: float,
) -> pd.DataFrame:
    w = export[export["frequency"] == "W"].copy()
    w = w[w["period_end"] <= pd.Timestamp(last_complete_day)]
    w = w.rename(columns={"period_start": "week_start", "period_end": "week_end"})
    w["week_label"] = (
        w["iso_year"].astype(int).astype(str) + "-W"
        + w["iso_week"].astype(int).astype(str).str.zfill(2)
    )
    for gran in granularities:
        w[f"period_{gran}"] = week_period_ids(w["week_start"], gran)
    w["low_volume"] = w["volume"] < low_volume_weekly
    cols = (["week_label", "iso_year", "iso_week", "week_start", "week_end"]
            + KEY_COLS + WEEK_METRICS + ["low_volume"]
            + [f"period_{g}" for g in granularities])
    return w[cols].sort_values(["week_start"] + KEY_COLS).reset_index(drop=True)


def add_week_flags(
    weekly: pd.DataFrame,
    flag_dimensions: list[str],
    z_threshold: float,
    window_weeks: int,
    min_history_weeks: int,
) -> pd.DataFrame:
    w = weekly.copy()
    for col in ("ns_baseline", "ns_baseline_std", "ns_z", "volume_baseline", "volume_z"):
        w[col] = np.nan
    w["flag_sentiment"] = ""
    w["flag_volume_spike"] = False

    if w.empty:
        return w
    last_week = w["week_start"].max()
    sub = w[w["dimension"].isin(flag_dimensions)]

    for _, g in sub.groupby(KEY_COLS, dropna=False):
        idx = pd.date_range(g["week_start"].min(), last_week, freq="7D")
        by_week = g.set_index("week_start")
        ns = by_week["net_sentiment"].reindex(idx)
        vol = by_week["volume"].reindex(idx).fillna(0).astype(float)

        ns_hist = ns.shift(1).rolling(window_weeks, min_periods=min_history_weeks)
        ns_mu = ns_hist.mean()
        ns_sd = ns_hist.std().replace(0, np.nan)
        ns_z = (ns - ns_mu) / ns_sd

        vol_hist = vol.shift(1).rolling(window_weeks, min_periods=min_history_weeks)
        vol_mu = vol_hist.mean()
        vol_sd = vol_hist.std().replace(0, np.nan)
        vol_z = (vol - vol_mu) / vol_sd

        weeks = g["week_start"]
        w.loc[g.index, "ns_baseline"] = weeks.map(ns_mu).values
        w.loc[g.index, "ns_baseline_std"] = weeks.map(ns_sd).values
        w.loc[g.index, "ns_z"] = weeks.map(ns_z).values
        w.loc[g.index, "volume_baseline"] = weeks.map(vol_mu).values
        w.loc[g.index, "volume_z"] = weeks.map(vol_z).values

    z = w["ns_z"]
    w.loc[z <= -z_threshold, "flag_sentiment"] = "negative"
    w.loc[z >= z_threshold, "flag_sentiment"] = "positive"
    w["flag_volume_spike"] = w["volume_z"] >= z_threshold
    return w


def build_watchlist(weekly_flagged: pd.DataFrame, flag_dimensions: list[str]) -> pd.DataFrame:
    """
    Flagged weeks for the social media team. Order: newest week first, then
    Total > country > country x network, then weeks with enough volume
    before low-volume ones, then strongest deviation.
    """
    f = weekly_flagged[
        weekly_flagged["dimension"].isin(flag_dimensions)
        & weekly_flagged["flag_sentiment"].isin(["negative", "positive"])
    ].copy()
    level_order = {d: i for i, d in enumerate(flag_dimensions)}
    f["level"] = f["dimension"].map(LEVEL_LABELS).fillna(f["dimension"])
    f["_lvl"] = f["dimension"].map(level_order)
    f["_absz"] = f["ns_z"].abs()
    f = f.sort_values(["week_start", "_lvl", "low_volume", "_absz"],
                      ascending=[False, True, True, False])
    cols = ["week_label", "week_start", "week_end", "level", "country", "network",
            "flag_sentiment", "net_sentiment", "ns_baseline", "ns_z",
            "volume", "volume_baseline", "flag_volume_spike", "low_volume",
            "positive_ratio", "negative_ratio", "neutral_ratio", "dimension",
            "language_final", "content_type"]
    extra = [c for c in f.columns if c.startswith("period_")]
    return f[cols + extra].reset_index(drop=True)
