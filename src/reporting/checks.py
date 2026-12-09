"""
Consistency checks on the KPI export.

Rebuilds Weekly, Monthly and Yearly rows from the Daily rows and compares
them with the export's own W/M/Y rows. If they match, the period engine
(which uses the same Daily rollup) is exact. This replaces the manual
"Check" pivot sheets used in the Excel workflow.
"""

from __future__ import annotations

import pandas as pd

from src.reporting.kpis import with_counts
from src.reporting.snapshot import KEY_COLS

_PERIOD_ALIASES = {"W": "W-SUN", "M": "M", "Y": "Y"}


def check_rollups(export: pd.DataFrame, tol: float = 1e-6) -> pd.DataFrame:
    """One row per frequency with row and value mismatch counts."""
    counts = with_counts(export)
    daily = counts[counts["frequency"] == "D"]
    out = []
    for freq, alias in _PERIOD_ALIASES.items():
        d = daily.copy()
        d["ps"] = d["period_start"].dt.to_period(alias).dt.start_time
        agg = d.groupby(["ps"] + KEY_COLS, dropna=False)[
            ["volume", "pos_n", "neu_n", "neg_n", "ei_sum"]].sum().reset_index()
        ref = counts[counts["frequency"] == freq].rename(columns={"period_start": "ps"})
        ref = ref.drop(columns=["frequency"])
        m = agg.merge(ref, on=["ps"] + KEY_COLS, how="outer",
                      suffixes=("_daily", "_export"), indicator=True)
        both = m[m["_merge"] == "both"]
        value_mismatch = (
            (both["volume_daily"] != both["volume_export"])
            | ((both["pos_n_daily"] - both["pos_n_export"]).abs() > tol)
            | ((both["neg_n_daily"] - both["neg_n_export"]).abs() > tol)
            | ((both["neu_n_daily"] - both["neu_n_export"]).abs() > tol)
            | ((both["ei_sum_daily"] - both["ei_sum_export"]).abs() > 1e-4)
        )
        out.append({
            "frequency": freq,
            "rows_export": int(len(ref)),
            "rows_rebuilt_from_daily": int(len(agg)),
            "rows_only_in_export": int((m["_merge"] == "right_only").sum()),
            "rows_only_in_daily": int((m["_merge"] == "left_only").sum()),
            "value_mismatches": int(value_mismatch.sum()),
        })
    res = pd.DataFrame(out)
    res["ok"] = (res[["rows_only_in_export", "rows_only_in_daily",
                      "value_mismatches"]].sum(axis=1) == 0)
    return res
