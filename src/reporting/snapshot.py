"""
Read-only snapshot of the brand_health GLOBAL KPI export.

The master export is never written to. Each distinct version of the export
(identified by its modification time and size) is read once and cached as a
gzip pickle in ``_snapshots/`` together with a JSON manifest. Later reporting runs
on the same export reuse the pickle, which avoids re-reading the ~30MB xlsx.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

KEY_COLS = ["dimension", "country", "language_final", "network", "content_type"]

REQUIRED_COLUMNS = [
    "frequency", "dimension", "period_start", "period_end",
    "calendar_year", "calendar_month", "quarter", "iso_year", "iso_week",
    "country", "language_final", "network", "content_type",
    "volume", "unique_conversations",
    "positive_ratio", "neutral_ratio", "negative_ratio", "net_sentiment",
    "emotional_intensity", "risk_score", "opportunity_score",
]

EXPORT_SHEET = "trend_kpis"


def _source_key(path: Path) -> tuple[str, dict]:
    stat = path.stat()
    mtime = datetime.fromtimestamp(stat.st_mtime)
    key = f"{mtime:%Y%m%d_%H%M%S}_{stat.st_size}"
    return key, {"source_mtime": mtime.isoformat(timespec="seconds"),
                 "source_size_bytes": stat.st_size}


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"KPI export is missing required columns: {missing}")
    df = df[REQUIRED_COLUMNS].copy()
    df["period_start"] = pd.to_datetime(df["period_start"]).dt.normalize()
    df["period_end"] = pd.to_datetime(df["period_end"]).dt.normalize()
    for col in KEY_COLS + ["frequency"]:
        df[col] = df[col].fillna("ALL").astype(str).str.strip()
    for col in ["volume", "unique_conversations", "calendar_year",
                "calendar_month", "quarter", "iso_year", "iso_week"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    return df


def load_kpi_snapshot(
    kpi_export_path: Path,
    snapshots_dir: Path,
    keep_snapshots: int = 3,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Return (export dataframe, manifest). Reads the xlsx only when no snapshot
    exists yet for this exact version of the export.
    """
    kpi_export_path = Path(kpi_export_path)
    if not kpi_export_path.exists():
        raise FileNotFoundError(
            f"KPI export not found:\n{kpi_export_path}\n"
            "Run the brand_health segment first (RUN_GLOBAL = True)."
        )
    snapshots_dir = Path(snapshots_dir)
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    key, source_info = _source_key(kpi_export_path)
    pkl_path = snapshots_dir / f"kpis_{key}.pkl.gz"
    json_path = snapshots_dir / f"kpis_{key}.json"

    if pkl_path.exists() and json_path.exists():
        try:
            df = pd.read_pickle(pkl_path, compression="gzip")
            manifest = json.loads(json_path.read_text(encoding="utf-8"))
            if verbose:
                print(f"  Using cached snapshot {pkl_path.name}")
            return df, manifest
        except Exception as exc:  # e.g. pandas upgrade; rebuild from the xlsx
            print(f"  Cached snapshot unreadable ({exc}); re-reading the export.")

    if verbose:
        print(f"  Reading KPI export (read-only): {kpi_export_path.name} ...")
    raw = pd.read_excel(kpi_export_path, sheet_name=EXPORT_SHEET)
    key_after, _ = _source_key(kpi_export_path)
    if key_after != key:
        raise RuntimeError(
            "The KPI export changed while it was being read. "
            "Wait for the pipeline to finish writing the export and rerun."
        )
    df = _normalise(raw)

    daily = df[df["frequency"] == "D"]
    if daily.empty:
        raise ValueError("KPI export has no Daily (D) rows; reporting needs them.")
    max_day = daily["period_start"].max()
    # The newest day in the export is treated as partial (the API pull
    # happens during the day), so the last complete day is the one before.
    last_complete_day = max_day - pd.Timedelta(days=1)

    manifest = {
        "snapshot_id": key,
        "source_path": str(kpi_export_path),
        **source_info,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "rows": int(len(df)),
        "rows_by_frequency": {k: int(v) for k, v in df["frequency"].value_counts().items()},
        "first_daily_date": daily["period_start"].min().date().isoformat(),
        "max_daily_date": max_day.date().isoformat(),
        "last_complete_day": last_complete_day.date().isoformat(),
        "snapshot_file": pkl_path.name,
    }
    df.to_pickle(pkl_path, compression="gzip")
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if verbose:
        print(f"  Snapshot saved: {pkl_path.name} ({len(df):,} rows, "
              f"data to {manifest['max_daily_date']})")

    _prune_snapshots(snapshots_dir, keep_snapshots, verbose)
    return df, manifest


def _prune_snapshots(snapshots_dir: Path, keep: int, verbose: bool) -> None:
    if keep is None or keep < 1:
        return
    pkls = sorted(snapshots_dir.glob("kpis_*.pkl.gz"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    for old in pkls[keep:]:
        json_twin = old.with_name(old.name.replace(".pkl.gz", ".json"))
        for p in (old, json_twin):
            try:
                p.unlink()
            except OSError:
                pass
        if verbose:
            print(f"  Removed old snapshot {old.name}")
