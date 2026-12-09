"""
SIS reporting runner.

Reads the brand_health GLOBAL KPI export (read-only), checks it, and writes:

    <reporting_root>/
      _snapshots/   cached copy of each export version + manifest
      _history/     all periods and weeks since the start year (CSV for
                    Power BI, SIS_history.xlsx for people), run manifest
      <year>/<granularity>/<period_id>/
                    SIS_<period_id>_data.xlsx   period snapshot workbook
                    SIS_<period_id>_report.pptx period deck
                    notes.md                    your notes (never changed once you write in it)

Only completed periods and completed ISO weeks are reported.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from src.reporting.checks import check_rollups
from src.reporting.notes import ensure_notes, parse_notes
from src.reporting.kpis import build_period_kpis
from src.reporting.periods import build_period_calendar, validate_granularities
from src.reporting.snapshot import load_kpi_snapshot
from src.reporting.weekly import add_week_flags, build_watchlist, build_weekly_kpis
from src.reporting.workbook import main_level_rows, write_period_workbook, write_sheets


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")


def run_reporting(
    *,
    kpi_export_path: Path,
    reporting_root: Path,
    granularities: list[str] | tuple[str, ...] = ("monthly", "bimonthly", "quarterly", "tertial", "halfyearly",
                                                  "yearly"),
    start_year: int = 2023,
    rebuild: str = "new",
    flag_z: float = 1.5,
    flag_window_weeks: int = 26,
    flag_min_history_weeks: int = 8,
    flag_dimensions: list[str] | tuple[str, ...] = ("global", "country", "country_network"),
    low_volume_weekly: float = 50,
    keep_snapshots: int = 3,
    build_ppt: bool = True,
    ppt_contact: str = "",
    verbose: bool = True,
) -> dict:
    t0 = time.time()
    grans = validate_granularities(granularities)
    flag_dims = list(flag_dimensions)
    if rebuild not in ("new", "all"):
        raise ValueError("REPORTING_REBUILD must be 'new' or 'all'")
    reporting_root = Path(reporting_root)
    reporting_root.mkdir(parents=True, exist_ok=True)
    history_dir = reporting_root / "_history"
    history_dir.mkdir(exist_ok=True)

    print("▶ Reporting: loading KPI export snapshot...")
    export, manifest = load_kpi_snapshot(
        kpi_export_path, reporting_root / "_snapshots",
        keep_snapshots=keep_snapshots, verbose=verbose,
    )

    print("▶ Reporting: checking Daily rollups against W/M/Y rows...")
    checks = check_rollups(export)
    if not checks["ok"].all():
        print(checks.to_string(index=False))
        raise RuntimeError(
            "KPI export failed the rollup check (Daily rows do not rebuild the "
            "W/M/Y rows). Reporting stopped so no wrong numbers are written."
        )

    last_complete = pd.Timestamp(manifest["last_complete_day"])
    daily = export[export["frequency"] == "D"]
    first_year = int(daily["period_start"].min().year)

    calendar = build_period_calendar(grans, first_year, last_complete)
    calendar["in_scope"] = calendar["year"] >= start_year

    print("▶ Reporting: building period KPIs and weekly flags...")
    period_kpis = build_period_kpis(daily, calendar, low_volume_weekly)
    weekly = build_weekly_kpis(export, last_complete, grans, low_volume_weekly)
    weekly = add_week_flags(weekly, flag_dims, flag_z, flag_window_weeks, flag_min_history_weeks)
    # Baselines use all history; outputs start at start_year (Thursday rule).
    weekly = weekly[(weekly["week_start"] + pd.Timedelta(days=3)).dt.year >= start_year]
    watchlist = build_watchlist(weekly, flag_dims)
    period_kpis_scope = period_kpis[period_kpis["year"] >= start_year]

    settings = {
        "granularities": grans, "start_year": start_year, "rebuild": rebuild,
        "flag_z": flag_z, "flag_window_weeks": flag_window_weeks,
        "flag_min_history_weeks": flag_min_history_weeks,
        "flag_dimensions": flag_dims, "low_volume_weekly": low_volume_weekly,
        "build_ppt": build_ppt, "ppt_contact": ppt_contact,
    }
    if build_ppt:
        from src.reporting.deck import build_period_deck

    # ---------------------------------------------------------- history
    print("▶ Reporting: writing _history ...")
    _write_csv(calendar[calendar["in_scope"]], history_dir / "period_calendar.csv")
    _write_csv(period_kpis_scope, history_dir / "period_kpis.csv")
    _write_csv(weekly, history_dir / "weekly_kpis.csv")
    _write_csv(watchlist, history_dir / "week_flags.csv")
    _write_csv(checks, history_dir / "rollup_checks.csv")
    write_sheets(history_dir / "SIS_history.xlsx", {
        "period_kpis": main_level_rows(period_kpis_scope),
        "weekly": main_level_rows(weekly),
        "flagged_weeks": watchlist,
        "calendar": calendar[calendar["in_scope"]].drop(columns=["in_scope"]),
        "rollup_checks": checks,
    })

    # ---------------------------------------------------------- periods
    written = skipped = notes_created = decks_written = decks_kept = 0
    cal_scope = calendar[calendar["in_scope"]]
    for _, period in cal_scope.iterrows():
        gran, pid = period["granularity"], period["period_id"]
        folder = reporting_root / period["folder"]
        data_path = folder / f"SIS_{pid}_data.xlsx"
        wk_col = f"period_{gran}"
        p_watch = watchlist[watchlist[wk_col] == pid]
        if rebuild == "new" and data_path.exists():
            skipped += 1
        else:
            write_period_workbook(
                data_path, period,
                period_kpis[(period_kpis["granularity"] == gran) & (period_kpis["period_id"] == pid)],
                weekly[weekly[wk_col] == pid],
                p_watch, manifest, settings,
            )
            written += 1
        notes_path = folder / "notes.md"
        if ensure_notes(notes_path, period, p_watch) != "kept":
            notes_created += 1
        if build_ppt:
            deck_path = folder / f"SIS_{pid}_report.pptx"
            # rebuild when missing, when rebuilding everything, or when notes.md changed
            stale = (not deck_path.exists() or rebuild == "all"
                     or notes_path.stat().st_mtime > deck_path.stat().st_mtime)
            if stale:
                build_period_deck(deck_path, period, period_kpis, weekly, watchlist,
                                  cal_scope, parse_notes(notes_path), manifest, settings)
                decks_written += 1
            else:
                decks_kept += 1

    flags_by_year_level = (
        watchlist.assign(year=(watchlist["week_start"] + pd.Timedelta(days=3)).dt.year)
        .groupby(["year", "level"]).size()
    )
    run_manifest = {
        "finished_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - t0, 1),
        "snapshot": manifest,
        "settings": settings,
        "periods_in_scope": int(calendar["in_scope"].sum()),
        "period_workbooks_written": written,
        "period_workbooks_skipped_existing": skipped,
        "notes_created_or_refreshed": notes_created,
        "decks_written": decks_written,
        "decks_kept": decks_kept,
        "flagged_weeks_total": int(len(watchlist)),
        "flagged_weeks_by_year_and_level": {
            f"{y} | {lvl}": int(n) for (y, lvl), n in flags_by_year_level.items()
        },
    }
    (history_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2), encoding="utf-8")

    print(f"✔ Reporting done in {run_manifest['runtime_seconds']} s: data to "
          f"{manifest['last_complete_day']}, {written} period workbooks written, "
          f"{skipped} kept, {decks_written} decks written, {decks_kept} kept, "
          f"{len(watchlist)} flagged weeks.")
    print(f"  Output: {reporting_root}")
    return run_manifest
