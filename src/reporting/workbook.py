"""
Excel writers for SIS reporting.

- Per-period snapshot workbook: SIS_<period_id>_data.xlsx
- Formatting helpers shared with the history workbook
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.reporting.weekly import LEVEL_LABELS

MAIN_DIMENSIONS = ["global", "country", "country_network"]
NETWORK_ORDER = {"ALL": 0, "instagram": 1, "tiktok": 2, "facebook": 3}

SUMMARY_COLS = [
    "level", "country", "network", "volume", "net_sentiment",
    "positive_ratio", "neutral_ratio", "negative_ratio", "emotional_intensity",
    "risk_score", "opportunity_score",
    "volume_vs_prev_pct", "net_sentiment_vs_prev_pp",
    "volume_vs_ly_pct", "net_sentiment_vs_ly_pp",
    "prev_volume", "prev_net_sentiment", "ly_volume", "ly_net_sentiment",
    "net_sentiment_rank", "periods_in_history",
    "low_volume", "low_volume_threshold", "days_with_data",
]

DEEP_DIVE_COLS = [
    "dimension", "country", "language_final", "network", "content_type",
    "volume", "net_sentiment", "positive_ratio", "neutral_ratio", "negative_ratio",
    "emotional_intensity", "volume_vs_prev_pct", "net_sentiment_vs_prev_pp",
    "volume_vs_ly_pct", "net_sentiment_vs_ly_pp", "low_volume",
]

WEEKLY_COLS = [
    "week_label", "week_start", "week_end", "level", "country", "network",
    "volume", "net_sentiment", "neutral_ratio", "positive_ratio", "negative_ratio",
    "ns_baseline", "ns_z", "flag_sentiment", "volume_baseline", "volume_z",
    "flag_volume_spike", "low_volume",
]

FLAG_COLS = [
    "week_label", "week_start", "week_end", "level", "country", "network",
    "flag_sentiment", "net_sentiment", "ns_baseline", "ns_z",
    "volume", "volume_baseline", "flag_volume_spike", "low_volume",
    "positive_ratio", "negative_ratio", "neutral_ratio",
]

_PCT = "0.0%"
_PCT_SIGNED = "+0.0%;-0.0%;0.0%"
_PP = "+0.0;-0.0;0.0"
_INT = "#,##0"
_DEC2 = "0.00"
_DATE = "yyyy-mm-dd"

_HEADER_FILL = PatternFill("solid", fgColor="1F1F1F")
_HEADER_FONT = Font(bold=True, color="FFFFFF")
_NEG_FILL = PatternFill("solid", fgColor="F8D7DA")
_POS_FILL = PatternFill("solid", fgColor="D4EDDA")
_LOW_FILL = PatternFill("solid", fgColor="FFF3CD")


def _number_format(col: str) -> str | None:
    if col.endswith("_pct") or col == "net_sentiment_pctile":
        return _PCT_SIGNED if col.endswith("_pct") else _PCT
    if col.endswith("_pp"):
        return _PP
    if col in ("net_sentiment", "prev_net_sentiment", "ly_net_sentiment",
               "positive_ratio", "neutral_ratio", "negative_ratio",
               "emotional_intensity", "ns_baseline"):
        return _PCT
    if col in ("ns_z", "volume_z", "ns_baseline_std"):
        return _DEC2
    if col in ("volume", "prev_volume", "ly_volume", "risk_score",
               "opportunity_score", "volume_baseline", "low_volume_threshold"):
        return _INT
    if col in ("week_start", "week_end", "start", "end"):
        return _DATE
    return None


def format_sheet(ws, df: pd.DataFrame, highlight: bool = True) -> None:
    """Header style, freeze panes, filter, widths, number formats, flag colours."""
    n_rows = len(df)
    cols = list(df.columns)
    for j, col in enumerate(cols, start=1):
        cell = ws.cell(row=1, column=j)
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        width = max(10, min(28, len(str(col)) + 2))
        ws.column_dimensions[get_column_letter(j)].width = width
        fmt = _number_format(col)
        if fmt:
            for i in range(2, n_rows + 2):
                ws.cell(row=i, column=j).number_format = fmt
    ws.freeze_panes = "A2"
    if n_rows:
        ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{n_rows + 1}"
    ws.row_dimensions[1].height = 30

    if not highlight or not n_rows:
        return
    if "flag_sentiment" in cols:
        j = cols.index("flag_sentiment") + 1
        for i, val in enumerate(df["flag_sentiment"].tolist(), start=2):
            if val == "negative":
                ws.cell(row=i, column=j).fill = _NEG_FILL
            elif val == "positive":
                ws.cell(row=i, column=j).fill = _POS_FILL
    if "low_volume" in cols:
        j = cols.index("low_volume") + 1
        for i, val in enumerate(df["low_volume"].tolist(), start=2):
            if bool(val):
                ws.cell(row=i, column=j).fill = _LOW_FILL


def _order_main(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["_lvl"] = df["dimension"].map({d: i for i, d in enumerate(MAIN_DIMENSIONS)})
    df["_net"] = df["network"].map(NETWORK_ORDER).fillna(9)
    sort = ["_lvl", "country", "_net"]
    if "week_start" in df.columns:
        sort = ["week_start"] + sort
    return df.sort_values(sort).drop(columns=["_lvl", "_net"])


def main_level_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows for Total, countries and country x network (no language/content splits)."""
    out = df[df["dimension"].isin(MAIN_DIMENSIONS)].copy()
    out.insert(0, "level", out["dimension"].map(LEVEL_LABELS))
    return _order_main(out)


def write_sheets(path: Path, sheets: dict[str, pd.DataFrame], highlight: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            format_sheet(xw.sheets[name], df, highlight=highlight)


def _info_frame(items: list[tuple[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(items, columns=["item", "value"])


def write_period_workbook(
    path: Path,
    period: pd.Series,
    period_kpis: pd.DataFrame,
    weekly: pd.DataFrame,
    watchlist: pd.DataFrame,
    manifest: dict,
    settings: dict,
) -> None:
    summary = main_level_rows(period_kpis)[SUMMARY_COLS]
    deep = period_kpis[~period_kpis["dimension"].isin(MAIN_DIMENSIONS)]
    deep = deep.sort_values(["dimension", "country", "network", "language_final",
                             "content_type"])[DEEP_DIVE_COLS]
    weekly_main = main_level_rows(weekly)[WEEKLY_COLS]
    flags = watchlist[FLAG_COLS]

    weeks = weekly_main["week_label"].drop_duplicates().tolist()
    week_span = f"{weeks[0]} to {weeks[-1]} ({len(weeks)} weeks)" if weeks else "none"
    info = _info_frame([
        ("period", period["period_label"]),
        ("period_id", period["period_id"]),
        ("granularity", period["granularity"]),
        ("start", period["start"].date().isoformat()),
        ("end", period["end"].date().isoformat()),
        ("days", int(period["n_days"])),
        ("ISO weeks in this period (Thursday rule)", week_span),
        ("flagged weeks (Total / country / country x network)", int(len(flags))),
        ("source export", manifest.get("source_path")),
        ("source export saved", manifest.get("source_mtime")),
        ("data up to (last complete day)", manifest.get("last_complete_day")),
        ("snapshot id", manifest.get("snapshot_id")),
        ("generated", pd.Timestamp.now().isoformat(timespec="seconds")),
        ("flag rule", f"|z| >= {settings['flag_z']} vs previous "
                      f"{settings['flag_window_weeks']} weeks "
                      f"(min {settings['flag_min_history_weeks']} weeks of history)"),
        ("low volume rule", f"weekly volume < {settings['low_volume_weekly']}; "
                            "periods scaled by days/7"),
        ("net_sentiment", "positive_ratio - negative_ratio (volume-weighted)"),
        ("*_vs_prev / *_vs_ly", "vs previous period / same period last year; "
                                "_pct = relative change, _pp = percentage points"),
        ("net_sentiment_rank", "rank of this period among all periods of the same "
                               "type for that cut (1 = best net sentiment)"),
        ("totals vs weeks", "Totals use exact calendar dates; the weekly view uses whole "
                            "ISO weeks, so weekly volumes do not sum exactly to the total."),
    ])
    write_sheets(path, {
        "summary": summary,
        "weekly": weekly_main,
        "flagged_weeks": flags,
        "deep_dive": deep,
        "info": info,
    })
