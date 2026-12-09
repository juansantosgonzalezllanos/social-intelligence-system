"""
Period calendar for SIS reporting.

Defines the named reporting windows (monthly, bimonthly, quarterly, tertial,
halfyearly, yearly), their ids and folder names, and the ISO-week-to-period rule.

Period ids (sortable, used as folder names):
    monthly    2025-11
    bimonthly  2025-1112   (Nov-Dec)
    quarterly  2025-Q4
    tertial    2025-P3     (Sep-Dec; P1 Jan-Apr, P2 May-Aug)
    halfyearly 2025-H2     (Jul-Dec; H1 Jan-Jun)
    yearly     2025

Week rule:
    An ISO week (Monday-Sunday) belongs to the period that contains its
    Thursday. This is the ISO convention, so every week lands in exactly one
    period and weeks near a boundary go where most of their days are.
"""

from __future__ import annotations

from typing import Iterable

import pandas as pd

MONTHS_PER_PERIOD = {
    "monthly": 1,
    "bimonthly": 2,
    "quarterly": 3,
    "tertial": 4,
    "halfyearly": 6,
    "yearly": 12,
}

ALL_GRANULARITIES = tuple(MONTHS_PER_PERIOD)

_MONTH_ABBR = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]


def validate_granularities(granularities: Iterable[str]) -> list[str]:
    grans = list(granularities)
    unknown = [g for g in grans if g not in MONTHS_PER_PERIOD]
    if unknown:
        raise ValueError(
            f"Unknown reporting granularity {unknown}. "
            f"Allowed: {', '.join(ALL_GRANULARITIES)}"
        )
    return grans


def period_id_from_year_month(year: int, month: int, granularity: str) -> str:
    """Id of the period (of the given granularity) that contains year-month."""
    n = MONTHS_PER_PERIOD[granularity]
    k = (month - 1) // n + 1
    m1 = (k - 1) * n + 1
    m2 = m1 + n - 1
    if granularity == "monthly":
        return f"{year}-{month:02d}"
    if granularity == "bimonthly":
        return f"{year}-{m1:02d}{m2:02d}"
    if granularity == "quarterly":
        return f"{year}-Q{k}"
    if granularity == "tertial":
        return f"{year}-P{k}"
    if granularity == "halfyearly":
        return f"{year}-H{k}"
    return f"{year}"


def period_ids_for_dates(dates: pd.Series, granularity: str) -> pd.Series:
    """Vectorised period id for each date."""
    dates = pd.to_datetime(dates)
    n = MONTHS_PER_PERIOD[granularity]
    year = dates.dt.year.astype(int).astype(str)
    month = dates.dt.month.astype(int)
    k = (month - 1) // n + 1
    m1 = (k - 1) * n + 1
    m2 = m1 + n - 1
    if granularity == "monthly":
        return year + "-" + month.astype(str).str.zfill(2)
    if granularity == "bimonthly":
        return year + "-" + m1.astype(str).str.zfill(2) + m2.astype(str).str.zfill(2)
    if granularity == "quarterly":
        return year + "-Q" + k.astype(str)
    if granularity == "tertial":
        return year + "-P" + k.astype(str)
    if granularity == "halfyearly":
        return year + "-H" + k.astype(str)
    return year


def week_period_ids(week_starts: pd.Series, granularity: str) -> pd.Series:
    """Period id for ISO weeks, using the Thursday rule."""
    thursdays = pd.to_datetime(week_starts) + pd.Timedelta(days=3)
    return period_ids_for_dates(thursdays, granularity)


def _period_label(year: int, m1: int, m2: int, k: int, granularity: str) -> str:
    months = f"{_MONTH_ABBR[m1 - 1]}-{_MONTH_ABBR[m2 - 1]}"
    if granularity == "monthly":
        return f"{_MONTH_ABBR[m1 - 1]} {year}"
    if granularity == "bimonthly":
        return f"{months} {year}"
    if granularity == "quarterly":
        return f"Q{k} {year} ({months})"
    if granularity == "tertial":
        return f"P{k} {year} ({months})"
    if granularity == "halfyearly":
        return f"H{k} {year} ({months})"
    return f"{year}"


def build_period_calendar(
    granularities: Iterable[str],
    first_year: int,
    last_complete_day: pd.Timestamp,
) -> pd.DataFrame:
    """
    One row per COMPLETED period (end date <= last_complete_day) from
    first_year onwards, for every requested granularity.
    """
    grans = validate_granularities(granularities)
    last = pd.Timestamp(last_complete_day).normalize()
    rows = []
    for gran in grans:
        n = MONTHS_PER_PERIOD[gran]
        for year in range(int(first_year), last.year + 1):
            for k in range(1, 12 // n + 1):
                m1 = (k - 1) * n + 1
                m2 = m1 + n - 1
                start = pd.Timestamp(year=year, month=m1, day=1)
                end = pd.Timestamp(year=year, month=m2, day=1) + pd.offsets.MonthEnd(0)
                if end > last:
                    continue
                prev_m = m1 - n
                prev_year = year
                if prev_m < 1:
                    prev_m += 12
                    prev_year -= 1
                pid = period_id_from_year_month(year, m1, gran)
                rows.append({
                    "granularity": gran,
                    "period_id": pid,
                    "period_label": _period_label(year, m1, m2, k, gran),
                    "year": year,
                    "period_index": k,
                    "start": start,
                    "end": end,
                    "n_days": int((end - start).days) + 1,
                    "prev_period_id": period_id_from_year_month(prev_year, prev_m, gran),
                    "ly_period_id": period_id_from_year_month(year - 1, m1, gran),
                    "folder": f"{year}/{gran}/{pid}",
                })
    cols = [
        "granularity", "period_id", "period_label", "year", "period_index",
        "start", "end", "n_days", "prev_period_id", "ly_period_id", "folder",
    ]
    return pd.DataFrame(rows, columns=cols)
