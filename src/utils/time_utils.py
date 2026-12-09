"""
Utility module for time-based filtering and date handling.

Provides reusable functions to:
    - Ensure datetime consistency
    - Filter datasets by date ranges

Usage:
    from src.utils.time_utils import filter_by_date

    df_filtered = filter_by_date(df, start_date, end_date)

Assumes:
    - Standardized datetime column (`date`) from preprocessing

Ensures consistent time filtering logic across all modules.
"""


# ------------------------------------------------------------------
# IMPORTS
# ------------------------------------------------------------------
import pandas as pd
from typing import Optional


# ------------------------------------------------------------------
# Ensure datetime
# ------------------------------------------------------------------
def ensure_datetime(
    df: pd.DataFrame,
    date_column: str = "date"
) -> pd.DataFrame:
    """
    Ensure date column is proper datetime format.
    """

    if date_column not in df.columns:
        raise ValueError(f"{date_column} not found in DataFrame")
    
    df = df.copy()

    df[date_column] = pd.to_datetime(
        df[date_column],
        errors="coerce"
    )

    return df


# ------------------------------------------------------------------
# Universal Date Filter
# ------------------------------------------------------------------
def filter_by_date(
    df: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    date_column: str = "date"
) -> pd.DataFrame:
    """
    Filter dataframe by date range.

    Parameters
    ----------
    start_date : str (YYYY-MM-DD)
    end_date   : str (YYYY-MM-DD)

    Returns
    -------
    Filtered DataFrame
    """

    df = ensure_datetime(df, date_column)

    start = pd.to_datetime(start_date, utc=True) if start_date else None
    end = pd.to_datetime(end_date, utc=True) if end_date else None

    if start is not None:
        df = df[df[date_column] >= start]

    if end is not None:
        df = df[df[date_column] <= end]

    return df


# ------------------------------------------------------------------
# Add Time Features
# ------------------------------------------------------------------
def add_time_features(
    df: pd.DataFrame,
    date_column: str = "date"
) -> pd.DataFrame:
    """
    Add ISO and calendar time features.
    """

    df = ensure_datetime(df, date_column)

    iso = df[date_column].dt.isocalendar()

    df["iso_year"] = iso.year
    df["iso_week"] = iso.week

    df["calendar_year"] = df[date_column].dt.year
    df["calendar_month"] = df[date_column].dt.month
    df["quarter"] = df[date_column].dt.quarter

    return df