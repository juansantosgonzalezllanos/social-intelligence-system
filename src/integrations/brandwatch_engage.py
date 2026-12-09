"""
Brandwatch / Falcon Engage API integration.

Retrieves conversation exports from the Falcon Engage API and maintains
an incrementally-updated master CSV in data/api (git-ignored).

Key concepts
------------
Channel API vs Engage Export API
    The Channel API (POST /channels/v2/channels) lists your social profiles
    and their UUIDs. The Engage Export API (POST /engage/v2/exports) creates
    bulk conversation exports. Both use the same API key.

Exports are asynchronous
    POSTing to /engage/v2/exports only queues the job. You receive a UUID
    immediately and must poll GET /engage/v2/exports/{uuid} until the status
    field becomes "done" and a download URL appears. This can take seconds to
    several minutes depending on the date range.

UUIDs are not stable
    Every POST to the export endpoint generates a brand-new UUID. Do not store
    UUIDs as long-lived references: use the watermark timestamp instead.

Filtering strategy
    Network and channel filters are applied at export-creation time to limit
    export size. Fine-grained filters (language, country, brand authors) are
    applied in Python after download, consistent with existing SIS preprocessing.

Team-performance metrics excluded
    Only conversation content is exported. Agent SLAs, response-time metrics,
    and other team-performance data from Falcon Engage are intentionally
    excluded from this integration.

Column name compatibility
    After the first real run, verify that the API export column names match
    what the SIS preprocessing pipeline expects (see src/core/preprocessing.py:
    select_and_rename_columns). The manual Brandwatch export and the Falcon
    Engage API export may use different field names for the same data.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import requests


# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

BASE_URL = "https://api.falcon.io"
WATERMARK_FILENAME = "engage_watermark.json"
MASTER_FILENAME = "engage_conversations_master.csv"
API_KEY_FILENAME = "key.txt"

# Candidate column names for row-level deduplication, checked in order.
# The first one found in the downloaded CSV is used. If none match,
# full-row deduplication is applied as a fallback with a warning.
#
# IMPORTANT: "Conversation ID" is the conversation *thread* ID: shared by
# every comment/reply on the same post (one busy post had 5,095 rows under
# a single Conversation ID). It must never be the dedup key: doing so
# silently collapses every thread down to its single most-recent row and
# was confirmed to have discarded ~70% of historical rows in past runs.
# "Conversation item ID" is the true per-message unique identifier and
# must stay first in this list.
DEDUP_CANDIDATES = [
    "Conversation item ID", "Conversation ID",
    "id", "uuid", "message_id", "conversation_id", "comment_id", "content_id",
]

# Status strings are lowercased before comparison (see wait_for_export).
# Confirmed Falcon Engage API values (all uppercase in the API response):
#   Done:        "COMPLETED" → "completed"
#   In-progress: "IN_PROGRESS" → loop continues (confirmed); "QUEUED" likely too
#   Failed:      "FAILED", "ERROR", "CANCELLED"
_STATUS_DONE = {"done", "completed", "finished"}
_STATUS_FAILED = {"failed", "error", "cancelled"}


# ------------------------------------------------------------------
# API key
# ------------------------------------------------------------------

def get_api_key(api_folder: Path) -> str:
    """
    Load the Falcon/Brandwatch API key.

    Primary source: ``{api_folder}/key.txt`` (git-ignored). In a team setup
    the API folder can sit on a shared drive so nobody configures a key per
    machine (set BRANDWATCH_API_BASE_FOLDER in config.py).

    Fallback: FALCON_API_KEY environment variable (useful for CI/CD).

    The key is stripped of surrounding whitespace and newlines before use.
    """
    key_path = api_folder / API_KEY_FILENAME
    if key_path.exists():
        key = key_path.read_text(encoding="utf-8").strip()
        if key:
            return key

    # Fallback to environment variable
    key = os.environ.get("FALCON_API_KEY", "").strip()
    if key:
        return key

    raise EnvironmentError(
        f"Falcon API key not found.\n\n"
        f"Primary location checked: {key_path}\n"
        f"Fallback checked: FALCON_API_KEY environment variable\n\n"
        f"Ensure that:\n"
        f"  - '{API_KEY_FILENAME}' exists in the API folder, or\n"
        f"  - FALCON_API_KEY is set as an environment variable"
    )


# ------------------------------------------------------------------
# Path resolution
# ------------------------------------------------------------------

def resolve_api_base_folder(override: Optional[Path] = None) -> Path:
    """
    Resolve the folder where all API data lives (default: data/api).

    Parameters
    ----------
    override:
        Pass an explicit Path to skip auto-resolution. Set via
        BRANDWATCH_API_BASE_FOLDER in config.py.
    """
    from src.paths import data_dir
    folder = data_dir("api", override)

    if not folder.exists():
        raise FileNotFoundError(
            f"API data folder not found at:\n{folder}\n\n"
            "Check that:\n"
            "  - DATA_ROOT in config.py points to an existing folder\n"
            "  - You can override the path via BRANDWATCH_API_BASE_FOLDER in config.py"
        )
    return folder


# ------------------------------------------------------------------
# Watermark
# ------------------------------------------------------------------

def read_watermark(api_folder: Path) -> Optional[datetime]:
    """
    Return the last successful extraction timestamp, or None if no watermark exists.

    Stored as ISO 8601 UTC so it is human-readable and unambiguous.
    """
    watermark_path = api_folder / WATERMARK_FILENAME
    if not watermark_path.exists():
        return None
    with open(watermark_path, encoding="utf-8") as f:
        data = json.load(f)
    ts = data.get("last_successful_extraction")
    if not ts:
        return None
    parsed = datetime.fromisoformat(ts)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def save_watermark(api_folder: Path, timestamp: datetime) -> None:
    """
    Persist the extraction end timestamp to the watermark file.

    Only call this after the incremental CSV has been downloaded AND the
    master CSV has been successfully written: never before, so that a
    mid-run failure leaves the watermark pointing to the last clean state.
    """
    watermark_path = api_folder / WATERMARK_FILENAME
    payload = {
        "last_successful_extraction": timestamp.isoformat(),
        "updated_at": datetime.now(tz=timezone.utc).isoformat(),
    }
    with open(watermark_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Watermark saved: {timestamp.isoformat()}")


# ------------------------------------------------------------------
# Channel API
# ------------------------------------------------------------------

def get_channels(session: requests.Session, api_key: str) -> list[dict]:
    """
    Retrieve all Falcon Engage channels (social profiles) and their UUIDs.

    The Channel V2 API requires a POST with a responseFields body. Returns
    id, name, and networkType for each channel. Filter the result by name
    to match ALLOWED_CHANNELS from config.py.

    Use the 'id' field when restricting an export to specific channels
    via BRANDWATCH_CHANNEL_UUIDS in config.py.
    """
    url = f"{BASE_URL}/channels/v2/channels"
    body = {"responseFields": ["id", "name", "networkType"]}
    resp = session.post(url, params={"apikey": api_key}, json=body, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    # API returns {"items": [...]}; fall back to "data" or bare list for resilience
    channels: list[dict] = (
        data.get("items", data.get("data", [])) if isinstance(data, dict) else data
    )
    print(f"Retrieved {len(channels)} channel(s)")
    return channels


# ------------------------------------------------------------------
# Engage Export API
# ------------------------------------------------------------------

def create_engage_export(
    session: requests.Session,
    api_key: str,
    date_from: datetime,
    date_to: datetime,
    networks: list[str],
    content_types: list[str],
    channel_uuids: Optional[list[str]] = None,
) -> str:
    """
    Queue an asynchronous Engage conversation export and return its UUID.

    The export covers all conversations in [date_from, date_to] matching
    the given networks and content types. Pass channel_uuids to restrict
    to specific social profiles; omit to include all channels.

    The returned UUID is valid only for this export request. Pass it to
    wait_for_export() to poll for completion.
    """
    url = f"{BASE_URL}/engage/v2/exports"
    payload: dict = {
        "startDate": date_from.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        "endDate": date_to.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        "networks": networks,
        "types": content_types,
    }
    if channel_uuids:
        payload["channels"] = channel_uuids

    resp = session.post(url, params={"apikey": api_key}, json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    uuid: Optional[str] = data.get("uuid") or data.get("id")
    if not uuid:
        raise ValueError(
            f"Export creation succeeded but no UUID was returned.\n"
            f"Full response: {data}\n\n"
            "Verify the UUID field name in the Falcon API docs and update "
            "create_engage_export() if needed."
        )
    print(f"Export queued, UUID: {uuid}")
    return uuid


def get_engage_export(session: requests.Session, api_key: str, uuid: str) -> dict:
    """
    Retrieve current status and metadata of an export by UUID.

    Poll this until status is in _STATUS_DONE. The response contains the
    download URL once the export is complete.
    """
    url = f"{BASE_URL}/engage/v2/exports/{uuid}"
    resp = session.get(url, params={"apikey": api_key}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def wait_for_export(
    session: requests.Session,
    api_key: str,
    uuid: str,
    poll_interval_seconds: int = 60,
    max_attempts: int = 480,
) -> str:
    """
    Poll the export until ready, then return the download URL.

    Parameters
    ----------
    poll_interval_seconds:
        Seconds between status checks. Default 60 s.
    max_attempts:
        Maximum polls before giving up. Default 480 × 60 s = 8 hours.
        Large historical exports (e.g. 3+ years) can take several hours.
        Adjust via BRANDWATCH_POLL_INTERVAL_SECONDS / BRANDWATCH_MAX_POLL_ATTEMPTS
        in config.py.

    Raises
    ------
    RuntimeError
        If the export fails, is cancelled, or exceeds max_attempts.
    """
    timeout_minutes = (max_attempts * poll_interval_seconds) / 60
    print(f"Polling export {uuid} (up to {timeout_minutes:.0f} min)...")

    for attempt in range(1, max_attempts + 1):
        data = get_engage_export(session, api_key, uuid)
        raw_status = data.get("status", "")
        status = str(raw_status).lower()
        print(f"  [{attempt}/{max_attempts}] status={raw_status!r}")

        if status in _STATUS_DONE:
            # Confirmed field name is "url"; others kept as fallbacks
            download_url: Optional[str] = (
                data.get("url")
                or data.get("downloadUrl")
                or data.get("download_url")
                or data.get("fileUrl")
            )
            if not download_url:
                raise ValueError(
                    f"Export {uuid} is done but no download URL found.\n"
                    f"Full response: {data}\n\n"
                    "Check the Falcon API docs for the download URL field name."
                )
            print("Export ready.")
            return download_url

        if status in _STATUS_FAILED:
            raise RuntimeError(
                f"Export {uuid} ended with status '{status}'.\nFull response: {data}"
            )

        time.sleep(poll_interval_seconds)

    raise RuntimeError(
        f"Export {uuid} did not complete after {max_attempts} attempts "
        f"({timeout_minutes:.0f} min). "
        "To extend the timeout, increase BRANDWATCH_MAX_POLL_ATTEMPTS or "
        "BRANDWATCH_POLL_INTERVAL_SECONDS in config.py."
    )


# ------------------------------------------------------------------
# Download
# ------------------------------------------------------------------

def download_export_csv(
    session: requests.Session,
    download_url: str,
    dest_path: Path,
) -> Path:
    """
    Stream the export CSV to dest_path.

    Streams in chunks to handle large exports without loading the full
    file into memory. Validates that the file is non-empty after download.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading → {dest_path.name} ...")

    with session.get(download_url, stream=True, timeout=(30, None)) as resp:
        resp.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65_536):
                f.write(chunk)

    size_kb = dest_path.stat().st_size / 1024 if dest_path.exists() else 0
    if size_kb == 0:
        raise ValueError(
            f"Downloaded file is empty: {dest_path}\n"
            "The export may have produced no results for the given date range and filters."
        )
    print(f"Downloaded {size_kb:.1f} KB")
    return dest_path


# ------------------------------------------------------------------
# Master CSV management
# ------------------------------------------------------------------

def _read_csv_auto(path: Path) -> pd.DataFrame:
    """
    Read a Falcon Engage export CSV.

    Uses an explicit comma separator with index_col=False. Without
    index_col=False, pandas silently treats any row with MORE fields than
    the header as having an implicit leading index column and drops the
    first value: shifting every other field left by one. This happened in
    practice when Falcon added a new leading "network platform" column to
    export rows without updating the CSV header to match (header stayed at
    28 names, rows carried 29 fields), corrupting every ingested row until
    caught. index_col=False disables that guessing so a header/row-length
    mismatch surfaces as clearly-wrong data (an extra unnamed trailing
    column) instead of silently shifting everything.
    """
    df = pd.read_csv(
        path,
        dtype=str,
        encoding="utf-8-sig",
        sep=",",
        index_col=False,
    )

    # Defensive check: if the file's actual field count doesn't match the
    # header, pandas' behavior can still be surprising. Fail loudly rather
    # than risk silently misaligned columns reaching the master CSV.
    with open(path, encoding="utf-8-sig", newline="") as f:
        import csv as _csv

        reader = _csv.reader(f)
        header_len = len(next(reader))
        first_row = next(reader, None)
        if first_row is not None and len(first_row) not in (header_len, header_len + 1):
            raise ValueError(
                f"Unexpected column count in {path.name}: header has "
                f"{header_len} columns but first data row has {len(first_row)}. "
                "Falcon's export schema may have changed again: inspect the "
                "file manually before ingesting."
            )

    return df


def append_to_master(incremental_path: Path, master_path: Path) -> None:
    """
    Append the incremental export to the master CSV and deduplicate.

    Uses the first matching column from DEDUP_CANDIDATES as the unique key.
    Falls back to full-row deduplication with a warning if no ID column is found.

    Saves with sep=";" to match the Brandwatch manual export format so the
    existing load_raw_data() in src/core/preprocessing.py works unchanged.
    """
    new_df = _read_csv_auto(incremental_path)
    print(f"Incremental rows: {len(new_df)}")

    if master_path.exists() and master_path.stat().st_size > 0:
        master_df = pd.read_csv(master_path, dtype=str, encoding="utf-8-sig", sep=";", index_col=False)
        print(f"Existing master rows: {len(master_df)}")
        combined = pd.concat([master_df, new_df], ignore_index=True)
        del master_df, new_df
    else:
        combined = new_df
        master_path.parent.mkdir(parents=True, exist_ok=True)

    before = len(combined)
    dedup_col = next((c for c in DEDUP_CANDIDATES if c in combined.columns), None)

    if dedup_col:
        combined = combined.drop_duplicates(subset=[dedup_col], keep="last")
        print(f"Deduplicated on '{dedup_col}': {before} → {len(combined)} rows")
    else:
        print(
            f"WARNING: No unique ID column found.\n"
            f"  Checked: {DEDUP_CANDIDATES}\n"
            f"  Available columns: {list(combined.columns)}\n"
            f"  Using full-row deduplication as fallback.\n"
            f"  Once the correct ID column is known, add it to DEDUP_CANDIDATES "
            f"in src/integrations/brandwatch_engage.py."
        )
        combined = combined.drop_duplicates(keep="last")
        print(f"Full-row dedup: {before} → {len(combined)} rows")

    combined.to_csv(master_path, index=False, encoding="utf-8-sig", sep=";")
    print(f"Master saved: {len(combined)} rows → {master_path}")


# ------------------------------------------------------------------
# Top-level orchestration
# ------------------------------------------------------------------

def run_engage_ingestion(
    *,
    historical_start_date: Optional[str] = None,
    networks: list[str],
    content_types: list[str],
    channel_uuids: Optional[list[str]] = None,
    buffer_hours: int = 2,
    api_base_folder: Optional[Path] = None,
    poll_interval_seconds: int = 60,
    max_poll_attempts: int = 480,
) -> Path:
    """
    Run a full Brandwatch/Falcon Engage ingestion cycle.

    First run (no watermark)
        Performs a historical load from historical_start_date to now.
        Requires BRANDWATCH_HISTORICAL_START_DATE to be set in config.py.

    Subsequent runs
        Performs an incremental refresh from (last_watermark - buffer_hours) to now.
        The overlap buffer catches late-arriving or updated records.

    The watermark is updated only after both the incremental CSV and the
    master CSV have been successfully written. A mid-run failure leaves the
    watermark pointing to the last clean state.

    Returns
    -------
    Path
        Path to the master CSV, ready to pass as INPUT_FILE to the
        SIS preprocessing pipeline.
    """
    api_folder = resolve_api_base_folder(api_base_folder)
    incremental_folder = api_folder / "Incremental Data"
    master_path = api_folder / "Master Data" / MASTER_FILENAME

    api_key = get_api_key(api_folder)
    now = datetime.now(tz=timezone.utc)

    # ── Determine date window ──────────────────────────────────────
    watermark = read_watermark(api_folder)

    if watermark is None:
        if not historical_start_date:
            raise ValueError(
                "No watermark found and BRANDWATCH_HISTORICAL_START_DATE is not set.\n\n"
                "For the first run, set a start date in config.py:\n"
                "  BRANDWATCH_HISTORICAL_START_DATE = '2024-01-01'\n\n"
                "This tells the pipeline where to begin the initial historical load."
            )
        parsed = datetime.fromisoformat(historical_start_date)
        date_from = parsed.astimezone(timezone.utc) if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
        print(f"First historical load: {date_from.date()} → {now.date()}")
    else:
        date_from = watermark - timedelta(hours=buffer_hours)
        print(
            f"Incremental refresh: {date_from.isoformat()} → {now.isoformat()} "
            f"({buffer_hours}h overlap)"
        )

    date_to = now

    # ── Incremental file path ──────────────────────────────────────
    ts_from = date_from.strftime("%Y%m%d_%H%M%S")
    ts_to = date_to.strftime("%Y%m%d_%H%M%S")
    incremental_path = incremental_folder / f"engage_export_from_{ts_from}_to_{ts_to}.csv"

    # ── API flow ───────────────────────────────────────────────────
    with requests.Session() as session:
        print("\n── Create export ─────────────────────────────────────")
        uuid = create_engage_export(
            session,
            api_key,
            date_from=date_from,
            date_to=date_to,
            networks=networks,
            content_types=content_types,
            channel_uuids=channel_uuids,
        )

        print("\n── Wait for export ───────────────────────────────────")
        download_url = wait_for_export(
            session,
            api_key,
            uuid,
            poll_interval_seconds=poll_interval_seconds,
            max_attempts=max_poll_attempts,
        )

        print("\n── Download ──────────────────────────────────────────")
        download_export_csv(session, download_url, incremental_path)

    # ── Append + deduplicate into master ──────────────────────────
    print("\n── Update master CSV ─────────────────────────────────────")
    append_to_master(incremental_path, master_path)

    # ── Watermark: only after full success ───────────────────────
    save_watermark(api_folder, date_to)

    print(f"\nIngestion complete. Master CSV: {master_path}")
    return master_path
