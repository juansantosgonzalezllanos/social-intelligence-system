"""Data folders. Everything the pipeline reads or writes lives under DATA_ROOT
(config.py; default: ./data in the repository, which is git-ignored)."""

from __future__ import annotations

from pathlib import Path

from config import DATA_ROOT

REPO_ROOT = Path(__file__).resolve().parents[1]

# data/<name>: raw (input CSVs) · api (Engage master + watermark) · processed ·
#              outputs (KPI exports) · reporting (period reports) · wordclouds
FOLDERS = ("raw", "api", "processed", "outputs", "reporting", "wordclouds")


def data_root() -> Path:
    return Path(DATA_ROOT) if DATA_ROOT else REPO_ROOT / "data"


def data_dir(name: str, override=None) -> Path:
    p = Path(override) if override is not None else data_root() / name
    p.mkdir(parents=True, exist_ok=True)
    return p
