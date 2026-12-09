"""Shared pytest setup: repository root on sys.path, markers and opt-in flags.

Markers
    integration  needs a KPI export from a sample run (skipped when it is missing)
    models       downloads Hugging Face models (skipped unless --run-models)
"""
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def pytest_addoption(parser):
    parser.addoption("--run-models", action="store_true", default=False,
                     help="run tests that download and run the Hugging Face models")
    parser.addoption("--kpi-export", action="store", default=None,
                     help="KPI export for the reporting integration tests "
                          "(default: the sample run's brand_health_time_kpis.xlsx)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-models"):
        return
    skip = pytest.mark.skip(reason="needs the Hugging Face models: run with --run-models")
    for item in items:
        if "models" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT
