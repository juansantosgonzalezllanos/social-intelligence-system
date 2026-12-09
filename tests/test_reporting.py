"""Reporting tests.

Synthetic (seconds): period ids, the ISO-week Thursday rule, completed-period
calendar, volume-weighted ratio rebuild, week flags, notes.md parsing/protection.

Integration (marked ``integration``, skipped until a KPI export exists): on the
GLOBAL KPI export of a sample run (read-only), the daily rows must rebuild the
export's own W/M/Y rows exactly, a full reporting run into a temp folder must
write one workbook per completed period, and the yearly decks must build.

    pytest tests/test_reporting.py
    pytest tests/test_reporting.py --kpi-export path/to/brand_health_time_kpis.xlsx
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.reporting.checks import check_rollups
from src.reporting.kpis import build_period_kpis
from src.reporting.notes import ensure_notes, notes_template, parse_notes
from src.reporting.periods import build_period_calendar, period_id_from_year_month, week_period_ids
from src.reporting.runner import run_reporting
from src.reporting.snapshot import REQUIRED_COLUMNS
from src.reporting.weekly import add_week_flags


# ── Synthetic tests ──────────────────────────────────────────────────────────
def test_period_ids():
    assert period_id_from_year_month(2025, 11, "monthly") == "2025-11"
    assert period_id_from_year_month(2025, 11, "bimonthly") == "2025-1112"
    assert period_id_from_year_month(2025, 1, "bimonthly") == "2025-0102"
    assert period_id_from_year_month(2025, 11, "quarterly") == "2025-Q4"
    assert period_id_from_year_month(2025, 5, "tertial") == "2025-P2"
    assert period_id_from_year_month(2025, 9, "tertial") == "2025-P3"
    assert period_id_from_year_month(2025, 6, "halfyearly") == "2025-H1"
    assert period_id_from_year_month(2025, 7, "halfyearly") == "2025-H2"
    assert period_id_from_year_month(2025, 3, "yearly") == "2025"


def test_thursday_rule():
    weeks = pd.Series(pd.to_datetime([
        "2025-12-29",  # Thu 2026-01-01 -> Jan 2026
        "2026-04-27",  # Thu 2026-04-30 -> Apr 2026
        "2026-06-29",  # Thu 2026-07-02 -> Jul 2026
    ]))
    assert week_period_ids(weeks, "monthly").tolist() == ["2026-01", "2026-04", "2026-07"]
    assert week_period_ids(weeks, "yearly").tolist() == ["2026", "2026", "2026"]
    assert week_period_ids(weeks, "tertial").tolist() == ["2026-P1", "2026-P1", "2026-P2"]
    assert week_period_ids(weeks, "halfyearly").tolist() == ["2026-H1", "2026-H1", "2026-H2"]  # Thu 2 Jul -> H2


def test_calendar_completed_only():
    cal = build_period_calendar(["monthly", "bimonthly", "yearly"], 2025, pd.Timestamp("2026-09-13"))
    ids = set(cal["period_id"])
    assert "2026-08" in ids and "2026-09" not in ids
    assert "2026-0708" in ids and "2026-0910" not in ids
    assert "2025" in ids and "2026" not in ids
    row = cal[cal["period_id"] == "2026-0102"].iloc[0]
    assert row["prev_period_id"] == "2025-1112" and row["ly_period_id"] == "2025-0102"
    half = build_period_calendar(["halfyearly"], 2025, pd.Timestamp("2026-09-13"))
    assert half["period_id"].tolist() == ["2025-H1", "2025-H2", "2026-H1"]   # 2026-H2 not complete
    h = half.set_index("period_id").loc["2026-H1"]
    assert h["prev_period_id"] == "2025-H2" and h["ly_period_id"] == "2025-H1"
    assert h["period_label"] == "H1 2026 (Jan-Jun)" and h["folder"] == "2026/halfyearly/2026-H1"


def _synthetic_daily():
    # Two days, one cut: 10 rows at 50% positive, 30 rows at 10% positive.
    base = {c: "ALL" for c in ["country", "language_final", "network", "content_type"]}
    rows = []
    for day, vol, pos, neg in (("2025-01-01", 10, 0.5, 0.1), ("2025-01-02", 30, 0.1, 0.3)):
        rows.append({**base, "frequency": "D", "dimension": "global",
                     "period_start": pd.Timestamp(day), "volume": vol,
                     "positive_ratio": pos, "negative_ratio": neg,
                     "neutral_ratio": 1 - pos - neg, "emotional_intensity": 0.5})
    return pd.DataFrame(rows)


def test_weighted_rebuild():
    cal = build_period_calendar(["monthly"], 2025, pd.Timestamp("2025-01-31"))
    kp = build_period_kpis(_synthetic_daily(), cal, low_volume_weekly=50)
    r = kp[kp["period_id"] == "2025-01"].iloc[0]
    assert r["volume"] == 40
    assert np.isclose(r["positive_ratio"], (5 + 3) / 40)      # not the mean of 0.5 and 0.1
    assert np.isclose(r["net_sentiment"], (8 - 10) / 40)
    assert bool(r["low_volume"])                               # 40 < 50 * 31 / 7


def test_week_flags():
    weeks = pd.date_range("2025-01-06", periods=30, freq="7D")
    rng = np.random.default_rng(0)
    ns = 0.4 + rng.normal(0, 0.02, len(weeks))
    ns[-1] = 0.0  # a clear negative week
    w = pd.DataFrame({
        "week_start": weeks, "dimension": "country", "country": "SPAIN",
        "language_final": "ALL", "network": "ALL", "content_type": "ALL",
        "net_sentiment": ns, "volume": 200,
    })
    f = add_week_flags(w, ["country"], z_threshold=1.5, window_weeks=26, min_history_weeks=8)
    assert f["flag_sentiment"].iloc[-1] == "negative"
    assert (f["flag_sentiment"].iloc[:8] == "").all()          # not enough history yet


def test_notes(tmp_path):
    period = pd.Series({"period_label": "Aug 2026", "granularity": "monthly",
                        "start": pd.Timestamp("2026-08-01"), "end": pd.Timestamp("2026-08-31")})
    empty = pd.DataFrame(columns=["week_start"])
    p = tmp_path / "notes_test.md"
    p.write_text(notes_template(period, empty), encoding="utf-8")
    assert parse_notes(p) == {}                                   # untouched template -> nothing
    txt = p.read_text(encoding="utf-8").replace("## Takeaways\n- ", "## Takeaways\n- Strong August")
    txt = txt.replace("## Spain\n- ", "## Spain\n- W33 creator post went viral = very positive")
    p.write_text(txt, encoding="utf-8")
    n = parse_notes(p)
    assert n == {"takeaways": ["Strong August"], "SPAIN": ["W33 creator post went viral = very positive"]}, n
    assert ensure_notes(p, period, empty) == "kept"               # user text is never overwritten
    p.unlink()


# ── Integration: real KPI export from a sample run ───────────────────────────
@pytest.fixture(scope="module")
def kpi_export(request, repo_root) -> Path:
    opt = request.config.getoption("--kpi-export")
    path = Path(opt) if opt else (repo_root / "data" / "outputs" / "global" / "brand_health"
                                  / "GLOBAL" / "brand_health_time_kpis.xlsx")
    if not path.exists():
        pytest.skip(f"no KPI export at {path}: run `python main.py` (RUN_MODE = \"sample\") first")
    return path


@pytest.fixture(scope="module")
def reporting_run(kpi_export, tmp_path_factory):
    """All periods, Excel only (decks are slow to write; a sample is tested below)."""
    root = tmp_path_factory.mktemp("reporting")
    manifest = run_reporting(kpi_export_path=kpi_export, reporting_root=root, build_ppt=False)
    return root, manifest


@pytest.mark.integration
def test_daily_rows_rebuild_wmy_exactly(reporting_run):
    root, _ = reporting_run
    snap = sorted((root / "_snapshots").glob("*.pkl.gz"))[-1]
    df = pd.read_pickle(snap, compression="gzip")
    assert all(c in df.columns for c in REQUIRED_COLUMNS)
    res = check_rollups(df)
    assert res["ok"].all(), res.to_string()


@pytest.mark.integration
def test_one_workbook_per_completed_period(reporting_run):
    root, m = reporting_run
    files = list(root.glob("*/*/*/SIS_*_data.xlsx"))
    assert len(files) == m["periods_in_scope"], (len(files), m["periods_in_scope"])
    assert (root / "_history" / "SIS_history.xlsx").exists()
    sample = pd.read_excel(files[0], sheet_name="summary")
    assert "Total" in set(sample["level"])


@pytest.mark.integration
def test_yearly_decks_build(reporting_run, kpi_export):
    """Yearly decks only, reusing the cached snapshot and existing workbooks."""
    from pptx import Presentation
    root, _ = reporting_run
    m = run_reporting(kpi_export_path=kpi_export, reporting_root=root,
                      granularities=["yearly"], build_ppt=True, ppt_contact="test")
    decks = list(root.glob("*/yearly/*/SIS_*_report.pptx"))
    assert m["decks_written"] == len(decks) == m["periods_in_scope"] > 0, (m["decks_written"], len(decks))
    assert len(Presentation(str(decks[-1])).slides) >= 12
