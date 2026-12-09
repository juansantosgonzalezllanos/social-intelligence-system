"""
notes.md: the analyst's file per period.

The generator creates it once from a template and afterwards only reads it.
Bullets under these headings are copied into the period deck:

    ## Takeaways         -> headline slide
    ## Total         -> weekly trend slide
    ## UK&IE / ## Spain / ## Italy / ## France -> that country's slide

The "Flagged weeks" checklist is for you and the social media team and is
not copied into the deck. A notes.md that is still untouched (only empty
bullets and unticked checklist items) is refreshed to the current template.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

COUNTRIES = ["UK&IE", "SPAIN", "ITALY", "FRANCE"]
COUNTRY_LABELS = {"UK&IE": "UK&IE", "SPAIN": "Spain", "ITALY": "Italy",
                  "FRANCE": "France", "ALL": "Total"}
SECTION_KEYS = {"takeaways": "takeaways", "total": "ALL", "week notes": "ALL",
                **{COUNTRY_LABELS[c].lower(): c for c in COUNTRIES}}
_PLACEHOLDER = re.compile(r"^\s*(-\s*)?(w\.\.:?)?\s*$", re.I)


def _flag_lines(watchlist: pd.DataFrame) -> list[str]:
    if watchlist.empty:
        return ["- none"]
    lines = []
    for _, r in watchlist.sort_values("week_start").iterrows():
        if r["level"] == "Total":
            where = "Total"
        elif r["network"] == "ALL":
            where = COUNTRY_LABELS.get(r["country"], r["country"])
        else:
            where = f"{COUNTRY_LABELS.get(r['country'], r['country'])} {r['network']}"
        low = " (low volume)" if bool(r["low_volume"]) else ""
        lines.append(
            f"- [ ] {r['week_label']} | {where} | {r['flag_sentiment']} | "
            f"net {r['net_sentiment']:.0%} vs normal {r['ns_baseline']:.0%} "
            f"(z {r['ns_z']:+.1f}) | volume {int(r['volume'])}{low}"
        )
    return lines


def notes_template(period: pd.Series, watchlist: pd.DataFrame) -> str:
    lines = [
        f"# SIS notes: {period['period_label']} ({period['granularity']})",
        "",
        f"Period {period['start'].date()} to {period['end'].date()}.",
        "This file is yours: once you write in it, the generator never changes it.",
        "Bullets under the headings below go into the PowerPoint; the deck is rebuilt",
        "automatically on the next reporting run after you save this file.",
        "",
        "## Takeaways",
        "- ",
        "",
        "## Total",
        "- ",
        "",
    ]
    for c in COUNTRIES:
        lines += [f"## {COUNTRY_LABELS[c]}", "- ", ""]
    lines += ["## Flagged weeks to check with the social media team"]
    lines += _flag_lines(watchlist)
    lines.append("")
    return "\n".join(lines)


def parse_notes(path: Path) -> dict[str, list[str]]:
    """Return {"takeaways": [...], "ALL": [...], "SPAIN": [...], ...} (non-empty bullets only)."""
    out: dict[str, list[str]] = {}
    if not path.exists():
        return out
    key = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if line.startswith("## "):
            key = SECTION_KEYS.get(line[3:].strip().lower())
            continue
        if key is None or not line.lstrip().startswith("-"):
            continue
        text = line.lstrip()[1:].strip()
        if not text or _PLACEHOLDER.match(line) or text.startswith("[ ]") or text.startswith("[x]"):
            continue
        out.setdefault(key, []).append(text)
    return out


def _is_untouched(text: str) -> bool:
    for raw in text.splitlines():
        line = raw.strip()
        if not line.startswith("-"):
            continue
        body = line[1:].strip()
        if body.startswith("[x]") or body.startswith("[X]"):
            return False
        if body.startswith("[ ]") or body == "none":
            continue
        if not _PLACEHOLDER.match(line):
            return False
    return True


def ensure_notes(path: Path, period: pd.Series, watchlist: pd.DataFrame) -> str:
    """Create notes.md, or refresh it if untouched. Returns 'created', 'refreshed' or 'kept'."""
    new = notes_template(period, watchlist)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(new, encoding="utf-8")
        return "created"
    old = path.read_text(encoding="utf-8")
    if old != new and _is_untouched(old):
        path.write_text(new, encoding="utf-8")
        return "refreshed"
    return "kept"
