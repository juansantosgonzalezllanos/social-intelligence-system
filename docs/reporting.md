# Reporting: periods, KPIs and weekly flags

`src/reporting/` turns the GLOBAL KPI export into one folder per reporting period. It runs at the end of every pipeline run (`RUN_REPORTING = True`) and takes about a minute on its own (`RUN_MODE = "report"`).

## Steps

| Step | File | What it does |
|---|---|---|
| Snapshot | `snapshot.py` | Reads the export once per version (cached as `_snapshots/kpis_<mtime>_<size>.pkl.gz`); never writes it |
| Rollup check | `checks.py` | Daily rows must rebuild the export's W, M and Y rows exactly, otherwise the run stops |
| Periods | `periods.py` | Period ids, previous and last-year periods, completed periods only |
| Period KPIs | `kpis.py` | Ratios rebuilt from counts of daily rows, comparisons, history rank |
| Weeks | `weekly.py` | Weekly series, z-score flags, volume spikes, watchlist |
| Workbooks | `workbook.py` | `SIS_<period>_data.xlsx` and `_history/SIS_history.xlsx` |
| Notes | `notes.py` | `notes.md` per period for the analyst's takeaways |
| Deck | `deck.py`, `theme.py` | `SIS_<period>_report.pptx` with native, editable charts |

## Periods

| Granularity | Example id | Definition |
|---|---|---|
| monthly | `2025-11` | calendar month |
| bimonthly | `2025-1112` | Jan-Feb, Mar-Apr, ... |
| quarterly | `2025-Q4` | calendar quarter |
| tertial | `2025-P3` | P1 Jan-Apr, P2 May-Aug, P3 Sep-Dec |
| halfyearly | `2025-H2` | H1 Jan-Jun, H2 Jul-Dec |
| yearly | `2025` | calendar year |

Only completed periods are reported; the newest day in the export is treated as partial.

## Exact KPIs for any window

Ratios cannot be averaged across days without weighting. Each period KPI is rebuilt from counts: `positive = positive_ratio × volume` summed over the period's daily rows, divided by the summed volume. That makes every window exact, whatever its length. `unique_conversations` is not additive across days and is left out of period tables.

Comparisons: previous period (`*_vs_prev_*`), same period last year (`*_vs_ly_*`) and the rank of the period's net sentiment in its own history. Suffix `_pct` = relative change, `_pp` = percentage points.

## Weekly flags

- Weeks are ISO weeks (Monday to Sunday); a week belongs to the period that contains its Thursday.
- For each cut in `REPORTING_FLAG_DIMENSIONS` (total, country, country × network), weekly net sentiment is compared with the previous `REPORTING_FLAG_WINDOW_WEEKS` (26) weeks of the same cut. A week with |z| ≥ `REPORTING_FLAG_Z` (1.5) is flagged negative or positive, once there are at least 8 weeks of history.
- Volume spikes (upward z on volume) are reported as context, not as flags.
- Low volume (< `REPORTING_LOW_VOLUME_WEEKLY` interactions a week, scaled by days / 7 for periods) is flagged in orange. Numbers are never hidden.

## Period deck

Same storyline for every period type: cover, headline (KPI tiles, rule-based "what the data says", the analyst's takeaways), scorecard by country × network, total weekly trend with its normal range and flagged weeks, month by month (periods longer than a month), watchlist, one slide per market, the same period across years, appendix (content-type mix, methodology), closing slide.

On the scorecard a big number turns green or red when it is in the top or bottom 25% of that cut's own history; the arrow shows the change against the same period last year, or the previous period when there is no year-earlier data.

The slides are drawn in code by `theme.py` (no template file), so the decks are light and the look is changed in one place.

## notes.md

Created once per period with the headings `## Takeaways`, `## Total` and one per market; bullets under them are copied into the deck. A `## Flagged weeks` checklist is for the social media team and stays out of the deck. While a file is untouched it follows the template; once the analyst writes in it, the generator never changes it, and a newer `notes.md` triggers a rebuild of that period's deck.

`REPORTING_REBUILD = "new"` builds only periods without a workbook (what was presented stays as presented); `"all"` rebuilds every period.
