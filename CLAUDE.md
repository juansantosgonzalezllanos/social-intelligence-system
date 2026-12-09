# CLAUDE.md

Guidance for Claude Code when working in this repository. Human-facing documentation is in `README.md` and `docs/`.

## Project

SIS (Social Intelligence System) turns social media conversations in the Brandwatch Engage export format into multilingual sentiment, period KPI reports with weekly flags, and per-period word clouds with LLM-written stories. The brand is a setting (`BRAND_NAME` in `config.py`); the repository ships with sample data (`scripts/`).

## Commands

```bash
pip install -r requirements.txt
python scripts/download_public_data.py && python scripts/make_sample_data.py
python main.py                 # RUN_MODE in config.py
pytest                         # unit tests, seconds, no models (what CI runs)
pytest --run-models            # also preprocessing end to end (downloads models)
python scripts/evaluate_sentiment.py     # after a sample run: test-split metrics
python scripts/calibrate_thresholds.py   # label rule check: fit on val, compare on test
```

## Rules

- `config.py` is the only user-facing settings file; `main.py` only wires stages. Never move settings into `main.py`.
- All data lives under `DATA_ROOT` (`src/paths.py`), never in the repository. Do not commit anything from `data/` except `data/sample/`.
- Deduplicate messages on `conversation_item_id`. `conversation_id` is the thread id: deduplicating on it collapses every comment under a post into one row.
- `BRANDWATCH_ALLOWED_NETWORKS` / `BRANDWATCH_CONTENT_TYPES` are the same objects as the preprocessing filters on purpose; keep them shared.
- Reporting never writes the KPI export and stops if the rollup check fails. Do not weaken that check to make a run pass.
- Python never writes `story.md` and never overwrites `concepts_review.csv`; those are the LLM/analyst's files.
- Everything an LLM reads goes through `text.mask_pii` first.
- The sentiment label rule and thresholds live in `src/core/sentiment_rules.py` (no torch, unit-tested). After changing a model, the rule or a threshold, run once with `FORCE_FULL_PREPROCESSING = True`.
- Never evaluate or calibrate on the sample's train split: the Cardiff models were fine-tuned on it. Fit on val, report test.
- Slides are drawn by `src/reporting/theme.py`; change the look there, not in `deck.py` or `slide.py`.

## Layout

`src/integrations` API client · `src/orchestration` preprocessing order and incremental logic · `src/core` preprocessing, language detection, sentiment and its label rules · `src/evaluation` metrics and calibration against the sample labels · `src/segments` segment runners (`SEGMENT_RUNNERS` in `main.py`) · `src/analysis` time KPIs · `src/reporting` periods, KPIs, flags, workbooks, decks · `src/wordclouds` embeddings, concepts, review, tables, LLM instructions, story slide · `src/utils` filters and dates · `tests` pytest (markers `integration`, `models`) · `scripts` sample data, evaluation, calibration.

## Adding things

- **Market:** add `"<BRAND_NAME> <Market>"` to `ALLOWED_CHANNELS` and its language to `COUNTRY_LANGUAGE_MAP` in `src/core/markets.py` (shared by language detection and the gate-05 filter); the next incremental run backfills its history. Markets must also be added to `COUNTRIES` / `COUNTRY_LABELS` in `src/reporting/notes.py` to get their own slide.
- **Segment:** new file in `src/segments/` with the runner signature in `docs/architecture.md`, register it in `SEGMENT_RUNNERS`, list it in `ACTIVE_SEGMENTS`.
