# Architecture and data flow

SIS is a batch pipeline. `main.py` only wires stages together; every setting lives in `config.py`; each stage reads the previous stage's output from disk, so any stage can be rerun on its own.

```mermaid
flowchart TD
    subgraph Ingest
        A1[Engage API<br/>async export + poll] --> A2[(master CSV<br/>dedup on item id)]
        A0[CSV export] --> B
        A2 --> B
    end
    subgraph Preprocess["Preprocess (incremental)"]
        B[filter channels, networks, moderation] --> C[text versions + structural features]
        C --> D[language detection]
        D --> E[sentiment]
        E --> P[(processed.pkl + watermark)]
    end
    subgraph Measure
        P --> F[segment runners<br/>brand_health]
        F --> K[(brand_health_time_kpis.xlsx)]
    end
    subgraph Report
        K --> R1[snapshot + rollup check] --> R2[period KPIs + week flags] --> R3[xlsx + pptx + notes.md]
    end
    subgraph Explain
        P --> W1[comment store + embeddings] --> W2[BERTopic concepts] --> W3{{LLM review}} --> W4[period tables + story_input.md] --> W5{{LLM story}} --> W6[story slide]
    end
```

## Stages

| # | Stage | Module | Input → output |
|---|---|---|---|
| 0 | API ingestion (optional) | `src/integrations/brandwatch_engage.py` | Engage API → `data/api/Master Data/engage_conversations_master.csv` |
| 1 | Preprocessing | `src/orchestration/preprocessing.py`, `src/core/preprocessing.py` | raw CSV → filtered rows with text versions and features |
| 2 | Language detection | `src/core/language_detection.py` | `language_active` per row |
| 3 | Sentiment | `src/core/sentiment.py`, label rule in `src/core/sentiment_rules.py` | `sentiment_score`, `sentiment_label`, `sentiment_model`, `sentiment_confidence` |
| 4 | Segment runners | `src/segments/brand_health.py`, `src/analysis/time_analysis.py` | `processed.pkl` → KPI long table |
| 5 | Reporting | `src/reporting/` | KPI export → period workbooks, decks, history |
| 6 | Word clouds and stories | `src/wordclouds/` | external comments → concepts, clouds, LLM inputs, story slides |

## Design choices

**Incremental by default.** Two watermarks keep monthly runs fast as history grows. The API watermark stores the last successful extraction (with a 2-hour overlap for late records). The preprocessing watermark stores the last processed date and the channel list: a channel added to `ALLOWED_CHANNELS` is backfilled in full on the next run, existing channels only process new rows. Appends deduplicate on `conversation_item_id` (one per message); `conversation_id` is the thread id and must never be used for that.

**Four text versions per message, plus the original.** Each NLP task gets the text it needs, and the original is never changed.

| Column | Used by | Treatment |
|---|---|---|
| `content` | source of truth, examples | unchanged |
| `transformer_text` | language and sentiment models | `@mention → @user`, `URL → http`, `#tag → tag` |
| `vader_text` | VADER fallback | mentions removed, `#` stripped |
| `clean_text` | tokens, phrases | lowercased, mentions/URLs/stopwords removed |

**Brand vs external.** Rows written by the brand's own accounts (`is_brand`, from `BRAND_NAME`, `BRAND_ALIASES` and `BRAND_HANDLE_PREFIX`) are kept but excluded from customer KPIs (`ANALYSIS_MODE = "external"`). The brand name is also removed before embedding, otherwise every comment that addresses the brand by name would cluster together.

**Shared filters.** `BRANDWATCH_ALLOWED_NETWORKS = ALLOWED_NETWORKS` and `BRANDWATCH_CONTENT_TYPES = ALLOWED_CONTENT_TYPES` are the same objects, so the API pull and preprocessing can never disagree on scope.

**Read-only master, fail loudly.** Reporting never writes the KPI export. It snapshots it, then checks that the daily rows rebuild the export's own weekly, monthly and yearly rows exactly; if they do not, the run stops instead of publishing wrong numbers.

**Segments.** New analyses plug in as segment runners with one signature (registered in `SEGMENT_RUNNERS` in `main.py`, switched on in `ACTIVE_SEGMENTS`):

```python
def run_segment_name(*, df_analysis: pd.DataFrame, output_root: Path,
                     run_time_analysis: bool = True,
                     time_frequencies: tuple[str, ...] = ("D", "W", "M", "Y"),
                     **_: object) -> None: ...
```

`brand_health` is the only segment. Planned segments are listed in the README Roadmap; they are added as new runners, not as empty files.

## KPI export schema

`brand_health_time_kpis.xlsx`, sheet `trend_kpis`: one row per frequency × dimension × period.

| Column | Meaning |
|---|---|
| `frequency` | D, W (Monday-start), M, Y |
| `dimension` | global, language, network, country and their combinations (12 in total) |
| `period_start`, `period_end` | inclusive dates |
| `country`, `language_final`, `network`, `content_type` | dimension values (`ALL` when not part of the dimension) |
| `volume`, `unique_conversations` | messages, threads |
| `positive_ratio`, `neutral_ratio`, `negative_ratio` | label shares |
| `net_sentiment` | positive_ratio − negative_ratio, from −1 to +1 |
| `emotional_intensity` | mean absolute sentiment score |
| `risk_score`, `opportunity_score` | negative_ratio × volume, positive_ratio × volume |

## Data folders

Everything lives under `DATA_ROOT` (default `./data`, git-ignored): `raw/` input CSVs, `api/` master CSV, watermark and key, `processed/`, `outputs/` KPI exports, `reporting/`, `wordclouds/`. `src/paths.py` resolves them; each can be overridden in `config.py` (for example to point at a shared drive in a team setup).
