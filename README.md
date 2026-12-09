# SIS · Social Intelligence System

[![tests](https://github.com/juansantosgonzalezllanos/social-intelligence-system/actions/workflows/tests.yml/badge.svg)](https://github.com/juansantosgonzalezllanos/social-intelligence-system/actions/workflows/tests.yml)

**Multilingual social listening pipeline:** transformer sentiment on social media comments, exact period KPIs with weekly anomaly flags, auto-built PowerPoint reports, and LLM-written stories that explain *why* customers feel the way they do.

`Python` · `PyTorch` · `Hugging Face Transformers` · `BERTopic` · `sentence-transformers` · `pandas` · `python-pptx` · `Claude (LLM)`

> **About this repository.** SIS was designed for a multi-market brand and runs there in production. This public version is generalised: brand names, company data, internal documents and brand assets were removed, and the brand is now a setting (`BRAND_NAME = "JSG Inc"`, a fictional company). It ships with a **sample dataset** made of real public tweets with human sentiment labels ([Cardiff NLP XLM-T](https://github.com/cardiffnlp/xlm-t), Apache-2.0) and **synthetic metadata** in the production data format. Results on the sample show how the pipeline works; they say nothing about any real brand.
>
> **Adapted from production, not a drop-in tool.** The code is adapted from the production system, and its settings reflect one company's needs (markets, languages, categories, flag sensitivity) and this sample. To use SIS on other data, adapt it first: see [Adapting SIS to your data](#adapting-sis-to-your-data).

---

## What it does

| Layer | Question it answers | How |
|---|---|---|
| **Ingest** | What are people writing to us? | Brandwatch Engage API (incremental, watermark-based) or a CSV export |
| **Understand** | In which language, and how do they feel? | Two-model language detection with country rules; RoBERTa (English) and XLM-RoBERTa (multilingual) sentiment |
| **Measure** | Is brand health improving? | Daily KPIs rolled up into months, quarters, tertials, half-years and years; exact ratios rebuilt from counts |
| **Alert** | Is this week unusual? | Weekly net sentiment flagged when it sits ≥ 1.5 standard deviations from its own 26-week history |
| **Explain** | What do customers talk about, and why? | Multilingual embeddings + BERTopic concepts; an LLM names the concepts and writes a short story per period from the comments |
| **Share** | Can a non-technical team use it? | One Excel workbook and one native-chart PowerPoint deck per period, plus a one-slide story with the word cloud |

## Architecture

```mermaid
flowchart LR
    A[Brandwatch Engage API<br/>or CSV export] --> B[Preprocessing<br/>filters · text versions · features]
    B --> C[Language detection<br/>XLM-R + fallback + country rules]
    C --> D[Sentiment<br/>RoBERTa EN · XLM-R multilingual]
    D --> E[(processed.pkl<br/>incremental)]
    E --> F[Brand health KPIs<br/>D / W / M / Y, 12 dimensions]
    F --> G[Reporting<br/>periods · weekly flags · xlsx + pptx]
    E --> H[Concepts<br/>embeddings + BERTopic]
    H --> I{{LLM step<br/>Claude: name concepts,<br/>write period stories}}
    I --> J[Word cloud + story slide]
```

Every stage can run on its own (`RUN_MODE` in `config.py`), and the heavy steps are incremental: only new messages are processed, embedded and assigned. Details in [`docs/architecture.md`](docs/architecture.md).

## Quickstart

Requires Python 3.11+. The first run downloads the Hugging Face models (a few GB); a GPU helps but is not needed for the sample.

```bash
git clone https://github.com/juansantosgonzalezllanos/social-intelligence-system.git
cd social-intelligence-system
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python main.py                           # RUN_MODE = "sample": the whole pipeline
```

The sample (`data/sample/`, 19k rows) is committed, so no download is needed. To rebuild it from the public corpus, or with another seed:

```bash
python scripts/download_public_data.py   # public tweets with sentiment labels (2.4 MB)
python scripts/make_sample_data.py       # rebuilds data/sample/ in the Engage export format
```

Outputs land in `data/` (git-ignored, except `data/sample/`). To score the sentiment labels against the human labels, see [Sentiment evaluation](#sentiment-evaluation).

## Run modes

`config.py` is the only file to edit. `RUN_MODE` sets the stage switches:

| `RUN_MODE` | API pull | Preprocessing | KPI export | Reports | Word clouds | Use |
|---|:-:|:-:|:-:|:-:|:-:|---|
| `"sample"` | – | ✓ | ✓ | ✓ | ✓ | Run everything on the bundled sample |
| `"refresh"` | ✓ | ✓ incremental | ✓ | ✓ | ✓ | Normal monthly run on live data |
| `"kpis"` | – | cached | ✓ | ✓ | ✓ | After changing KPI logic |
| `"report"` | – | – | – | ✓ | ✓ | Reports only, from the last KPI export |
| `"custom"` | your switches in section 5a of `config.py` |||||| |

## Adapting SIS to your data

The defaults were tuned for one company and for the sample. Before trusting the output on other data, go through these steps:

| Step | What to check or change | Where |
|---|---|---|
| 1. Data | Export conversations in the Engage format, or map your columns; point to the file or set up the API key | `select_and_rename_columns` in `src/core/preprocessing.py`, `RAW_DATA_FILE` in `config.py` |
| 2. Brand | Brand name, aliases and handle prefix, so brand rows are flagged and the name is removed before embedding | `BRAND_*` in `config.py` |
| 3. Markets and languages | Channels, the language of each market, and report slides per market. Check that the sentiment models support those languages | `ALLOWED_CHANNELS` in `config.py`, `src/core/markets.py`, `COUNTRIES` in `src/reporting/notes.py` |
| 4. Sentiment on your domain | Hand-label a few hundred of your own comments per language (mix of DMs, comments, replies), split them into val and test, and run the evaluation and calibration scripts with `--labels` | `scripts/evaluate_sentiment.py`, `scripts/calibrate_thresholds.py`, `src/core/sentiment_rules.py` |
| 5. Concepts | Concept size depends on volume and variety: 100 in production, 50 on the sample. Check the largest concept's share and the unassigned share after a run | `WORDCLOUDS_*` in `config.py` |
| 6. LLM layer | Category set (`"retail"` for brand comments), categories, the brand context the LLM reads and the story format | `WORDCLOUDS_CATEGORY_SET` in `config.py`, [Tailored to the business](docs/genai-stories.md#tailored-to-the-business) |
| 7. Reporting | Flag sensitivity, history window, low-volume threshold and period types | `REPORTING_*` in `config.py` |

After changing a model, the label rule or a threshold, run once with `FORCE_FULL_PREPROCESSING = True`.

## Outputs

```
data/
├── processed/GLOBAL/processed.pkl              every message with language, sentiment and features
├── outputs/global/brand_health/<scope>/        brand_health_time_kpis.xlsx (long table, D/W/M/Y)
├── reporting/<year>/<granularity>/<period>/    SIS_<period>_data.xlsx · SIS_<period>_report.pptx · notes.md
└── wordclouds/<year>/<granularity>/<period>/   wordcloud_GLOBAL.png · concepts.csv · story_input.md
                                                story.md (LLM) · SIS_<period>_story.pptx
```

What they look like on the sample (2025, all markets):

| Period report: weekly net sentiment with flags | Word cloud: concepts, size = comments, colour = net sentiment |
|---|---|
| <img src="docs/img/report_weekly_flags.png" alt="Weekly net sentiment with flagged weeks" width="420"> | <img src="docs/img/wordcloud_2025.png" alt="Word cloud of 2025 concepts" width="420"> |

<img src="docs/img/story_slide_2025.png" alt="Story slide: word cloud and LLM-written story for 2025" width="860">

*Story slide: the cloud next to the story the LLM step wrote from the period's comments. On the sample, concepts use the sample category set (`WORDCLOUDS_CATEGORY_SET = "sample"`), because the tweets are public conversation, not comments to a brand; brand data uses the retail set.*

## Sentiment evaluation

The sample keeps the human label of every tweet. The Cardiff models were fine-tuned on the train split of the same public corpus, so results are reported on the **test split only** (the scripts refuse the train split).

```bash
python scripts/evaluate_sentiment.py                   # labels the reports use (after a sample run)
python scripts/evaluate_sentiment.py --source direct   # the models alone, routed by known language
python scripts/calibrate_thresholds.py                 # label rule: fit on val, compare on test
```

<!-- sentiment-eval-pipeline:start -->
Test split only, 3,373 tweets, pipeline output (language detection, country rules and market filter included). Reproduce with `python scripts/evaluate_sentiment.py --source pipeline`.

| Language | n | Accuracy | Macro-F1 | F1 neg | F1 neu | F1 pos |
|---|--:|--:|--:|--:|--:|--:|
| English | 830 | 0.754 | 0.756 | 0.803 | 0.661 | 0.805 |
| French | 850 | 0.745 | 0.743 | 0.813 | 0.709 | 0.708 |
| Italian | 847 | 0.700 | 0.700 | 0.714 | 0.677 | 0.710 |
| Spanish | 846 | 0.694 | 0.691 | 0.749 | 0.580 | 0.743 |
| All | 3373 | 0.723 | 0.722 | 0.771 | 0.657 | 0.739 |

<img src="docs/img/sentiment_confusion_pipeline.png" alt="Confusion matrix" width="380">
<!-- sentiment-eval-pipeline:end -->

**Label rule.** Labels are the model's top class (`LABEL_RULE = "argmax"`). Cutting `sentiment_score` with calibrated thresholds is the alternative; [`docs/models.md`](docs/models.md#threshold-calibration) has the before/after comparison and the rule for switching. These are scores on public tweets, not on brand conversations.

## The GenAI layer

Topic models find *what* people talk about; they cannot say *why*. SIS adds a human-in-the-loop LLM step. The theme categories, the brand context the LLM reads and the story format were **tailored to the production company's needs** (a multi-market retailer's marketing, social media and customer service teams); they are settings to adapt per company, not universal rules (see [Tailored to the business](docs/genai-stories.md#tailored-to-the-business)).

1. **Task A, concept review.** BERTopic groups comments into up to 100 concepts. An LLM (Claude) reads the top phrases and masked examples of each concept and gives it a short English name and a category (14 business categories for brand data; a topic set for the sample). Reviewed names carry over when the model is refitted.
2. **Task B, period stories.** For each period, Python writes a `story_input.md` with the concepts, their direction and the comments behind them. The LLM turns it into a 250-word `story.md`: what is going well, what is going badly and why, in the customers' own terms. The next pipeline run builds the slide.

Guardrails: personal data is masked before the LLM sees anything; no counts or scores in the text; every reason must come from the comments, and weak evidence is labelled tentative. Full prompt and design in [`docs/genai-stories.md`](docs/genai-stories.md).

## Repository structure

```
├── main.py                      pipeline runner (wiring only)
├── config.py                    every setting, ordered by how often you change it
├── scripts/                     sample data (download, rebuild), sentiment evaluation, threshold calibration
├── data/sample/                 bundled sample (Engage format) and its human labels
├── src/
│   ├── integrations/            Brandwatch Engage API client (async exports, watermark)
│   ├── orchestration/           preprocessing order, incremental logic
│   ├── core/                    preprocessing, language detection, sentiment and its label rules
│   ├── evaluation/              metrics and calibration against the sample's human labels
│   ├── segments/                business segment runners (brand_health active)
│   ├── analysis/                time aggregation (D/W/M/Y KPIs)
│   ├── reporting/               periods, exact KPIs, week flags, workbooks, decks, slide theme
│   ├── wordclouds/              embeddings, concepts, review, tables, LLM instructions, story slide
│   └── utils/
├── docs/                        architecture, models, reporting, GenAI, sample data, explainer deck
├── tests/                       pytest suite (CI on every push)
└── .github/workflows/           GitHub Actions: pytest on Python 3.11 and 3.12
```

## Tests

```bash
pip install -r requirements-test.txt   # light: no torch, no models
pytest                                 # unit tests in seconds (what CI runs)
pytest --run-models                    # also 15 rows per market through the full preprocessing (downloads models)
```

| Suite | Covers | Runs in CI |
|---|---|:-:|
| `test_sentiment_eval.py` | label rules, metrics, threshold calibration, label join, no train split | ✓ |
| `test_reporting.py` | period ids, ISO-week rule, exact ratio rebuild, week flags, notes | ✓ |
| `test_reporting.py` (`integration`) | rollup check, one workbook per period, decks, on a sample run's KPI export | skipped until a KPI export exists |
| `test_markets.py` | every configured market has a language rule; detection and gate 05 share one map | ✓ |
| `test_wordclouds.py` | cleaning, brand removal, PII masking, review file, tables, category sets, story slide | ✓ |
| `test_preprocessing.py` (`models`) | preprocessing end to end on sample rows | opt in: `--run-models` |

## Documentation

- [Architecture and data flow](docs/architecture.md)
- [Language and sentiment models](docs/models.md)
- [Reporting: periods, KPIs and weekly flags](docs/reporting.md)
- [GenAI layer: concepts and LLM stories](docs/genai-stories.md)
- [Reading the outputs](docs/interpretation-guide.md)
- [Sample data](docs/sample-data.md)
- [Explainer deck](docs/SIS_explainer.pptx)
- [Technical brief deck](docs/SIS_technical_brief.pptx): the four models, the decision logic and the end-to-end flow

## Roadmap

Planned segments, added as new runners in `src/segments/` (one signature, see [`docs/architecture.md`](docs/architecture.md)), not shipped as empty files:

- **Opinion mining:** aspect-level drivers (product, store, service, price, availability) behind positive and negative comments.
- **Trend monitoring:** rising concepts and hashtags between periods, beyond the weekly sentiment flags.
- **External monitoring:** public mentions outside the brand's own channels.
- **Competitor intelligence:** the same KPIs on competitors' public conversations.

Model work: a hand-labelled set of brand comments (DMs, comments, replies) per language to evaluate and calibrate on the target domain, and chunking for DMs longer than 128 tokens.

## Limitations

- Sentiment models are pre-trained on tweets and not fine-tuned on brand conversations; read results as directional signals. The sample evaluation measures them on held-out public tweets, which is close to, but not the same as, the production domain.
- Models cover the languages of the configured markets; markets in a language the models do not cover are left out rather than scored badly.
- The sample texts are general tweets, not brand comments, so sample concepts and stories look generic. The production deployment runs on brand conversations.
- The LLM step runs in an interactive Claude session (no API key in the pipeline): a deliberate choice so an analyst reviews every name and story before it is shared.

## Licence and data

Code: MIT ([`LICENSE`](LICENSE)). Sample text: Cardiff NLP XLM-T tweet sentiment corpus, Apache-2.0 (Barbieri, Espinosa Anke and Camacho-Collados, 2022). Pre-trained models are downloaded from Hugging Face under their own licences.

## Author

**Juan Santos González-Llanos** · Data scientist · [LinkedIn](https://www.linkedin.com/in/juansantosgonzalezllanos)
