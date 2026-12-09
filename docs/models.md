# Language and sentiment models

All models are pre-trained and downloaded from Hugging Face on first use. None is fine-tuned; the pipeline's value is in routing, governance and aggregation around them.

## Language detection

| Role | Model | Rule |
|---|---|---|
| Primary | `papluca/xlm-roberta-base-language-detection` | accepted when confidence ≥ 0.90 |
| Fallback | `jb2k/bert-base-multilingual-cased-language-detection` | used below that threshold |
| Governance | country-language map in `src/core/markets.py` | the market's language wins where the rules say so (for example UK&IE → English) |

Short social comments ("😍😍", "@user yes!") are hard to classify; the country rules stop them from being routed to the wrong sentiment model. `USE_OUR_LANGUAGE = False` uses the vendor's language field instead.

## Sentiment

| Language | Model |
|---|---|
| English | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| Spanish, Italian, French (and other XLM-R languages) | `cardiffnlp/twitter-xlm-roberta-base-sentiment` |
| Fallback if a model fails to load or a batch fails | VADER |

- Score: `sentiment_score = p(positive) − p(negative)`, from −1 to +1.
- Labels: the model's most likely class (`LABEL_RULE = "argmax"`, the production setting). The alternative rule, `"thresholds"`, labels positive when the score ≥ `POS_THRESHOLD` (0.25) and negative when ≤ `NEG_THRESHOLD` (−0.05). The VADER fallback has no class probabilities and always uses the thresholds. All three settings are in `src/core/sentiment_rules.py`; see [Threshold calibration](#threshold-calibration) before changing them.
- Batches of 32, inputs truncated to 128 tokens (long DMs are cut; a known limitation).
- `USE_OUR_SENTIMENT = False` switches to the vendor's sentiment field as a baseline.

After changing a model, the label rule or a threshold, run once with `FORCE_FULL_PREPROCESSING = True` so history is rescored consistently.

## Embeddings for concepts

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, run on the text without the brand name. Cached per message, so only new comments are embedded. See [genai-stories.md](genai-stories.md).

## Evaluating on the sample

`data/sample/sample_labels.csv` keeps the human label of every sample tweet and the corpus split it came from. The Cardiff sentiment models were fine-tuned on the **train** split of this same corpus, so scoring them there would inflate every metric. The scripts therefore refuse the train split and report the **test** split only.

```bash
python main.py                                         # RUN_MODE = "sample" (writes processed.pkl)
python scripts/evaluate_sentiment.py                   # pipeline labels vs human labels, test split
python scripts/evaluate_sentiment.py --source direct   # the models alone, routed by corpus language
```

| Source | What it measures |
|---|---|
| `pipeline` (default) | The labels the reports use: language detection, country rules and the market filter included. Germany is filtered out, so four languages. |
| `direct` | The sentiment models alone, each text routed by its known corpus language. Covers all five languages, including German. |

Each run writes accuracy, macro-F1 and F1 per class by language, and a confusion matrix (CSV and PNG), to `data/evaluation/`. `--update-readme` writes the results table into the README.

**On your own data.** These sample scores are for public tweets. Before relying on SIS for another brand, hand-label a few hundred of its comments per language in the same CSV format (`conversation_item_id`, `human_sentiment`, `corpus_language`, `corpus_split` with `val` and `test`) and pass the file with `--labels` to both scripts, after a pipeline run on that data.

## Threshold calibration

`sentiment_score = p(positive) − p(negative)` can be cut into labels with two thresholds instead of taking the model's top class. Whether that helps is an empirical question, so `scripts/calibrate_thresholds.py` fits the two thresholds that maximise macro-F1 on the **val** split (grid search, step 0.01) and compares three rules on the **test** split: the model label, the current thresholds and the calibrated thresholds. It recommends switching only if the calibrated rule beats the model label by at least 0.01 macro-F1 on test, and it never edits the code.

```bash
python scripts/calibrate_thresholds.py                 # add --source direct, --update-docs
```

The Cardiff models also saw the val split during fine-tuning (for model selection), so val scores are slightly optimistic; the test split is the one to trust.

### Results on the sample

<!-- threshold-calibration-pipeline:start -->
Fitted on the val split (1,251 tweets), checked on the test split (3,373 tweets), source: pipeline. Reproduce with `python scripts/calibrate_thresholds.py --source pipeline`.

| Label rule | n | Accuracy | Macro-F1 |
|---|--:|--:|--:|
| Model label (argmax) | 3373 | 0.723 | 0.722 |
| Thresholds +0.25 / -0.05 (current) | 3373 | 0.683 | 0.665 |
| Thresholds +0.38 / -0.33 (calibrated on val) | 3373 | 0.700 | 0.700 |

Macro-F1 per language (test)

| Language | Model label (argmax) | Thresholds +0.25 / -0.05 (current) | Thresholds +0.38 / -0.33 (calibrated on val) |
|---|--:|--:|--:|
| English | 0.756 | 0.685 | 0.730 |
| French | 0.743 | 0.685 | 0.719 |
| Italian | 0.700 | 0.662 | 0.669 |
| Spanish | 0.691 | 0.630 | 0.679 |
| All | 0.722 | 0.665 | 0.700 |

**Result:** Calibrated thresholds are 0.023 macro-F1 below the model label on test: keep LABEL_RULE = "argmax". The current thresholds (+0.25 / -0.05) score 0.665.
<!-- threshold-calibration-pipeline:end -->
