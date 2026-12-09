"""Evaluate the sentiment labels against the human labels of the sample (test split only).

The Cardiff sentiment models were fine-tuned on the XLM-T corpus the sample
text comes from, so only corpus_split == "test" gives an honest score.

Sources:
    --source pipeline  (default) data/processed/GLOBAL/processed.pkl after
                       `python main.py` in RUN_MODE = "sample": the labels the
                       reports use (language detection and market filter included).
    --source direct    scores the labelled texts straight from the models,
                       routed by corpus language (also covers German).

Outputs in data/evaluation/:
    sentiment_metrics_<source>.csv     accuracy, macro-F1, F1 per class, per language
    confusion_matrix_<source>.csv/.png
    sentiment_results_<source>.md      the tables, ready for the README

Usage:
    python scripts/evaluate_sentiment.py
    python scripts/evaluate_sentiment.py --source direct
    python scripts/evaluate_sentiment.py --update-readme   # writes the README block + docs/img
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

from src.evaluation.sentiment_eval import (  # noqa: E402
    CLASSES, confusion, direct_predictions, metrics_by_language, pipeline_predictions,
    plot_confusion, replace_block, to_markdown,
)
from src.paths import data_dir  # noqa: E402

LABELS = REPO / "data" / "sample" / "sample_labels.csv"
EXPORT = REPO / "data" / "sample" / "sample_engage_export.csv"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", choices=["pipeline", "direct"], default="pipeline")
    ap.add_argument("--labels", type=Path, default=LABELS,
                    help="labels CSV: conversation_item_id, human_sentiment, corpus_language, corpus_split "
                         "(default: the sample labels; use your own hand-labelled comments to adapt SIS)")
    ap.add_argument("--export", type=Path, default=EXPORT,
                    help="Engage export with the labelled texts, for --source direct (default: the sample)")
    ap.add_argument("--processed", type=Path, default=None,
                    help="processed.pkl (default: data/processed/GLOBAL/processed.pkl)")
    ap.add_argument("--update-readme", action="store_true",
                    help="write the results block in README.md and the plot in docs/img/")
    args = ap.parse_args()

    out_dir = data_dir("evaluation")
    if args.source == "pipeline":
        processed = args.processed or data_dir("processed") / "GLOBAL" / "processed.pkl"
        df = pipeline_predictions(processed, args.labels, splits=("test",))
    else:
        df = direct_predictions(args.export, args.labels, splits=("test",),
                                cache_path=out_dir / "direct_scores.pkl")

    n_test = int((pd.read_csv(args.labels, dtype=str)["corpus_split"] == "test").sum())
    print(f"\nTest rows evaluated: {len(df):,} of {n_test:,} labelled test rows "
          f"(source: {args.source})")
    if df.empty:
        sys.exit("Nothing to evaluate: no labelled test rows in the predictions.")

    table = metrics_by_language(df, "model_label")
    cm = confusion(df["human_sentiment"], df["model_label"])
    cm_df = pd.DataFrame(cm, index=[f"human_{c}" for c in CLASSES], columns=[f"pred_{c}" for c in CLASSES])

    table.to_csv(out_dir / f"sentiment_metrics_{args.source}.csv", index=False)
    cm_df.to_csv(out_dir / f"confusion_matrix_{args.source}.csv")
    png = out_dir / f"confusion_matrix_{args.source}.png"
    title = f"Sentiment, test split, {args.source} (n = {len(df):,})"
    plot_confusion(cm, png, title)

    show = table.rename(columns={"language": "Language", "n": "n", "accuracy": "Accuracy",
                                 "macro_f1": "Macro-F1", "f1_negative": "F1 neg",
                                 "f1_neutral": "F1 neu", "f1_positive": "F1 pos"})
    show["Language"] = show["Language"].str.capitalize()
    cm_show = pd.DataFrame({"Human label": [c.capitalize() for c in CLASSES],
                            **{f"Pred. {c}": cm[:, j] for j, c in enumerate(CLASSES)}})
    md = (f"{to_markdown(show)}\n\nConfusion matrix (rows: human label, columns: prediction)\n\n"
          f"{to_markdown(cm_show)}\n")
    (out_dir / f"sentiment_results_{args.source}.md").write_text(md, encoding="utf-8")
    print("\n" + md)

    if args.update_readme:
        img = REPO / "docs" / "img" / f"sentiment_confusion_{args.source}.png"
        plot_confusion(cm, img, title)
        source_note = ("pipeline output (language detection, country rules and market filter included)"
                       if args.source == "pipeline" else
                       "texts scored directly, routed by corpus language")
        block = (f"Test split only, {len(df):,} tweets, {source_note}. "
                 f"Reproduce with `python scripts/evaluate_sentiment.py --source {args.source}`.\n\n"
                 f"{to_markdown(show)}\n\n"
                 f"<img src=\"docs/img/{img.name}\" alt=\"Confusion matrix\" width=\"380\">")
        ok = replace_block(REPO / "README.md", f"sentiment-eval-{args.source}", block)
        print("README.md updated" if ok else
              f"README.md has no <!-- sentiment-eval-{args.source}:start/end --> markers; not updated")


if __name__ == "__main__":
    main()
