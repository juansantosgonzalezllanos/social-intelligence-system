"""Calibrate POS_THRESHOLD / NEG_THRESHOLD on the val split, check on the test split.

The label of a transformer prediction can come from two rules (LABEL_RULE in
src/core/sentiment_rules.py):
    "argmax"      the model's most likely class (current default)
    "thresholds"  cut-offs on sentiment_score = p(positive) - p(negative)

This script fits the cut-offs that maximise macro-F1 on the val split, then
compares on the test split: model label, current thresholds, calibrated
thresholds. It changes no code: if the calibrated rule wins clearly, set
LABEL_RULE = "thresholds" and the two thresholds in sentiment_rules.py, then
run once with FORCE_FULL_PREPROCESSING = True.

Note: the Cardiff models saw the val split during fine-tuning (model selection),
so val scores are slightly optimistic; the test split is the one to trust.
With --source pipeline, "model label" is the label stored by the run, which is
the argmax only if LABEL_RULE was "argmax" during that run.

Usage:
    python scripts/calibrate_thresholds.py                    # pipeline output
    python scripts/calibrate_thresholds.py --source direct    # straight from the models
    python scripts/calibrate_thresholds.py --update-docs      # writes the block in docs/models.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.core.sentiment_rules import NEG_THRESHOLD, POS_THRESHOLD  # noqa: E402
from src.evaluation.sentiment_eval import (  # noqa: E402
    calibrate_thresholds, compare_rules, direct_predictions, pipeline_predictions,
    replace_block, to_markdown,
)
from src.paths import data_dir  # noqa: E402

LABELS = REPO / "data" / "sample" / "sample_labels.csv"
EXPORT = REPO / "data" / "sample" / "sample_engage_export.csv"
MIN_GAIN = 0.01   # macro-F1 gain on test needed before recommending a change


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", choices=["pipeline", "direct"], default="pipeline")
    ap.add_argument("--labels", type=Path, default=LABELS,
                    help="labels CSV: conversation_item_id, human_sentiment, corpus_language, corpus_split "
                         "(default: the sample labels; use your own hand-labelled comments to adapt SIS)")
    ap.add_argument("--export", type=Path, default=EXPORT,
                    help="Engage export with the labelled texts, for --source direct (default: the sample)")
    ap.add_argument("--processed", type=Path, default=None)
    ap.add_argument("--step", type=float, default=0.01, help="grid step (default 0.01)")
    ap.add_argument("--update-docs", action="store_true",
                    help="write the results block in docs/models.md")
    args = ap.parse_args()

    out_dir = data_dir("evaluation")
    if args.source == "pipeline":
        processed = args.processed or data_dir("processed") / "GLOBAL" / "processed.pkl"
        df = pipeline_predictions(processed, args.labels, splits=("val", "test"))
    else:
        df = direct_predictions(args.export, args.labels, splits=("val", "test"),
                                cache_path=out_dir / "direct_scores.pkl")
    val, test = df[df["corpus_split"] == "val"], df[df["corpus_split"] == "test"]
    if val.empty or test.empty:
        sys.exit(f"Need both splits: val = {len(val)}, test = {len(test)} rows.")

    fit = calibrate_thresholds(val["score"], val["human_sentiment"], step=args.step)
    print(f"\nFitted on val ({len(val):,} rows): pos = {fit['pos']:+.2f}, neg = {fit['neg']:+.2f}, "
          f"val macro-F1 = {fit['macro_f1']:.3f}")

    res = compare_rules(test, fit["pos"], fit["neg"])
    res.to_csv(out_dir / f"threshold_calibration_{args.source}.csv", index=False)

    overall = res[res["language"] == "All"].set_index("rule")[["n", "accuracy", "macro_f1"]].reset_index()
    by_lang = res.pivot(index="language", columns="rule", values="macro_f1").reset_index()
    by_lang = by_lang[["language"] + list(overall["rule"])]
    by_lang = by_lang.sort_values("language", key=lambda c: c.eq("All"), kind="stable")   # All last
    by_lang["language"] = by_lang["language"].str.capitalize()

    f1 = overall.set_index("rule")["macro_f1"]
    model_f1, current_f1, calib_f1 = f1.iloc[0], f1.iloc[1], f1.iloc[2]
    if calib_f1 - model_f1 >= MIN_GAIN:
        verdict = (f"Calibrated thresholds beat the model label by {calib_f1 - model_f1:+.3f} macro-F1 "
                   f"on test: worth switching LABEL_RULE to \"thresholds\" with "
                   f"pos = {fit['pos']:+.2f}, neg = {fit['neg']:+.2f}.")
    else:
        gain = calib_f1 - model_f1
        change = (f"are {abs(gain):.3f} macro-F1 below the model label" if gain < 0 else
                  f"gain only {gain:.3f} macro-F1 over the model label (bar: {MIN_GAIN:.2f})")
        verdict = (f"Calibrated thresholds {change} on test: keep LABEL_RULE = \"argmax\". "
                   f"The current thresholds ({POS_THRESHOLD:+.2f} / {NEG_THRESHOLD:+.2f}) score {current_f1:.3f}.")

    md = (f"Fitted on the val split ({len(val):,} tweets), checked on the test split ({len(test):,} tweets), "
          f"source: {args.source}. Reproduce with "
          f"`python scripts/calibrate_thresholds.py --source {args.source}`.\n\n"
          f"{to_markdown(overall.rename(columns={'rule': 'Label rule', 'accuracy': 'Accuracy', 'macro_f1': 'Macro-F1'}))}\n\n"
          f"Macro-F1 per language (test)\n\n{to_markdown(by_lang.rename(columns={'language': 'Language'}))}\n\n"
          f"**Result:** {verdict}\n")
    (out_dir / f"threshold_calibration_{args.source}.md").write_text(md, encoding="utf-8")
    print("\n" + md)

    if args.update_docs:
        ok = replace_block(REPO / "docs" / "models.md", f"threshold-calibration-{args.source}", md)
        print("docs/models.md updated" if ok else
              f"docs/models.md has no <!-- threshold-calibration-{args.source}:start/end --> markers")


if __name__ == "__main__":
    main()
