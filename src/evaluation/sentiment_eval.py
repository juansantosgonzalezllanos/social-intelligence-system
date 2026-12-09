"""
Sentiment evaluation and threshold calibration against human labels.

The sample texts come from the Cardiff NLP XLM-T corpus, and the Cardiff
sentiment models were fine-tuned on that corpus. Its train split is therefore
not a fair test: metrics are reported on corpus_split == "test" only, and
thresholds are fitted on "val" and checked on "test".

Two sources of predictions:
    pipeline  data/processed/GLOBAL/processed.pkl after a sample run: what the
              reports actually use, including language detection, country
              rules and the market filter (Germany is filtered out).
    direct    the labelled texts scored straight from the models, routed by
              the corpus language: isolates the sentiment models and also
              covers German.

Metrics are plain numpy (no model, no torch) so they run in CI.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.core.sentiment_rules import NEG_THRESHOLD, POS_THRESHOLD, labels_from_scores

CLASSES = ("negative", "neutral", "positive")
EVAL_SPLITS = ("val", "test")   # train was used to fine-tune the models: never evaluated
PRED_COLUMNS = ["conversation_item_id", "human_sentiment", "corpus_language", "corpus_split",
                "score", "model_label", "language_routed"]


# ── Metrics ──────────────────────────────────────────────────────────────────
def _codes(labels) -> np.ndarray:
    s = pd.Series(np.asarray(labels, dtype=object)).astype(str).str.lower()
    codes = s.map({c: i for i, c in enumerate(CLASSES)})
    if codes.isna().any():
        bad = sorted(s[codes.isna()].unique())
        raise ValueError(f"Unknown sentiment labels: {bad}")
    return codes.to_numpy(dtype=int)


def confusion(y_true, y_pred) -> np.ndarray:
    """3x3 counts, rows = human label, columns = predicted (negative, neutral, positive)."""
    t, p = _codes(y_true), _codes(y_pred)
    return np.bincount(t * 3 + p, minlength=9).reshape(3, 3)


def _f1_from_confusion(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(float)
    pred, true = cm.sum(axis=0), cm.sum(axis=1)
    denom = pred + true
    return np.divide(2 * tp, denom, out=np.zeros(3), where=denom > 0)


def metrics(y_true, y_pred) -> dict:
    """n, accuracy, macro-F1 and F1 per class."""
    cm = confusion(y_true, y_pred)
    n = int(cm.sum())
    f1 = _f1_from_confusion(cm)
    out = {"n": n,
           "accuracy": float(np.trace(cm) / n) if n else float("nan"),
           "macro_f1": float(f1.mean()) if n else float("nan")}
    out.update({f"f1_{c}": float(v) for c, v in zip(CLASSES, f1)})
    return out


def metrics_by_language(df: pd.DataFrame, pred_col: str, true_col: str = "human_sentiment",
                        lang_col: str = "corpus_language") -> pd.DataFrame:
    """One row per language plus 'All' (pooled)."""
    rows = [{"language": lang, **metrics(g[true_col], g[pred_col])}
            for lang, g in df.groupby(lang_col, sort=True)]
    rows.append({"language": "All", **metrics(df[true_col], df[pred_col])})
    return pd.DataFrame(rows)


# ── Calibration ──────────────────────────────────────────────────────────────
def calibrate_thresholds(scores, y_true, step: float = 0.01,
                         pos_range: tuple[float, float] = (-0.2, 0.9),
                         neg_range: tuple[float, float] = (-0.9, 0.2)) -> dict:
    """
    Grid search of (pos, neg) maximising macro-F1 of the threshold rule.
    Only neg < pos is searched. Ties go to the pair closest to the current
    thresholds, so a flat optimum does not move them for nothing.
    """
    s = np.asarray(scores, dtype=float)
    t = _codes(y_true)
    pos_grid = np.round(np.arange(pos_range[0], pos_range[1] + 1e-9, step), 4)
    neg_grid = np.round(np.arange(neg_range[0], neg_range[1] + 1e-9, step), 4)
    best = None
    for pos in pos_grid:
        is_pos = s >= pos
        for neg in neg_grid[neg_grid < pos]:
            pred = np.where(is_pos, 2, np.where(s <= neg, 0, 1))
            cm = np.bincount(t * 3 + pred, minlength=9).reshape(3, 3)
            f1 = float(_f1_from_confusion(cm).mean())
            dist = abs(pos - POS_THRESHOLD) + abs(neg - NEG_THRESHOLD)
            key = (round(f1, 6), -dist)
            if best is None or key > best[0]:
                best = (key, float(pos), float(neg), f1)
    _, pos, neg, f1 = best
    return {"pos": pos, "neg": neg, "macro_f1": f1}


def compare_rules(df: pd.DataFrame, pos: float, neg: float) -> pd.DataFrame:
    """Macro-F1 and accuracy per language for the three candidate rules."""
    work = df.copy()
    work["rule_model"] = work["model_label"]
    work["rule_current"] = labels_from_scores(work["score"], POS_THRESHOLD, NEG_THRESHOLD)
    work["rule_calibrated"] = labels_from_scores(work["score"], pos, neg)
    frames = []
    for col, name in (("rule_model", "Model label (argmax)"),
                      ("rule_current", f"Thresholds {POS_THRESHOLD:+.2f} / {NEG_THRESHOLD:+.2f} (current)"),
                      ("rule_calibrated", f"Thresholds {pos:+.2f} / {neg:+.2f} (calibrated on val)")):
        m = metrics_by_language(work, col)
        m.insert(0, "rule", name)
        frames.append(m)
    return pd.concat(frames, ignore_index=True)


# ── Predictions ──────────────────────────────────────────────────────────────
def load_labels(labels_path: Path, splits=EVAL_SPLITS) -> pd.DataFrame:
    splits = tuple(splits)
    if "train" in splits:
        raise ValueError("The train split was used to fine-tune the Cardiff models; "
                         "evaluating on it inflates every metric. Use val or test.")
    y = pd.read_csv(labels_path, dtype=str)
    return y[y["corpus_split"].isin(splits)].reset_index(drop=True)


def pipeline_predictions(processed_path: Path, labels_path: Path, splits=EVAL_SPLITS) -> pd.DataFrame:
    """Join the pipeline output with the human labels on conversation_item_id."""
    if not Path(processed_path).exists():
        raise FileNotFoundError(f"{processed_path} not found. Run `python main.py` with "
                                f"RUN_MODE = \"sample\" first, or use --source direct.")
    p = pd.read_pickle(processed_path)
    need = ["conversation_item_id", "sentiment_score", "sentiment_label"]
    missing = [c for c in need if c not in p.columns]
    if missing:
        raise KeyError(f"processed.pkl has no column(s) {missing}")
    lang = "language_active" if "language_active" in p.columns else None
    p = p.assign(conversation_item_id=p["conversation_item_id"].astype(str))
    m = load_labels(labels_path, splits).merge(p, on="conversation_item_id", how="inner")
    return pd.DataFrame({
        "conversation_item_id": m["conversation_item_id"],
        "human_sentiment": m["human_sentiment"].str.lower(),
        "corpus_language": m["corpus_language"],
        "corpus_split": m["corpus_split"],
        "score": pd.to_numeric(m["sentiment_score"], errors="coerce").fillna(0.0),
        "model_label": m["sentiment_label"].astype(str).str.lower(),
        "language_routed": m[lang].astype(str) if lang else "",
    })


def direct_predictions(export_path: Path, labels_path: Path, splits=EVAL_SPLITS,
                       cache_path: Path | None = None) -> pd.DataFrame:
    """Score the labelled texts with the pipeline's sentiment models, routed by corpus language.

    The cache keeps model scores only; labels always come from the current labels file.
    """
    wanted = load_labels(labels_path, splits)
    score_cols = ["conversation_item_id", "score", "model_label", "language_routed"]
    if cache_path is not None and Path(cache_path).exists():
        cached = pd.read_pickle(cache_path)
        if set(wanted["conversation_item_id"]) <= set(cached["conversation_item_id"]):
            out = wanted.merge(cached[score_cols], on="conversation_item_id", how="inner")
            out["human_sentiment"] = out["human_sentiment"].str.lower()
            return out[["conversation_item_id", "human_sentiment", "corpus_language", "corpus_split",
                        "score", "model_label", "language_routed"]]

    from src.core.preprocessing import build_transformer_text      # heavy imports only here
    from src.core.sentiment import predict_probabilities
    from src.core.sentiment_rules import LABELS

    y = load_labels(labels_path, EVAL_SPLITS)          # score val + test once, cache both
    raw = pd.read_csv(export_path, sep=";", dtype=str, encoding="utf-8-sig",
                      usecols=["Conversation item ID", "Content"])
    raw = raw.rename(columns={"Conversation item ID": "conversation_item_id", "Content": "content"})
    m = y.merge(raw, on="conversation_item_id", how="inner")
    m["text"] = m["content"].fillna("").map(build_transformer_text)
    m["language_routed"] = m["corpus_language"].str.upper()
    probs = np.zeros((len(m), 3))
    for lang, idx in m.groupby("language_routed").groups.items():
        print(f"   scoring {lang.lower():8s} {len(idx):5d} texts")
        probs[m.index.get_indexer(idx)] = predict_probabilities(m.loc[idx, "text"].tolist(), lang)
    out = pd.DataFrame({
        "conversation_item_id": m["conversation_item_id"],
        "human_sentiment": m["human_sentiment"].str.lower(),
        "corpus_language": m["corpus_language"],
        "corpus_split": m["corpus_split"],
        "score": probs[:, 2] - probs[:, 0],
        "model_label": [LABELS[i].lower() for i in probs.argmax(axis=1)],
        "language_routed": m["language_routed"],
    })
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        old = pd.read_pickle(cache_path)[score_cols] if Path(cache_path).exists() else None
        new = out[score_cols]
        if old is not None:
            new = pd.concat([old[~old["conversation_item_id"].isin(new["conversation_item_id"])], new])
        new.to_pickle(cache_path)
    return out[out["corpus_split"].isin(splits)].reset_index(drop=True)


# ── Output helpers ───────────────────────────────────────────────────────────
def to_markdown(df: pd.DataFrame, digits: int = 3) -> str:
    """Small GitHub-flavoured markdown table (no tabulate dependency)."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join("---" if df[c].dtype == object else "--:" for c in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def replace_block(path: Path, name: str, content: str) -> bool:
    """Replace the text between <!-- name:start --> and <!-- name:end --> markers."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if start not in text or end not in text:
        return False
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    path.write_text(f"{head}{start}\n{content.strip()}\n{end}{tail}", encoding="utf-8")
    return True


def plot_confusion(cm: np.ndarray, path: Path, title: str) -> None:
    """Row-normalised confusion matrix (recall per human label), counts in brackets."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 3.9), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{share[i, j]:.0%}\n({cm[i, j]:,})", ha="center", va="center", fontsize=8,
                    color="white" if share[i, j] > 0.5 else "#0f172a")
    ax.set_xticks(range(3), [c.capitalize() for c in CLASSES], color="#e2e8f0", fontsize=8)
    ax.set_yticks(range(3), [c.capitalize() for c in CLASSES], color="#e2e8f0", fontsize=8)
    ax.set_xlabel("Predicted", color="#94a3b8", fontsize=8)
    ax.set_ylabel("Human label", color="#94a3b8", fontsize=8)
    ax.set_title(title, color="#e2e8f0", fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
