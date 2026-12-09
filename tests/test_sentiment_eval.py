"""Sentiment label rules, evaluation metrics and threshold calibration (no models)."""
import numpy as np
import pandas as pd
import pytest

from src.core import sentiment_rules as rules
from src.evaluation.sentiment_eval import (
    calibrate_thresholds, compare_rules, confusion, load_labels, metrics, metrics_by_language,
    pipeline_predictions, replace_block, to_markdown,
)


# ── Label rules ──────────────────────────────────────────────────────────────
def test_threshold_rule_edges():
    assert rules.score_to_label(0.25, 0.25, -0.05) == "POSITIVE"      # inclusive
    assert rules.score_to_label(-0.05, 0.25, -0.05) == "NEGATIVE"     # inclusive
    assert rules.score_to_label(0.0, 0.25, -0.05) == "NEUTRAL"
    v = rules.labels_from_scores([0.3, 0.1, -0.2], 0.25, -0.05)
    assert v.tolist() == ["POSITIVE", "NEUTRAL", "NEGATIVE"]


def test_label_from_probs_rules():
    probs = np.array([0.30, 0.38, 0.32])          # neutral is the argmax, score = +0.02
    assert rules.label_from_probs(probs, "argmax") == "NEUTRAL"
    assert rules.label_from_probs(np.array([0.1, 0.2, 0.7]), "thresholds") == "POSITIVE"
    assert rules.label_from_probs(np.array([0.4, 0.5, 0.1]), "thresholds") == "NEGATIVE"   # -0.30
    with pytest.raises(ValueError):
        rules.label_from_probs(probs, "softmax")


def test_default_rule_is_argmax():
    assert rules.LABEL_RULE == "argmax"


# ── Metrics ──────────────────────────────────────────────────────────────────
def test_metrics_known_values():
    y = ["negative", "negative", "neutral", "positive", "positive", "positive"]
    p = ["negative", "neutral", "neutral", "positive", "positive", "negative"]
    cm = confusion(y, p)
    assert cm.tolist() == [[1, 1, 0], [0, 1, 0], [1, 0, 2]]
    m = metrics(y, p)
    assert m["n"] == 6 and np.isclose(m["accuracy"], 4 / 6)
    f1 = [2 * 1 / (2 + 2), 2 * 1 / (2 + 1), 2 * 2 / (2 + 3)]           # 2TP / (pred + true)
    assert np.isclose(m["macro_f1"], np.mean(f1))
    assert np.isclose(m["f1_positive"], 0.8)


def test_metrics_case_insensitive_and_unknown_label():
    assert metrics(["POSITIVE"], ["positive"])["accuracy"] == 1.0
    with pytest.raises(ValueError):
        metrics(["positive"], ["mixed"])


def test_metrics_by_language_has_pooled_row():
    df = pd.DataFrame({"human_sentiment": ["positive", "negative", "neutral", "positive"],
                       "pred": ["positive", "negative", "positive", "positive"],
                       "corpus_language": ["english", "english", "spanish", "spanish"]})
    t = metrics_by_language(df, "pred")
    assert t["language"].tolist() == ["english", "spanish", "All"]
    assert t.set_index("language").loc["All", "n"] == 4
    assert t.set_index("language").loc["english", "accuracy"] == 1.0


# ── Calibration ──────────────────────────────────────────────────────────────
def _synthetic(n=600, seed=0, centre_neu=0.0):
    rng = np.random.default_rng(seed)
    y = np.repeat(["negative", "neutral", "positive"], n // 3)
    centre = pd.Series(y).map({"negative": -0.6, "neutral": centre_neu, "positive": 0.6}).to_numpy()
    return np.clip(centre + rng.normal(0, 0.15, len(y)), -1, 1), y


def test_calibration_finds_separating_band():
    s, y = _synthetic(centre_neu=0.3)                # neutral sits at +0.3: current +0.25 cut is wrong
    fit = calibrate_thresholds(s, y, step=0.02)
    assert fit["neg"] < 0.3 < fit["pos"]
    assert fit["pos"] > 0.4 and fit["macro_f1"] > 0.9
    assert fit["macro_f1"] >= metrics(y, rules.labels_from_scores(s, 0.25, -0.05))["macro_f1"]


def test_calibration_respects_order():
    s, y = _synthetic()
    fit = calibrate_thresholds(s, y, step=0.05)
    assert fit["neg"] < fit["pos"]


def test_compare_rules_rows():
    s, y = _synthetic(n=90)
    df = pd.DataFrame({"score": s, "human_sentiment": y, "corpus_language": "english",
                       "model_label": rules.labels_from_scores(s, 0.3, -0.3)})
    res = compare_rules(df, 0.3, -0.3)
    assert res["rule"].nunique() == 3 and set(res["language"]) == {"english", "All"}
    by_rule = res[res["language"] == "All"].set_index("rule")["macro_f1"]
    assert np.isclose(by_rule.iloc[0], by_rule.iloc[2])   # model label == same thresholds


# ── Loading ──────────────────────────────────────────────────────────────────
def _labels(tmp_path):
    path = tmp_path / "labels.csv"
    pd.DataFrame({"conversation_item_id": ["a", "b", "c", "d"],
                  "human_sentiment": ["positive", "negative", "neutral", "positive"],
                  "corpus_language": ["english", "spanish", "english", "german"],
                  "corpus_split": ["test", "test", "val", "train"]}).to_csv(path, index=False)
    return path


def test_train_split_is_refused(tmp_path):
    with pytest.raises(ValueError, match="fine-tune"):
        load_labels(_labels(tmp_path), splits=("train", "test"))


def test_pipeline_join_on_item_id(tmp_path):
    pkl = tmp_path / "processed.pkl"
    pd.DataFrame({"conversation_item_id": ["a", "b", "c", "d", "z"],
                  "sentiment_score": [0.8, -0.7, 0.1, 0.5, 0.0],
                  "sentiment_label": ["POSITIVE", "NEGATIVE", "NEUTRAL", "POSITIVE", "NEUTRAL"],
                  "language_active": ["ENGLISH", "SPANISH", "ENGLISH", "GERMAN", "ENGLISH"]}).to_pickle(pkl)
    df = pipeline_predictions(pkl, _labels(tmp_path), splits=("test",))
    assert sorted(df["conversation_item_id"]) == ["a", "b"]        # val, train and unlabelled rows out
    assert df["model_label"].tolist() == ["positive", "negative"]


def test_pipeline_missing_file_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="RUN_MODE"):
        pipeline_predictions(tmp_path / "nope.pkl", _labels(tmp_path))


# ── Output helpers ───────────────────────────────────────────────────────────
def test_markdown_and_block_replace(tmp_path):
    md = to_markdown(pd.DataFrame({"Language": ["All"], "Macro-F1": [0.71234]}))
    assert md.splitlines()[2] == "| All | 0.712 |"
    doc = tmp_path / "README.md"
    doc.write_text("a\n<!-- x:start -->\nold\n<!-- x:end -->\nb\n", encoding="utf-8")
    assert replace_block(doc, "x", md)
    text = doc.read_text(encoding="utf-8")
    assert "old" not in text and "0.712" in text and text.startswith("a\n") and text.endswith("b\n")
    assert not replace_block(doc, "missing", "y")


def test_direct_scoring_routes_and_caches(tmp_path, monkeypatch):
    """--source direct with a fake model: routing by corpus language, argmax label, cache reuse."""
    import sys
    import types
    from src.evaluation.sentiment_eval import direct_predictions

    calls = []

    def fake_probs(texts, language):
        calls.append((language, len(texts)))
        hot = {"ENGLISH": 2, "SPANISH": 0}.get(language, 1)
        out = np.full((len(texts), 3), 0.1)
        out[:, hot] = 0.8
        return out

    monkeypatch.setitem(sys.modules, "src.core.sentiment",
                        types.SimpleNamespace(predict_probabilities=fake_probs))
    export = tmp_path / "export.csv"
    pd.DataFrame({"Conversation item ID": ["a", "b", "c", "d"],
                  "Content": ["love it @shop", "no llega", "ok", "gut"]}).to_csv(export, sep=";", index=False)
    cache = tmp_path / "cache.pkl"
    df = direct_predictions(export, _labels(tmp_path), splits=("test",), cache_path=cache)
    assert sorted(calls) == [("ENGLISH", 2), ("SPANISH", 1)]          # val + test scored once, no train
    assert df.set_index("conversation_item_id")["model_label"].to_dict() == {"a": "positive", "b": "negative"}
    assert np.isclose(df["score"].abs(), 0.7).all()
    direct_predictions(export, _labels(tmp_path), splits=("test",), cache_path=cache)
    assert len(calls) == 2                                            # second call reads the cache
