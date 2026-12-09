"""
Sentiment label rules (pure Python: no model, no torch).

Kept apart from ``src/core/sentiment.py`` so the rules can be unit-tested and
calibrated without loading any model (``scripts/calibrate_thresholds.py``).

Score
    sentiment_score = p(positive) - p(negative), from -1 to +1.

Label (``LABEL_RULE``)
    "argmax"      the model's most likely class (default; what the production
                  pipeline uses).
    "thresholds"  POSITIVE when score >= POS_THRESHOLD, NEGATIVE when
                  score <= NEG_THRESHOLD, otherwise NEUTRAL.

The VADER fallback has no class probabilities, so it always uses the thresholds
on its compound score.

After changing the rule or a threshold, run once with
FORCE_FULL_PREPROCESSING = True so history is labelled consistently.
"""

from __future__ import annotations

import numpy as np

LABEL_RULE = "argmax"     # "argmax" | "thresholds"
POS_THRESHOLD = 0.25
NEG_THRESHOLD = -0.05

LABELS = ("NEGATIVE", "NEUTRAL", "POSITIVE")   # Cardiff class order: 0, 1, 2
_VALID_RULES = ("argmax", "thresholds")


def score_to_label(score: float, pos: float | None = None, neg: float | None = None) -> str:
    """Threshold rule on a single score (defaults: POS_THRESHOLD, NEG_THRESHOLD)."""
    pos = POS_THRESHOLD if pos is None else pos
    neg = NEG_THRESHOLD if neg is None else neg
    if score >= pos:
        return "POSITIVE"
    if score <= neg:
        return "NEGATIVE"
    return "NEUTRAL"


def labels_from_scores(scores, pos: float | None = None, neg: float | None = None) -> np.ndarray:
    """Vectorised threshold rule. Positive wins if the two bands overlap (as score_to_label)."""
    pos = POS_THRESHOLD if pos is None else pos
    neg = NEG_THRESHOLD if neg is None else neg
    s = np.asarray(scores, dtype=float)
    return np.where(s >= pos, "POSITIVE", np.where(s <= neg, "NEGATIVE", "NEUTRAL"))


def argmax_label(probs) -> str:
    """Model's own prediction from (p_neg, p_neu, p_pos)."""
    return LABELS[int(np.argmax(probs))]


def label_from_probs(probs, rule: str | None = None) -> str:
    """Label for one row of class probabilities under LABEL_RULE (or the given rule)."""
    rule = LABEL_RULE if rule is None else rule
    if rule not in _VALID_RULES:
        raise ValueError(f"LABEL_RULE = {rule!r} is not valid. Use one of: {', '.join(_VALID_RULES)}")
    if rule == "argmax":
        return argmax_label(probs)
    return score_to_label(float(probs[2]) - float(probs[0]))
