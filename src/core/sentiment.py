"""
Sentiment analysis module for social media text.

Current routing:
- ENGLISH -> twitter-roberta-base-sentiment-latest
- non-ENGLISH -> twitter-xlm-roberta-base-sentiment
- fallback -> VADER

Output columns:
- sentiment_score
- sentiment_label
- text_sentiment_score
- sentiment_model
- sentiment_confidence
"""

# ------------------------------------------------------------------
# IMPORTS
# ------------------------------------------------------------------
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from nltk.sentiment import SentimentIntensityAnalyzer
from scipy.special import softmax
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


# ------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------

# Label rule and thresholds live in sentiment_rules.py (pure Python, unit-tested)
from src.core.sentiment_rules import (  # noqa: E402
    argmax_label, label_from_probs, score_to_label,
)

# Routing
ENGLISH_LANGUAGE = "ENGLISH"
UNKNOWN_LANGUAGE = "UNKNOWN"

ENGLISH_MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MULTILINGUAL_MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

# Safety fallback
ENABLE_VADER_FALLBACK = True

# Inference
DEFAULT_BATCH_SIZE = 32
MAX_LENGTH = 128


# ------------------------------------------------------------------
# MODEL CACHE
# ------------------------------------------------------------------
_EN_TOKENIZER = None
_EN_MODEL = None
_EN_CONFIG = None

_MULTI_TOKENIZER = None
_MULTI_MODEL = None
_MULTI_CONFIG = None

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_VADER_ANALYZER = None
_VADER_INITIALIZED = False
_VADER_WARNING_EMITTED = False


# ------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------
def _is_missing(value) -> bool:
    """
    Safe scalar missing check compatible with Pylance.
    """
    if value is None:
        return True

    try:
        return bool(pd.isna(value))
    except TypeError:
        return False


def _get_text_series(df: pd.DataFrame, column_name: str) -> pd.Series:
    """
    Return a guaranteed string Series for a dataframe column.
    If the column does not exist, create an empty string Series aligned to df.index.
    """
    if column_name in df.columns:
        return df[column_name].fillna("").astype(str)

    return pd.Series("", index=df.index, dtype="string")


def transformer_label_from_probs(row: np.ndarray) -> str:
    """Model-predicted class (argmax). Kept for backwards compatibility."""
    return argmax_label(row)


def normalize_language(language) -> str:
    if _is_missing(language):
        return UNKNOWN_LANGUAGE

    value = str(language).strip().upper()
    return value if value else UNKNOWN_LANGUAGE


def _get_vader_analyzer():
    global _VADER_ANALYZER, _VADER_INITIALIZED

    if _VADER_INITIALIZED:
        return _VADER_ANALYZER

    _VADER_INITIALIZED = True

    try:
        _VADER_ANALYZER = SentimentIntensityAnalyzer()
    except LookupError:
        _VADER_ANALYZER = None

    return _VADER_ANALYZER


def _warn_missing_vader_once() -> None:
    global _VADER_WARNING_EMITTED

    if _VADER_WARNING_EMITTED:
        return

    print(
        "WARNING: VADER lexicon is unavailable. "
        "Fallback sentiment will default to neutral scores."
    )
    _VADER_WARNING_EMITTED = True


def compute_vader_score(text: str) -> float:
    if not isinstance(text, str) or not text.strip():
        return 0.0

    analyzer = _get_vader_analyzer()
    if analyzer is None:
        _warn_missing_vader_once()
        return 0.0

    scores = analyzer.polarity_scores(text)
    return float(scores["compound"])


def get_sentiment_route(language: str) -> str:
    language = normalize_language(language)

    if language == ENGLISH_LANGUAGE:
        return "roberta_en"

    return "xlmr_multi"


def _safe_text(text) -> str:
    if _is_missing(text):
        return ""
    return str(text).strip()


def _load_en_model():
    global _EN_TOKENIZER, _EN_MODEL, _EN_CONFIG

    if _EN_TOKENIZER is None:
        _EN_TOKENIZER = AutoTokenizer.from_pretrained(ENGLISH_MODEL_NAME)
        _EN_CONFIG = AutoConfig.from_pretrained(ENGLISH_MODEL_NAME)
        _EN_MODEL = AutoModelForSequenceClassification.from_pretrained(ENGLISH_MODEL_NAME)
        _EN_MODEL.to(_DEVICE)
        _EN_MODEL.eval()

    return _EN_TOKENIZER, _EN_MODEL, _EN_CONFIG


def _load_multi_model():
    global _MULTI_TOKENIZER, _MULTI_MODEL, _MULTI_CONFIG

    if _MULTI_TOKENIZER is None:
        _MULTI_TOKENIZER = AutoTokenizer.from_pretrained(MULTILINGUAL_MODEL_NAME)
        _MULTI_CONFIG = AutoConfig.from_pretrained(MULTILINGUAL_MODEL_NAME)
        _MULTI_MODEL = AutoModelForSequenceClassification.from_pretrained(MULTILINGUAL_MODEL_NAME)
        _MULTI_MODEL.to(_DEVICE)
        _MULTI_MODEL.eval()

    return _MULTI_TOKENIZER, _MULTI_MODEL, _MULTI_CONFIG


def _extract_probabilities(
    texts: list[str],
    tokenizer,
    model,
) -> np.ndarray:
    encoded = tokenizer(
        texts,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
    )

    encoded = {k: v.to(_DEVICE) for k, v in encoded.items()}

    with torch.no_grad():
        output = model(**encoded)

    logits = output.logits.detach().cpu().numpy()
    probs = softmax(logits, axis=1)

    return probs


def _map_probs_to_outputs(
    probs: np.ndarray,
) -> list[tuple[float, str, float]]:
    """
    Convert transformer probabilities to:
    (sentiment_score, sentiment_label, text_sentiment_score)

    Logic:
    - sentiment_score = p_pos - p_neg
    - sentiment_label = LABEL_RULE in sentiment_rules.py
      ("argmax" = model-predicted class, "thresholds" = score cut-offs)
    - text_sentiment_score = raw transformer score for traceability

    Cardiff models assumption:
    0 = negative
    1 = neutral
    2 = positive
    """
    results = []

    for row in probs:
        p_neg = float(row[0])
        p_pos = float(row[2])

        final_score = p_pos - p_neg
        label = label_from_probs(row)
        raw_score = final_score

        results.append((final_score, label, raw_score))

    return results


def predict_probabilities(
    texts: list[str],
    language: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> np.ndarray:
    """
    Class probabilities (p_neg, p_neu, p_pos) for texts in one language,
    routed like the pipeline (English -> RoBERTa, others -> XLM-R).
    Used by scripts/evaluate_sentiment.py --source direct.
    """
    route = get_sentiment_route(language)
    loader = _load_en_model if route == "roberta_en" else _load_multi_model
    tokenizer, model, _ = loader()
    out = [
        _extract_probabilities([_safe_text(t) for t in texts[i:i + batch_size]], tokenizer, model)
        for i in range(0, len(texts), batch_size)
    ]
    return np.vstack(out) if out else np.empty((0, 3))


def _run_transformer_batch(
    texts: list[str],
    route: str,
) -> list[tuple[float, str, float, str, float]]:
    if not texts:
        return []

    if route == "roberta_en":
        tokenizer, model, _ = _load_en_model()
        model_name = "roberta_en"
    else:
        tokenizer, model, _ = _load_multi_model()
        model_name = "xlmr_multi"

    probs = _extract_probabilities(texts, tokenizer, model)
    mapped = _map_probs_to_outputs(probs)

    results = []
    for i, triple in enumerate(mapped):
        confidence = float(np.max(probs[i]))
        results.append((triple[0], triple[1], triple[2], model_name, confidence))

    return results


def _fallback_result(text: str) -> tuple[float, str, float, str, float]:
    analyzer = _get_vader_analyzer()
    if analyzer is None:
        _warn_missing_vader_once()
        return 0.0, "NEUTRAL", 0.0, "neutral_fallback_no_vader", 0.0

    score = compute_vader_score(text)
    label = score_to_label(score)
    confidence = abs(score)
    return score, label, score, "vader_fallback", float(confidence)



# ------------------------------------------------------------------
# MAIN ENTRY
# ------------------------------------------------------------------
def apply_sentiment_analysis(
    df: pd.DataFrame,
    batch_size: int = DEFAULT_BATCH_SIZE,
    language_column: str = "language_final",
) -> pd.DataFrame:
    """
    Apply language-routed sentiment analysis.

    Expected input columns:
    - language column selected by `language_column`
    - vader_text
    - transformer_text
    - content

    Adds:
    - sentiment_score
    - sentiment_label
    - text_sentiment_score
    - sentiment_model
    - sentiment_confidence
    """
    df = df.copy()

    # --------------------------------------------------------------
    # Normalize required inputs
    # --------------------------------------------------------------
    if language_column not in df.columns:
        df[language_column] = pd.Series(
            UNKNOWN_LANGUAGE,
            index=df.index,
            dtype="string"
        )

    if "vader_text" not in df.columns:
        df["vader_text"] = _get_text_series(df, "content")

    if "transformer_text" not in df.columns:
        df["transformer_text"] = _get_text_series(df, "content")

    df["sentiment_language"] = df[language_column].apply(normalize_language)
    df["sentiment_language_column"] = language_column
    df["sentiment_route"] = df["sentiment_language"].apply(get_sentiment_route)

    # Initialize outputs
    df["sentiment_score"] = np.nan
    df["sentiment_label"] = pd.NA
    df["text_sentiment_score"] = np.nan
    df["sentiment_model"] = pd.NA
    df["sentiment_confidence"] = np.nan

    # --------------------------------------------------------------
    # Transformer routes
    # --------------------------------------------------------------
    for route_name in ["roberta_en", "xlmr_multi"]:
        route_idx = df.index[df["sentiment_route"] == route_name].tolist()

        if not route_idx:
            continue

        route_texts = [
            _safe_text(df.at[idx, "transformer_text"])
            for idx in route_idx
        ]
        
        total_batches = (len(route_idx) + batch_size - 1) // batch_size
        print(
            f"▶ Sentiment route '{route_name}' started | "
            f"rows={len(route_idx)} | batch_size={batch_size} | batches={total_batches}"
        )

        for batch_num, start in enumerate(range(0, len(route_idx), batch_size), start=1):
            batch_idx = route_idx[start:start + batch_size]
            batch_texts = route_texts[start:start + batch_size]

            try:
                batch_results = _run_transformer_batch(
                    batch_texts,
                    route=route_name
                )

                for idx, result in zip(batch_idx, batch_results):
                    df.at[idx, "sentiment_score"] = result[0]
                    df.at[idx, "sentiment_label"] = result[1]
                    df.at[idx, "text_sentiment_score"] = result[2]
                    df.at[idx, "sentiment_model"] = result[3]
                    df.at[idx, "sentiment_confidence"] = result[4]
                    
                # Print progress every 10 batches, plus first and last batch
                if batch_num == 1 or batch_num % 10 == 0 or batch_num == total_batches:
                    sample_label = batch_results[0][1] if batch_results else "NA"
                    sample_score = round(float(batch_results[0][0]), 4) if batch_results else None
                    sample_model = batch_results[0][3] if batch_results else route_name

                    print(
                        f"   Batch {batch_num}/{total_batches} | "
                        f"model={sample_model} | "
                        f"sample_label={sample_label} | "
                        f"sample_score={sample_score}")
            
            except Exception as e:
                print(
                    f"⚠ Transformer batch failed on route '{route_name}' "
                    f"(batch {batch_num}/{total_batches}). "
                    f"Using VADER fallback. Error: {e}"
                )
                
                if not ENABLE_VADER_FALLBACK:
                    raise

                for idx in batch_idx:
                    fallback = _fallback_result(
                        _safe_text(df.at[idx, "vader_text"])
                    )
                    df.at[idx, "sentiment_score"] = fallback[0]
                    df.at[idx, "sentiment_label"] = fallback[1]
                    df.at[idx, "text_sentiment_score"] = fallback[2]
                    df.at[idx, "sentiment_model"] = fallback[3]
                    df.at[idx, "sentiment_confidence"] = fallback[4]
                    
                print(
                    f"   Fallback complete | batch {batch_num}/{total_batches} | "
                    f"model=vader_fallback"
                )
                
        print(f"✅ Sentiment route '{route_name}' completed")
    
    # --------------------------------------------------------------
    # Final cleanup
    # --------------------------------------------------------------
    df["sentiment_score"] = pd.to_numeric(
        df["sentiment_score"],
        errors="coerce"
    ).fillna(0.0)

    df["text_sentiment_score"] = pd.to_numeric(
        df["text_sentiment_score"],
        errors="coerce"
    ).fillna(0.0)

    df["sentiment_label"] = df["sentiment_label"].fillna("NEUTRAL")
    df["sentiment_model"] = df["sentiment_model"].fillna("unknown")

    df["sentiment_confidence"] = pd.to_numeric(
        df["sentiment_confidence"],
        errors="coerce"
    ).fillna(0.0)

    return df
