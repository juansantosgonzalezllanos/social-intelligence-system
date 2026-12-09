"""
Standalone language detection module for the SIS core layer.

This module is intentionally narrow in scope:
    - it does not own text normalization
    - it does not duplicate preprocessing logic
    - it expects transformer-ready text from preprocessing

Intended future workflow:
    preprocessing -> language detection -> language governance -> sentiment

Default strategy:
    - primary detector: papluca/xlm-roberta-base-language-detection
    - fallback detector: jb2k/bert-base-multilingual-cased-language-detection

The primary model is a strong default for the current SIS markets. The fallback
model is used when the primary prediction is weak or conflicts with market
language expectations.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import unicodedata
from typing import Any, Protocol, Sequence, cast

import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


# ------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------
PRIMARY_MODEL_NAME = "papluca/xlm-roberta-base-language-detection"
FALLBACK_MODEL_NAME = "jb2k/bert-base-multilingual-cased-language-detection"
DEFAULT_BATCH_SIZE = 32
DEFAULT_MAX_LENGTH = 128
DEFAULT_TOP_K = 3
MIN_TEXT_LENGTH = 5
MIN_ALPHA_CHARS = 3
UNKNOWN_LANGUAGE = "UNKNOWN"
EMOJI_ONLY_DEFAULT_LANGUAGE = "ENGLISH"
PRIMARY_CONFIDENCE_THRESHOLD = 0.90


# ------------------------------------------------------------------
# LIGHTWEIGHT GOVERNANCE
# ------------------------------------------------------------------
# Market rules and aliases are shared with preprocessing (gate 05): see src/core/markets.py
from src.core.markets import COUNTRY_ALIAS_MAP, COUNTRY_LANGUAGE_MAP, allowed_languages  # noqa: E402


# ------------------------------------------------------------------
# LABEL NORMALIZATION
# ------------------------------------------------------------------
LANGUAGE_ALIAS_MAP = {
    "ar": "ARABIC",
    "arabic": "ARABIC",
    "basque": "BASQUE",
    "bg": "BULGARIAN",
    "bulgarian": "BULGARIAN",
    "breton": "BRETON",
    "ca": "CATALAN",
    "catalan": "CATALAN",
    "chinese": "CHINESE",
    "chinese china": "CHINESE",
    "chinese hongkong": "CHINESE",
    "chinese taiwan": "CHINESE",
    "chuvash": "CHUVASH",
    "cs": "CZECH",
    "czech": "CZECH",
    "de": "GERMAN",
    "german": "GERMAN",
    "dhivehi": "DHIVEHI",
    "dutch": "DUTCH",
    "el": "GREEK",
    "en": "ENGLISH",
    "english": "ENGLISH",
    "esperanto": "ESPERANTO",
    "estonian": "ESTONIAN",
    "eu": "BASQUE",
    "es": "SPANISH",
    "spanish": "SPANISH",
    "fr": "FRENCH",
    "french": "FRENCH",
    "frisian": "FRISIAN",
    "georgian": "GEORGIAN",
    "greek": "GREEK",
    "hakha chin": "HAKHA_CHIN",
    "hi": "HINDI",
    "hindi": "HINDI",
    "id": "INDONESIAN",
    "indonesian": "INDONESIAN",
    "interlingua": "INTERLINGUA",
    "it": "ITALIAN",
    "italian": "ITALIAN",
    "ja": "JAPANESE",
    "japanese": "JAPANESE",
    "kabyle": "KABYLE",
    "kinyarwanda": "KINYARWANDA",
    "kyrgyz": "KYRGYZ",
    "latvian": "LATVIAN",
    "maltese": "MALTESE",
    "mongolian": "MONGOLIAN",
    "nl": "DUTCH",
    "persian": "PERSIAN",
    "pl": "POLISH",
    "polish": "POLISH",
    "portuguese": "PORTUGUESE",
    "pt": "PORTUGUESE",
    "romanian": "ROMANIAN",
    "romansh sursilvan": "ROMANSH_SURSILVAN",
    "ru": "RUSSIAN",
    "russian": "RUSSIAN",
    "sakha": "SAKHA",
    "slovenian": "SLOVENIAN",
    "sw": "SWAHILI",
    "swahili": "SWAHILI",
    "swedish": "SWEDISH",
    "ta": "TAMIL",
    "tamil": "TAMIL",
    "tatar": "TATAR",
    "thai": "THAI",
    "th": "THAI",
    "tr": "TURKISH",
    "turkish": "TURKISH",
    "ur": "URDU",
    "urdu": "URDU",
    "ukranian": "UKRAINIAN",
    "ukrainian": "UKRAINIAN",
    "unknown": "UNKNOWN",
    "vi": "VIETNAMESE",
    "vietnamese": "VIETNAMESE",
    "welsh": "WELSH",
    "zh": "CHINESE",
}

JB2K_LABEL_SEQUENCE = [
    "ARABIC",
    "BASQUE",
    "BRETON",
    "CATALAN",
    "CHINESE",
    "CHINESE",
    "CHINESE",
    "CHUVASH",
    "CZECH",
    "DHIVEHI",
    "DUTCH",
    "ENGLISH",
    "ESPERANTO",
    "ESTONIAN",
    "FRENCH",
    "FRISIAN",
    "GEORGIAN",
    "GERMAN",
    "GREEK",
    "HAKHA_CHIN",
    "INDONESIAN",
    "INTERLINGUA",
    "ITALIAN",
    "JAPANESE",
    "KABYLE",
    "KINYARWANDA",
    "KYRGYZ",
    "LATVIAN",
    "MALTESE",
    "MONGOLIAN",
    "PERSIAN",
    "POLISH",
    "PORTUGUESE",
    "ROMANIAN",
    "ROMANSH_SURSILVAN",
    "RUSSIAN",
    "SAKHA",
    "SLOVENIAN",
    "SPANISH",
    "SWEDISH",
    "TAMIL",
    "TATAR",
    "TURKISH",
    "UKRAINIAN",
    "WELSH",
]

JB2K_LABEL_MAP = {
    f"LABEL_{index}": language
    for index, language in enumerate(JB2K_LABEL_SEQUENCE)
}


# ------------------------------------------------------------------
# DATA STRUCTURES
# ------------------------------------------------------------------
@dataclass(frozen=True)
class LanguagePrediction:
    language: str
    raw_label: str
    confidence: float
    model_name: str
    reason: str
    top_candidates: list[dict[str, Any]]


class BatchLanguageDetector(Protocol):
    def predict_batch(
        self,
        texts: Sequence[Any],
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> list[LanguagePrediction]:
        ...


# ------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------
def _is_missing(value: Any) -> bool:
    if value is None:
        return True

    try:
        return bool(pd.isna(value))
    except TypeError:
        return False


def _coerce_model_text(text: Any) -> str:
    """
    Minimal input guard for text that has already been prepared upstream.
    """
    if _is_missing(text):
        return ""

    return str(text).strip()


def _has_letter(text: str) -> bool:
    return any(char.isalpha() for char in text)


def _strip_emojis_and_symbols(text: str) -> str:
    cleaned_chars: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        if category.startswith("S"):
            cleaned_chars.append(" ")
            continue

        if category == "Cn":
            cleaned_chars.append(" ")
            continue

        cleaned_chars.append(char)

    return "".join(cleaned_chars)


def prepare_language_detection_text(text: Any) -> str:
    """
    Apply detector-specific cleanup on already preprocessed transformer text.

    We remove tokens that commonly distort language detection without carrying
    language signal:
        - mention placeholders and raw mentions
        - URL placeholders and raw URLs
        - emoji / symbol noise
    """
    cleaned = _coerce_model_text(text)
    if not cleaned:
        return ""

    cleaned = re.sub(r"@\w+", " ", cleaned)
    cleaned = re.sub(r"\b@user\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bhttp\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"http\S+|www\S+", " ", cleaned)
    cleaned = _strip_emojis_and_symbols(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _count_alpha_chars(text: str) -> int:
    return sum(1 for char in text if char.isalpha())


def _normalize_label_key(label: Any) -> str:
    if _is_missing(label):
        return ""

    key = str(label).strip().lower()
    key = key.replace("_", " ").replace("-", " ")
    key = re.sub(r"\s+", " ", key).strip()
    return key


def normalize_detected_language(label: Any) -> str:
    """
    Map model labels into the SIS uppercase language convention.
    """
    key = _normalize_label_key(label)

    if not key:
        return UNKNOWN_LANGUAGE

    jb2k_language = JB2K_LABEL_MAP.get(str(label).strip().upper())
    if jb2k_language is not None:
        return jb2k_language

    if key in LANGUAGE_ALIAS_MAP:
        return LANGUAGE_ALIAS_MAP[key]

    return re.sub(r"\s+", "_", key.upper())


def _normalize_country(country: Any) -> str:
    if _is_missing(country):
        return "UNKNOWN"

    value = str(country).strip().upper()
    if not value:
        return "UNKNOWN"

    return COUNTRY_ALIAS_MAP.get(value, value)


def _allowed_languages_for_country(country: Any) -> set[str] | None:
    return allowed_languages(_normalize_country(country))


def _is_language_allowed_for_country(country: Any, language: str) -> bool:
    allowed_languages = _allowed_languages_for_country(country)
    if allowed_languages is None:
        return True

    return language in allowed_languages


def _build_non_model_prediction(reason: str, model_name: str) -> LanguagePrediction:
    return LanguagePrediction(
        language=UNKNOWN_LANGUAGE,
        raw_label=UNKNOWN_LANGUAGE,
        confidence=0.0,
        model_name=model_name,
        reason=reason,
        top_candidates=[],
    )


def _serialize_candidates(prediction: LanguagePrediction | None) -> str:
    if prediction is None:
        return json.dumps([], ensure_ascii=True)

    return json.dumps(prediction.top_candidates, ensure_ascii=True)


def _should_request_fallback(
    primary_prediction: LanguagePrediction,
    country: Any,
    *,
    primary_confidence_threshold: float,
    run_fallback_for_all: bool,
) -> bool:
    if primary_prediction.reason != "model":
        return False

    if run_fallback_for_all:
        return True

    if primary_prediction.confidence < primary_confidence_threshold:
        return True

    if not _is_language_allowed_for_country(country, primary_prediction.language):
        return True

    return False


def _resolve_prediction(
    primary_prediction: LanguagePrediction,
    fallback_prediction: LanguagePrediction | None,
    country: Any,
    *,
    primary_confidence_threshold: float,
) -> tuple[str, str, str]:
    if primary_prediction.reason != "model":
        if primary_prediction.reason == "emoji_only_or_no_letters":
            return (
                EMOJI_ONLY_DEFAULT_LANGUAGE,
                "emoji_only_default_english",
                "rule_default_english",
            )

        return UNKNOWN_LANGUAGE, primary_prediction.reason, primary_prediction.model_name

    primary_allowed = _is_language_allowed_for_country(country, primary_prediction.language)

    if fallback_prediction is None or fallback_prediction.reason != "model":
        if primary_allowed:
            return primary_prediction.language, "primary_accepted", primary_prediction.model_name

        return (
            primary_prediction.language,
            "primary_country_mismatch_no_fallback",
            primary_prediction.model_name,
        )

    fallback_allowed = _is_language_allowed_for_country(country, fallback_prediction.language)

    if not primary_allowed and fallback_allowed:
        return fallback_prediction.language, "fallback_country_override", fallback_prediction.model_name

    if primary_prediction.confidence < primary_confidence_threshold:
        if fallback_allowed and fallback_prediction.confidence >= primary_prediction.confidence:
            return fallback_prediction.language, "fallback_low_confidence", fallback_prediction.model_name

        if primary_allowed:
            return primary_prediction.language, "primary_retained_low_confidence", primary_prediction.model_name

        if fallback_allowed:
            return fallback_prediction.language, "fallback_low_confidence", fallback_prediction.model_name

    if primary_allowed:
        return primary_prediction.language, "primary_accepted", primary_prediction.model_name

    if fallback_allowed and fallback_prediction.confidence > primary_prediction.confidence:
        return fallback_prediction.language, "fallback_higher_confidence", fallback_prediction.model_name

    return primary_prediction.language, "primary_country_mismatch", primary_prediction.model_name


# ------------------------------------------------------------------
# MODEL
# ------------------------------------------------------------------
class HuggingFaceLanguageDetector:
    """
    Lazy-loading language detector built on a Hugging Face sequence classifier.
    """

    def __init__(
        self,
        model_name: str,
        max_length: int = DEFAULT_MAX_LENGTH,
        top_k: int = DEFAULT_TOP_K,
        device: str | None = None,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        self.model_name = model_name
        self.max_length = max_length
        self.top_k = top_k
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self._tokenizer = None
        self._model = None
        self._config = None

    def _load(self) -> None:
        if self._tokenizer is not None:
            return

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._config = AutoConfig.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()

    def _get_label(self, index: int) -> str:
        if self._config is None:
            raise RuntimeError("Language detector config is not loaded.")

        id2label = getattr(self._config, "id2label", None)
        if not isinstance(id2label, dict):
            return UNKNOWN_LANGUAGE

        label_map = cast(dict[Any, Any], id2label)
        label = label_map.get(index)
        if label is None:
            label = label_map.get(str(index))

        if label is None:
            return UNKNOWN_LANGUAGE

        raw_label = str(label)
        if self.model_name == FALLBACK_MODEL_NAME:
            mapped_label = JB2K_LABEL_MAP.get(raw_label.upper())
            if mapped_label is not None:
                return mapped_label

        return raw_label

    def predict(self, text: Any) -> LanguagePrediction:
        return self.predict_batch([text])[0]

    def predict_batch(
        self,
        texts: Sequence[Any],
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> list[LanguagePrediction]:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        original_texts = [_coerce_model_text(text) for text in texts]
        model_texts = [prepare_language_detection_text(text) for text in original_texts]
        results: list[LanguagePrediction | None] = [None] * len(model_texts)

        valid_items: list[tuple[int, str]] = []
        for idx, text in enumerate(model_texts):
            if not text:
                original_text = original_texts[idx]
                if original_text and not _has_letter(original_text):
                    results[idx] = _build_non_model_prediction("emoji_only_or_no_letters", self.model_name)
                else:
                    results[idx] = _build_non_model_prediction("empty_text", self.model_name)
                continue

            if not _has_letter(text):
                results[idx] = _build_non_model_prediction("emoji_only_or_no_letters", self.model_name)
                continue

            if _count_alpha_chars(text) < MIN_ALPHA_CHARS:
                results[idx] = _build_non_model_prediction("low_linguistic_signal", self.model_name)
                continue

            valid_items.append((idx, text))

        if not valid_items:
            return [result for result in results if result is not None]

        self._load()
        assert self._tokenizer is not None
        assert self._model is not None

        short_name = self.model_name.split("/")[-1]
        total_batches = (len(valid_items) + batch_size - 1) // batch_size
        print(
            f"▶ Language detection '{short_name}' started | "
            f"rows={len(valid_items)} | batch_size={batch_size} | batches={total_batches}"
        )

        for batch_num, start in enumerate(range(0, len(valid_items), batch_size), start=1):
            chunk = valid_items[start:start + batch_size]
            batch_indices = [item[0] for item in chunk]
            batch_texts = [item[1] for item in chunk]

            encoded = self._tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=self.max_length,
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}

            with torch.no_grad():
                logits = self._model(**encoded).logits

            probabilities = torch.softmax(logits, dim=-1).cpu()
            top_k = min(self.top_k, probabilities.shape[1])
            top_values, top_indices = torch.topk(probabilities, k=top_k, dim=1)

            for row_idx, source_idx in enumerate(batch_indices):
                raw_label = self._get_label(int(top_indices[row_idx][0].item()))
                top_candidates: list[dict[str, Any]] = []

                for score_tensor, index_tensor in zip(top_values[row_idx], top_indices[row_idx]):
                    candidate_raw = self._get_label(int(index_tensor.item()))
                    top_candidates.append(
                        {
                            "raw_label": candidate_raw,
                            "language": normalize_detected_language(candidate_raw),
                            "confidence": round(float(score_tensor.item()), 6),
                        }
                    )

                results[source_idx] = LanguagePrediction(
                    language=normalize_detected_language(raw_label),
                    raw_label=raw_label,
                    confidence=float(top_values[row_idx][0].item()),
                    model_name=self.model_name,
                    reason="model",
                    top_candidates=top_candidates,
                )

            if batch_num == 1 or batch_num % 10 == 0 or batch_num == total_batches:
                sample = results[batch_indices[0]]
                sample_lang = sample.language if sample is not None else "NA"
                sample_conf = round(sample.confidence, 4) if sample is not None else None
                print(
                    f"   Batch {batch_num}/{total_batches} | "
                    f"model={short_name} | "
                    f"sample_lang={sample_lang} | "
                    f"sample_conf={sample_conf}"
                )

        print(f"✅ Language detection '{short_name}' completed")
        return [result for result in results if result is not None]


# ------------------------------------------------------------------
# DATAFRAME API
# ------------------------------------------------------------------
def detect_languages(
    df: pd.DataFrame,
    *,
    text_column: str = "transformer_text",
    country_column: str | None = "country",
    primary_detector: BatchLanguageDetector | None = None,
    fallback_detector: BatchLanguageDetector | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    primary_confidence_threshold: float = PRIMARY_CONFIDENCE_THRESHOLD,
    run_fallback_for_all: bool = False,
) -> pd.DataFrame:
    """
    Run language detection over a dataframe and append model-specific and
    validated language outputs.

    By default this consumes `transformer_text`, which should already exist
    after preprocessing text preparation.
    """
    if text_column not in df.columns:
        raise KeyError(f"Column '{text_column}' not found in dataframe.")

    if country_column is not None and country_column not in df.columns:
        raise KeyError(f"Column '{country_column}' not found in dataframe.")

    texts = df[text_column].tolist()
    countries = df[country_column].tolist() if country_column is not None else [None] * len(df)

    if primary_detector is None:
        primary_detector = HuggingFaceLanguageDetector(PRIMARY_MODEL_NAME)

    primary_predictions = primary_detector.predict_batch(texts, batch_size=batch_size)

    fallback_requests: list[int] = []
    for idx, prediction in enumerate(primary_predictions):
        if _should_request_fallback(
            prediction,
            countries[idx],
            primary_confidence_threshold=primary_confidence_threshold,
            run_fallback_for_all=run_fallback_for_all,
        ):
            fallback_requests.append(idx)

    fallback_predictions: list[LanguagePrediction | None] = [None] * len(primary_predictions)
    if fallback_requests:
        print(f"   {len(fallback_requests)}/{len(primary_predictions)} rows routed to fallback detector")
        if fallback_detector is None:
            fallback_detector = HuggingFaceLanguageDetector(FALLBACK_MODEL_NAME)

        fallback_texts = [texts[idx] for idx in fallback_requests]
        fallback_results = fallback_detector.predict_batch(fallback_texts, batch_size=batch_size)

        for row_idx, prediction in zip(fallback_requests, fallback_results):
            fallback_predictions[row_idx] = prediction

    validated_languages: list[str] = []
    validation_reasons: list[str] = []
    validation_models: list[str] = []

    for idx, primary_prediction in enumerate(primary_predictions):
        validated_language, validation_reason, validation_model = _resolve_prediction(
            primary_prediction,
            fallback_predictions[idx],
            countries[idx],
            primary_confidence_threshold=primary_confidence_threshold,
        )
        validated_languages.append(validated_language)
        validation_reasons.append(validation_reason)
        validation_models.append(validation_model)

    df_out = df.copy()
    df_out["language_papluca"] = [prediction.language for prediction in primary_predictions]
    df_out["language_papluca_raw"] = [prediction.raw_label for prediction in primary_predictions]
    df_out["language_papluca_confidence"] = [prediction.confidence for prediction in primary_predictions]
    df_out["language_papluca_model"] = [prediction.model_name for prediction in primary_predictions]
    df_out["language_papluca_reason"] = [prediction.reason for prediction in primary_predictions]
    df_out["language_papluca_top_candidates"] = [
        _serialize_candidates(prediction) for prediction in primary_predictions
    ]

    df_out["language_jb2k"] = [
        prediction.language if prediction is not None else pd.NA
        for prediction in fallback_predictions
    ]
    df_out["language_jb2k_raw"] = [
        prediction.raw_label if prediction is not None else pd.NA
        for prediction in fallback_predictions
    ]
    df_out["language_jb2k_confidence"] = [
        prediction.confidence if prediction is not None else pd.NA
        for prediction in fallback_predictions
    ]
    df_out["language_jb2k_model"] = [
        prediction.model_name if prediction is not None else pd.NA
        for prediction in fallback_predictions
    ]
    df_out["language_jb2k_reason"] = [
        prediction.reason if prediction is not None else "not_run"
        for prediction in fallback_predictions
    ]
    df_out["language_jb2k_top_candidates"] = [
        _serialize_candidates(prediction) for prediction in fallback_predictions
    ]

    df_out["validated_language"] = validated_languages
    df_out["language_validation_reason"] = validation_reasons
    df_out["language_validation_model"] = validation_models

    return df_out


__all__ = [
    "COUNTRY_LANGUAGE_MAP",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_MAX_LENGTH",
    "DEFAULT_TOP_K",
    "FALLBACK_MODEL_NAME",
    "HuggingFaceLanguageDetector",
    "JB2K_LABEL_MAP",
    "EMOJI_ONLY_DEFAULT_LANGUAGE",
    "LanguagePrediction",
    "MIN_ALPHA_CHARS",
    "MIN_TEXT_LENGTH",
    "PRIMARY_CONFIDENCE_THRESHOLD",
    "PRIMARY_MODEL_NAME",
    "UNKNOWN_LANGUAGE",
    "detect_languages",
    "normalize_detected_language",
    "prepare_language_detection_text",
]
