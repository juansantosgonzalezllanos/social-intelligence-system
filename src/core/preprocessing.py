"""
Preprocessing module to transform raw social media data into a clean, analysis-ready dataset.

Scope (MVP):
    - UK & IE markets
    - Instagram and TikTok channels

Pipeline:
    1. Load raw CSV
    2. Normalize column names
    3. Select & rename relevant columns
    4. Remove brand-authored content
    5. Filter by channel and network
    6. Derive country from channel metadata
    7. Consolidate language (detected + corrected)
    8. Filter language by country rules
    9. Parse UTC timestamps into datetime
    10. Derive structural features (reply flag, emoji presence, engagement metrics)
    11. Create sentiment-ready text (light cleaning: remove mentions, normalize hashtags)
    12. Create NLP-ready text (aggressive cleaning for tokenization)
    13. Tokenization, POS tagging and lemmatization
    14. Derive analytical layers:
        - topic_tokens (nouns → "what people talk about")
        - sentiment_tokens (adjectives/adverbs → "how people express sentiment")
    15. Final dataset validation and cleanup
    16. Save processed dataset

Text architecture (critical design):
    - content → raw, unmodified text (source of truth)
    - transformer_text / vader_text → lightly cleaned text for the sentiment models (keep emojis, punctuation, casing)
    - clean_text → aggressively cleaned text for NLP tasks (tokenization, topic modeling)

This separation ensures:
    - Accurate sentiment scoring (preserving linguistic signals)
    - High-quality topic extraction and network analysis

Additional features:
    - POS tagging for semantic filtering
    - Custom stopwords for domain-specific noise reduction
"""

# ------------------------------------------------------------------
# IMPORTS
# ------------------------------------------------------------------
import pandas as pd
import numpy as np
import re
import string
import emoji
import csv
import unicodedata
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk import pos_tag
from nltk.corpus import wordnet

from config import BRAND_ALIASES, BRAND_HANDLE_PREFIX, BRAND_NAME
from src.paths import data_dir


# ------------------------------------------------------------------
# NLTK setup
# ------------------------------------------------------------------
_NLTK_RESOURCE_PATHS = {
    "punkt": "tokenizers/punkt",
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
}

_NLTK_RESOURCE_STATUS: dict[str, bool] | None = None
_NLTK_FALLBACK_WARNED = False


CUSTOM_STOPWORDS = {
    # Brand (from config.py)
    *{w for alias in BRAND_ALIASES for w in alias.lower().split()},
    *{alias.lower().replace(" ", "") for alias in BRAND_ALIASES},
    
    # Business common words

    # Social filler
    "hello", "hi", "hey", "thanks", "thank", "bye", "goodbye", "please",

    # Generic verbs
    "get", "make", "go", "come", "messaging", "contact", "taking",

    # Aux verbs / weak words
    "be", "have", "do", "say", "let", "getting",

    # Temporal / filler
    "today", "just", "really", "now", "day", "year", "month", "week", "later", "still", "already", "morning", "night", "afternoon", "evening", "soon", 
    
    # Others
    "also", "ive", "support", "amy", "something", "anything", "back", "someone"
}


# ------------------------------------------------------------------
# COUNTRY LANGUAGE MAPPING
# ------------------------------------------------------------------
# Shared with language detection: see src/core/markets.py
from src.core.markets import COUNTRY_ALIAS_MAP, COUNTRY_LANGUAGE_MAP, allowed_languages  # noqa: E402,F401


# ------------------------------------------------------------------
# HELPER FUNCTIONS
# ------------------------------------------------------------------

def fix_mojibake(text: str) -> str:
    """
    Fix common UTF-8 / Latin-1 mojibake issues safely.
    """
    if not isinstance(text, str):
        return text

    # Heuristic: only fix if common mojibake markers are present
    if any(bad in text for bad in ["â", "ð", "Ã"]):
        try:
            return text.encode("latin1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return text

    return text


# Derive the country from the channel name
def derive_country(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive country from channel_name and normalize channel aliases.
    Example:
    - 'JSG Inc UK&IE' -> 'UK&IE'   (channel names are "<BRAND_NAME> <Market>")
    """
    df = df.copy()

    raw_country = (
        df["channel_name"]
        .str.extract(rf"^{re.escape(BRAND_NAME)}\s+(.+)$", expand=False)
        .fillna("UNKNOWN")
        .str.upper()
        .str.strip()
    )

    df["country_raw"] = raw_country
    df["country"] = raw_country.replace(COUNTRY_ALIAS_MAP)

    return df


def _ensure_nltk_resource(download_name: str, resource_path: str) -> bool:
    try:
        nltk.data.find(resource_path)
        return True
    except LookupError:
        try:
            nltk.download(download_name, quiet=True)
            return True
        except Exception:
            return False


def _get_nltk_resource_status() -> dict[str, bool]:
    global _NLTK_RESOURCE_STATUS

    if _NLTK_RESOURCE_STATUS is None:
        _NLTK_RESOURCE_STATUS = {
            download_name: _ensure_nltk_resource(download_name, resource_path)
            for download_name, resource_path in _NLTK_RESOURCE_PATHS.items()
        }

    return _NLTK_RESOURCE_STATUS.copy()


def _warn_nltk_fallback_once(resource_status: dict[str, bool]) -> None:
    global _NLTK_FALLBACK_WARNED

    if _NLTK_FALLBACK_WARNED or all(resource_status.values()):
        return

    missing = [
        name
        for name, is_available in resource_status.items()
        if not is_available
    ]
    print(
        "WARNING: Some NLTK resources are unavailable. "
        "Using reduced text-processing fallback for: "
        f"{missing}"
    )
    _NLTK_FALLBACK_WARNED = True

# Text normalization helpers
def normalize_social_text(text: str) -> str:
    """
    Normalize social text while preserving meaning-bearing cues.

    Keeps:
    - emojis
    - punctuation
    - casing

    Normalizes:
    - mojibake
    - unicode variants
    - whitespace
    - line breaks
    """
    if not isinstance(text, str):
        return ""

    text = fix_mojibake(text)
    text = unicodedata.normalize("NFKC", text)

    # Remove zero-width / invisible noise
    text = re.sub(r"[\u200b-\u200f\uFEFF]", "", text)

    # Normalize line breaks / tabs
    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def build_vader_text(text: str) -> str:
    """
    Build VADER-oriented text.

    Preserves:
    - punctuation
    - emojis
    - casing

    Applies only light cleaning:
    - remove mentions
    - strip hashtags to plain words
    - normalize whitespace
    """
    text = normalize_social_text(text)

    if not text:
        return ""

    # Remove mentions for cleaner sentiment interpretation
    text = re.sub(r"@\w+", "", text)

    # Convert hashtags to lexical words
    text = re.sub(r"#(\w+)", r"\1", text)

    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_transformer_text(text: str) -> str:
    """
    Build transformer-oriented text.

    Preserves:
    - punctuation
    - emojis
    - overall sentence structure

    Normalizes:
    - usernames -> @user
    - URLs -> http
    - hashtags -> lexical word
    """
    text = normalize_social_text(text)

    if not text:
        return ""

    # Standard placeholders improve consistency for social models
    text = re.sub(r"@\w+", "@user", text)
    text = re.sub(r"http\S+|www\S+", "http", text)
    text = re.sub(r"#(\w+)", r"\1", text)

    text = re.sub(r"\s+", " ", text).strip()
    return text


# ------------------------------------------------------------------
# POS-based token selectors
# ------------------------------------------------------------------

TOPIC_POS = {"NN", "NNS", "NNP", "NNPS"}
SENTIMENT_POS = {
    "JJ", "JJR", "JJS",      # adjectives
    "RB", "RBR", "RBS",      # adverbs
    "VBG"                   # gerunds / participles (emotional verbs)
}



def extract_topic_tokens(tagged_tokens: list) -> list:
    """
    Extract noun-based topic tokens.
    """
    if not tagged_tokens:
        return []

    return [
        word for word, pos in tagged_tokens
        if pos in TOPIC_POS
    ]


def extract_sentiment_tokens(tagged_tokens: list) -> list:
    """
    Extract adjective/adverb sentiment tokens.
    """
    if not tagged_tokens:
        return []

    return [
        word for word, pos in tagged_tokens
        if pos in SENTIMENT_POS
    ]

# POS Wordnet    
def get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    elif treebank_tag.startswith("V"):
        return wordnet.VERB
    elif treebank_tag.startswith("N"):
        return wordnet.NOUN
    elif treebank_tag.startswith("R"):
        return wordnet.ADV
    else:
        return wordnet.NOUN  # fallback


# ------------------------------------------------------------------
# 1. Load raw data
# ------------------------------------------------------------------
def get_raw_file_path(filename: str) -> Path:
    raw = data_dir("raw") / filename
    if raw.exists():
        return raw
    bundled = data_dir("raw").parent / "sample" / filename   # sample shipped with the repository
    return bundled if bundled.exists() else raw

def load_raw_data(file_path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        file_path,
        sep=";",
        dtype=str,
        encoding="utf-8-sig",   # fixes âœ¨ / ðŸ
        engine="python",        # handles multiline cells safely
        quoting=csv.QUOTE_MINIMAL,
        index_col=False,        # never let a wider-than-header row be misread as having an index column
    )
    return df

# ------------------------------------------------------------------
# 2. Normalize column names
# ------------------------------------------------------------------
def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names:
    - lowercase
    - replace spaces with underscores
    - remove parentheses
    - remove duplicated underscores
    """

    def normalize(col):
        col = col.lower()
        col = re.sub(r"[()]", "", col)
        col = re.sub(r"\s+", "_", col)
        col = re.sub(r"_+", "_", col)
        return col.strip("_")

    df = df.copy()
    df.columns = [normalize(c) for c in df.columns]
    return df


# ------------------------------------------------------------------
# 3. Select & rename relevant columns
# ------------------------------------------------------------------
def select_and_rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only relevant columns and rename them to internal schema.
    """
    columns_map = {
        # Core content / metadata
        "network": "network",
        "channel_name": "channel_name",
        "author_name": "author_name",
        "falcon_user_name": "author_handle",
        "content_type": "content_type",
        "content": "content",
        "date_created_utc": "date_created_utc",

        # Sentiment / labeling
        "sentiment_assigned_manually": "sentiment_brandwatch_manual",
        "sentiment_assigned_automatically": "sentiment_brandwatch",
        "label": "label",

        # Traceability URLs
        "falcon_url": "falcon_url",
        "network_url": "network_url",
        "media_url": "media_url",

        # Structural / moderation fields
        "deleted": "deleted",
        "hidden": "hidden",
        "marked_as_spam": "marked_as_spam",

        # Engagement
        "number_of_likes": "likes",
        "comment_and_reply_count": "reply_count",
        "author_follower_count": "author_follower_count",
        "review_rating": "review_rating",

        # Conversation structure
        "conversation_id": "conversation_id",
        "conversation_item_id": "conversation_item_id",
        "parent_comment_id": "parent_comment_id",

        # Language
        "detected_language": "detected_language",
        "corrected_language": "corrected_language",

        # Optional business fields
        "audience_labels": "audience_labels",
        "case_number": "case_number",
        "case_status": "case_status",
    }
    
    available_map = {
        raw_col: new_col
        for raw_col, new_col in columns_map.items()
        if raw_col in df.columns
    }

    df = df.copy()
    df = df[list(available_map.keys())].rename(columns=available_map)

    # Ensure expected columns always exist
    for col in columns_map.values():
        if col not in df.columns:
            df[col] = pd.NA

    # Fix mojibake in key text fields
    text_like_cols = [
        "content",
        "author_name",
        "author_handle",
        "channel_name",
        "label",
        "audience_labels",
    ]

    for col in text_like_cols:
        if col in df.columns:
            df[col] = df[col].apply(fix_mojibake)
    
    return df


# ------------------------------------------------------------------
# 4. Flag brand-authored rows
# ------------------------------------------------------------------
def flag_brand_authors(df):
    brand_prefixes = [BRAND_NAME, BRAND_HANDLE_PREFIX, *BRAND_ALIASES]

    df["is_brand"] = df["author_name"].fillna("").str.lower().apply(
        lambda name: any(name.startswith(prefix.lower()) for prefix in brand_prefixes)
    )

    return df



# ------------------------------------------------------------------
# 5. Filter moderated content
# ------------------------------------------------------------------
def _flagged_series(df: pd.DataFrame, column: str) -> pd.Series:
    """
    Normalize Brandwatch moderation flags into a boolean mask.
    """
    if column not in df.columns:
        return pd.Series(False, index=df.index)

    truthy_values = {"true", "1", "yes", "y"}

    return (
        df[column]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(truthy_values)
    )


def filter_moderated_content(df: pd.DataFrame) -> pd.DataFrame:
    """
    Exclude rows Brandwatch flagged as deleted, hidden, or marked as spam.
    """
    df = df.copy()

    excluded_mask = (
        _flagged_series(df, "deleted")
        | _flagged_series(df, "hidden")
        | _flagged_series(df, "marked_as_spam")
    )
    return df[~excluded_mask].copy()


# ------------------------------------------------------------------
# 6. Filter channels
# ------------------------------------------------------------------
def filter_channels(df: pd.DataFrame, allowed_channels: list) -> pd.DataFrame:
    return df[df["channel_name"].isin(allowed_channels)].copy()


# ------------------------------------------------------------------
# 7. Filter networks
# ------------------------------------------------------------------
def filter_networks(df: pd.DataFrame, allowed_networks: list) -> pd.DataFrame:
    df = df.copy()
    df["network"] = df["network"].str.lower()
    return df[df["network"].isin(allowed_networks)]


# ------------------------------------------------------------------
# 8. Consolidate language
# ------------------------------------------------------------------
def consolidate_language(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prefer corrected language over detected language when available.
    """
    df = df.copy()

    df["language_final"] = np.where(
        df["corrected_language"].notna() & (df["corrected_language"] != ""),
        df["corrected_language"],
        df["detected_language"]
    )

    df["language_final"] = df["language_final"].str.upper()
    return df


# ------------------------------------------------------------------
# 9. Activate language source
# ------------------------------------------------------------------
def activate_language_source(
    df: pd.DataFrame,
    *,
    use_our_language: bool = False,
) -> pd.DataFrame:
    """
    Preserve Brandwatch language, optionally run our detector, and expose one
    active language column for filtering, routing, and downstream reporting.
    """
    df = df.copy()

    if "language_brandwatch" not in df.columns:
        if "language_final" in df.columns:
            df["language_brandwatch"] = df["language_final"]
        else:
            df["language_brandwatch"] = "UNKNOWN"

    df["language_brandwatch"] = (
        df["language_brandwatch"]
        .fillna("UNKNOWN")
        .astype(str)
        .str.upper()
    )

    if use_our_language:
        if "validated_language" not in df.columns:
            required_columns = ["country", "transformer_text"]
            missing_columns = [
                column_name
                for column_name in required_columns
                if column_name not in df.columns
            ]

            if missing_columns:
                raise KeyError(
                    "Missing columns required for in-house language detection: "
                    f"{missing_columns}"
                )

            print("Running in-house language detection...")
            from src.core.language_detection import detect_languages

            df = detect_languages(df, country_column="country")

        df["language_our"] = (
            df["validated_language"]
            .fillna("UNKNOWN")
            .astype(str)
            .str.upper()
        )
        df["language_active"] = df["language_our"]
        df["language_source"] = "our"
    else:
        df["language_active"] = df["language_brandwatch"]
        df["language_source"] = "brandwatch"

    df["language_final"] = df["language_active"]
    return df


def get_requested_language_source(use_our_language: bool) -> str:
    return "our" if use_our_language else "brandwatch"


def assert_loaded_language_source_compatible(
    df: pd.DataFrame,
    *,
    use_our_language: bool = False,
) -> None:
    """
    Prevent unsafe language-source switching on already processed datasets.

    Once preprocessing has filtered rows and scored sentiment under one active
    language baseline, switching to another baseline without rerunning
    preprocessing would produce logically inconsistent outputs.
    """
    requested_source = get_requested_language_source(use_our_language)

    if "language_source" not in df.columns:
        if use_our_language:
            raise ValueError(
                "Loaded processed data has no 'language_source' metadata. "
                "Cannot safely switch to in-house language without rerunning "
                "preprocessing."
            )
        return

    existing_sources = set(
        df["language_source"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.lower()
        .tolist()
    )

    existing_sources.discard("")

    if not existing_sources:
        if use_our_language:
            raise ValueError(
                "Loaded processed data has an empty 'language_source'. "
                "Cannot safely switch to in-house language without rerunning "
                "preprocessing."
            )
        return

    if len(existing_sources) > 1:
        raise ValueError(
            "Loaded processed data contains multiple 'language_source' values. "
            "Rerun preprocessing to rebuild a clean baseline."
        )

    existing_source = next(iter(existing_sources))
    if existing_source != requested_source:
        raise ValueError(
            "Loaded processed data was already filtered and sentiment-scored "
            f"using '{existing_source}' language. Set RUN_PREPROCESSING=True "
            f"to switch to '{requested_source}'."
        )


# ------------------------------------------------------------------
# 10. Filter language
# ------------------------------------------------------------------
# FINAL VERSION
def filter_language_by_country(
    df: pd.DataFrame,
    language_column: str = "language_final",
) -> pd.DataFrame:
    """
    Filter language based on country-specific rules.
    
    For each country, keep rows with:
    - Native language for that country, OR
    - English (universal fallback)
    
    If no language rule exists for country → keep everything (GLOBAL, UNKNOWN)
    """
    df = df.copy()

    if language_column not in df.columns:
        raise KeyError(f"Column '{language_column}' not found in dataframe.")

    def keep_row(row):
        allowed = allowed_languages(row["country"])   # market language + English; None = no rule
        return allowed is None or row[language_column] in allowed

    return df[df.apply(keep_row, axis=1)]


# ------------------------------------------------------------------
# 11. Parse dates
# ------------------------------------------------------------------
def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse Brandwatch UTC date format robustly.

    Supports:
    - YYYY-MM-DD HH:MM:SS
    - DD/MM/YYYY HH.MM
    """
    df = df.copy()

    # Current export format
    parsed = pd.to_datetime(
        df["date_created_utc"],
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce",
        utc=True
    )

    # Backward compatibility with older export format
    missing = parsed.isna()

    if missing.any():
        parsed.loc[missing] = pd.to_datetime(
            df.loc[missing, "date_created_utc"],
            format="%d/%m/%Y %H.%M",
            errors="coerce",
            utc=True
        )

    df["date"] = parsed
    return df


# ------------------------------------------------------------------
# 12. Structural feature derivation
# Here is non-text logic created such as Country, is a reply or not, or it has an emoji.
# ------------------------------------------------------------------
def derive_structural_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["is_reply"] = df["parent_comment_id"].notna() & (
        df["conversation_item_id"] != df["parent_comment_id"]
    )

    # NEW EMOJI LOGIC
    df["has_emoji"] = df["content"].apply(
        lambda x: any(char in emoji.EMOJI_DATA for char in str(x))
    )

    df["likes"] = pd.to_numeric(df["likes"], errors="coerce").fillna(0).astype(int)
    df["reply_count"] = pd.to_numeric(df["reply_count"], errors="coerce").fillna(0).astype(int)

    return df


# ------------------------------------------------------------------
# 13. Clean text
# ------------------------------------------------------------------
def clean_text(text: str) -> str:
    """
    Aggressive cleaning for lexical NLP tasks:
    tokenization, POS tagging, topic extraction, wordclouds, networks.
    """
    text = normalize_social_text(text)

    if not text:
        return ""

    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove mentions
    text = re.sub(r"@\w+", "", text)

    # Strip hashtags (#word -> word)
    text = re.sub(r"#(\w+)", r"\1", text)

    # Remove punctuation & digits
    text = text.translate(
        str.maketrans("", "", string.punctuation + string.digits)
    )

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ------------------------------------------------------------------
# 13. Tokenize & lemmatize
# ------------------------------------------------------------------

# NEW FUNCTION
def tokenize_lemmatize_and_tag(
    text: str,
    stop_words: set,
    lemmatizer,
    *,
    use_nltk_pipeline: bool = True,
) -> list:
    """
    Tokenize, lemmatize and POS-tag text.
    Returns list of (word, POS) tuples.
    """
    if not text:
        return []

    if use_nltk_pipeline:
        tokens = word_tokenize(text)
        tagged = pos_tag(tokens)
        tagged = [
            (word, pos)
            for word, pos in tagged
            if word not in stop_words and len(word) >= 3
        ]

        if lemmatizer is None:
            return tagged

        return [
            (lemmatizer.lemmatize(word, get_wordnet_pos(pos)), pos)
            for word, pos in tagged
        ]

    tokens = [
        word
        for word in text.split()
        if word not in stop_words and len(word) >= 3
    ]
    if lemmatizer is None:
        return [(word, "NN") for word in tokens]

    return [
        (lemmatizer.lemmatize(word, wordnet.NOUN), "NN")
        for word in tokens
    ]



# ------------------------------------------------------------------
# 14. Apply text processing
# ------------------------------------------------------------------
def apply_text_processing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    resource_status = _get_nltk_resource_status()
    use_nltk_pipeline = (
        resource_status["punkt"]
        and resource_status["averaged_perceptron_tagger_eng"]
    )
    _warn_nltk_fallback_once(resource_status)

    stop_words = set(CUSTOM_STOPWORDS)
    if resource_status["stopwords"]:
        stop_words = stop_words.union(stopwords.words("english"))

    lemmatizer = WordNetLemmatizer() if resource_status["wordnet"] else None
    
    # --------------------------------------------------------------
    # Normalize raw source text first
    # --------------------------------------------------------------
    df["content"] = df["content"].fillna("").astype(str).apply(normalize_social_text)
    
   # --------------------------------------------------------------
    # Sentiment model inputs
    # --------------------------------------------------------------
    df["vader_text"] = df["content"].apply(build_vader_text)
    df["transformer_text"] = df["content"].apply(build_transformer_text)
    
    # --------------------------------------------------------------
    # NLP / topic processing input
    # --------------------------------------------------------------
    df["clean_text"] = df["content"].apply(clean_text)

    # --------------------------------------------------------------
    # Lightweight QA / diagnostics
    # --------------------------------------------------------------
    df["has_url"] = df["content"].str.contains(
        r"http\S+|www\S+", regex=True, na=False
    )
    df["has_hashtag"] = df["content"].str.contains(
        r"#\w+", regex=True, na=False
    )
    df["has_mention"] = df["content"].str.contains(
        r"@\w+", regex=True, na=False
    )

    df["text_length_chars"] = df["content"].str.len()

    df["clean_token_count"] = df["clean_text"].apply(
        lambda x: len(x.split()) if isinstance(x, str) and x else 0
    )    
    
    # --------------------------------------------------------------
    # POS-aware tokenization
    # --------------------------------------------------------------
    df["tokens_pos"] = df["clean_text"].apply(
        lambda x: tokenize_lemmatize_and_tag(
            x,
            stop_words,
            lemmatizer,
            use_nltk_pipeline=use_nltk_pipeline,
        )
    )

    # --------------------------------------------------------------
    # Derived lexical layers (UNCHANGED LOGIC)
    # --------------------------------------------------------------
    df["topic_tokens"] = df["tokens_pos"].apply(extract_topic_tokens)
    df["sentiment_tokens"] = df["tokens_pos"].apply(extract_sentiment_tokens)

    return df




# ------------------------------------------------------------------
# 15. Finalize dataset
# ------------------------------------------------------------------
def finalize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["content"] = df["content"].fillna("").astype(str)

    # Drop rows with no usable content
    df = df[df["content"].str.strip() != ""]

    # Reset index
    df = df.reset_index(drop=True)

    return df


# ------------------------------------------------------------------
# 16. Save processed data
# ------------------------------------------------------------------
def save_processed_data(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save pickle (primary)
    pkl_path = output_path.with_suffix(".pkl")
    df.to_pickle(pkl_path)

    # Save CSV (secondary / optional)
    csv_path = output_path.with_suffix(".csv")
    df.to_csv(csv_path, index=False, encoding="utf-8")
