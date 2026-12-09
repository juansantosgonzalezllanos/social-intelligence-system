"""
Text handling for the wordclouds layer: cleaning, brand removal, phrases, masking.

Three versions of each comment are used:
    content     raw text (examples in the CSVs the LLM reads, always masked first)
    doc         cleaned: no URLs, @mentions or #hashtags, stretched letters shortened
    embed_text  doc without the brand name, used for the embeddings. Many comments
                address the brand by name; left in, the name dominates
                the embedding and groups unrelated comments together.

Phrases (concept descriptions) are 1-3 consecutive words that do not start or end
with filler; brand, country and laugh words never appear in them.
"""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import CountVectorizer

from config import BRAND_ALIASES, BRAND_HANDLE_PREFIX, BRAND_NAME

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@[\w.]+")
HASHTAG_RE = re.compile(r"#\w+")
REPEAT_RE = re.compile(r"([^\W\d_])\1{2,}")       # 3+ same letters -> one
WORD_RE = re.compile(r"(?u)\b[^\W\d_]{2,}\b")       # letters only, 2+ characters
LAUGH_RE = re.compile(
    r"^(?:(?:j[aeiou]){2,}j?|(?:h[aeiou]){2,}h?|a?(?:ha){2,}h?|(?:ah){2,}a?h?|lol|xd|xoxo)$"
)
_ALIASES = sorted({a.lower() for a in BRAND_ALIASES} | {BRAND_NAME.lower()}, key=len, reverse=True)
BRAND_RE = re.compile(
    r"\b(?:" + "|".join(r"\s*".join(map(re.escape, a.split())) for a in _ALIASES) + r")"
    r"(?:\s*(?:spain|italy|italia|france|uk|ireland))?\b",
    re.IGNORECASE,
)

# Masking for everything the LLM reads
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
CODE_RE = re.compile(r"\b(?=[A-Za-z-]*\d)[A-Za-z\d-]{5,}\b")   # order, reference and postcode-like codes

# Never part of a phrase (a phrase cannot run across them either)
DROP_WORDS = {
    # brand (handle variants such as "jsgincuk" are caught by prefix below)
    *{w for a in _ALIASES for w in a.split()},
    # countries (scopes are split separately)
    "spain", "españa", "espana", "espagne", "uk", "england", "ireland",
    "italy", "italia", "italie", "france", "francia", "francie",
    # platform fillers and leftovers
    "user", "http", "https", "www", "com", "fyp", "foryou", "foryoupage", "parati", "perte", "xx",
}
DROP_PREFIXES = (BRAND_HANDLE_PREFIX.lower(),)

# Filler: may sit inside a phrase ("out of stock") but never start or end one
EXTRA_STOPWORDS = {
    "hello", "hi", "hey", "hola", "ciao", "bonjour", "salut", "buongiorno", "buenas",
    "thanks", "thank", "gracias", "grazie", "merci", "please", "favor", "ok", "okay",
    "yes", "si", "sí", "oui",
}


def clean_doc(text: str) -> str:
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(" ", text)
    text = REPEAT_RE.sub(r"\1", text)
    return " ".join(text.split())


def embed_text(doc: str) -> str:
    """doc without the brand name (falls back to doc if nothing else is left)."""
    return " ".join(BRAND_RE.sub(" ", doc).split()) or doc


def mask_pii(text: str, max_chars: int = 220) -> str:
    text = URL_RE.sub("[link]", str(text))
    text = EMAIL_RE.sub("[email]", text)
    text = MENTION_RE.sub("@user", text)
    text = PHONE_RE.sub("[phone]", text)
    text = CODE_RE.sub("[number]", text)
    return " ".join(text.split())[:max_chars]


def is_drop_word(token: str) -> bool:
    return token in DROP_WORDS or token.startswith(DROP_PREFIXES) or bool(LAUGH_RE.match(token))


def load_stopwords() -> set[str]:
    import nltk
    from nltk.corpus import stopwords
    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)
    words = set(EXTRA_STOPWORDS)
    for lang in ("english", "spanish", "italian", "french"):
        words.update(stopwords.words(lang))
    return words


def content_word_count(doc: str, stop_words: set[str]) -> int:
    return sum(1 for t in WORD_RE.findall(doc.lower()) if t not in stop_words and not is_drop_word(t))


def make_vectorizer(stop_words: set[str], min_df: int = 1, max_n: int = 3) -> CountVectorizer:
    """Phrases of 1-3 consecutive words that do not start or end with filler."""
    def analyze(text: str) -> list[str]:
        tokens = [None if is_drop_word(t) else t for t in WORD_RE.findall(text.lower())]
        grams = []
        for i, first in enumerate(tokens):
            if first is None or first in stop_words:
                continue
            for n in range(1, max_n + 1):
                window = tokens[i:i + n]
                if len(window) < n or None in window:
                    break
                if window[-1] not in stop_words:
                    grams.append(" ".join(window))
        return grams

    return CountVectorizer(analyzer=analyze, min_df=min_df)
