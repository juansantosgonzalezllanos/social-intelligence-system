"""
Market -> language rules, shared by language detection and preprocessing.

One map for both, so the detector's market check (which language "fits" a
market) and the language-vs-market filter (gate 05) can never disagree.

Keys are the market as derived from the channel name ("<BRAND_NAME> <Market>",
upper case), plus short codes. Each market accepts its own language and
English. None = no rule: every language is kept.

Adding a market: add its channel to ALLOWED_CHANNELS in config.py and its
language here. tests/test_markets.py fails if a configured market has no rule.
"""

COUNTRY_LANGUAGE_MAP = {
    "UK&IE": "ENGLISH",
    "UK": "ENGLISH",
    "IE": "ENGLISH",

    "SPAIN": "SPANISH",
    "ES": "SPANISH",

    "FRANCE": "FRENCH",
    "FR": "FRENCH",

    "ITALY": "ITALIAN",
    "IT": "ITALIAN",

    "GLOBAL": None,
    "UNKNOWN": None,
}

# Other spellings of a market in channel names -> the key used above (none in the sample).
COUNTRY_ALIAS_MAP: dict[str, str] = {}

UNIVERSAL_LANGUAGE = "ENGLISH"   # accepted in every market with a rule


def normalize_market(market) -> str:
    """Upper-case market name with aliases applied; empty or missing -> UNKNOWN."""
    value = "" if market is None else str(market).strip().upper()
    if not value or value == "NAN":
        return "UNKNOWN"
    return COUNTRY_ALIAS_MAP.get(value, value)


def allowed_languages(market) -> set[str] | None:
    """Languages kept for a market; None when the market has no rule."""
    native = COUNTRY_LANGUAGE_MAP.get(normalize_market(market))
    return None if native is None else {native, UNIVERSAL_LANGUAGE}
