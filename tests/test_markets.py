"""Market rules: every configured market must have a language rule, shared by both users."""
import re

from config import ALLOWED_CHANNELS, BRAND_NAME
from src.core.markets import COUNTRY_LANGUAGE_MAP, allowed_languages


def _market(channel: str) -> str:
    """Same derivation as preprocessing.derive_country."""
    return re.match(rf"^{re.escape(BRAND_NAME)}\s+(.+)$", channel).group(1).strip().upper()


def test_every_configured_market_has_a_rule():
    missing = [ch for ch in ALLOWED_CHANNELS if COUNTRY_LANGUAGE_MAP.get(_market(ch)) is None]
    assert not missing, f"no language rule in src/core/markets.py for: {missing}"


def test_allowed_languages():
    assert allowed_languages("ITALY") == {"ITALIAN", "ENGLISH"}
    assert allowed_languages("france") == {"FRENCH", "ENGLISH"}
    assert allowed_languages("UK&IE") == {"ENGLISH"}
    assert allowed_languages("GLOBAL") is None


def test_preprocessing_uses_the_shared_map():
    from src.core import preprocessing
    assert preprocessing.COUNTRY_LANGUAGE_MAP is COUNTRY_LANGUAGE_MAP


def test_language_detection_uses_the_shared_map(repo_root):
    src = (repo_root / "src" / "core" / "language_detection.py").read_text(encoding="utf-8")   # module needs torch: check the source
    assert "from src.core.markets import COUNTRY_ALIAS_MAP, COUNTRY_LANGUAGE_MAP, allowed_languages" in src
    assert "COUNTRY_LANGUAGE_MAP = {" not in src and "COUNTRY_ALIAS_MAP = {" not in src
    assert "return allowed_languages(_normalize_country(country))" in src


def test_gate05_filter_uses_the_rule():
    import pandas as pd
    from src.core.preprocessing import filter_language_by_country
    df = pd.DataFrame({"country": ["ITALY", "ITALY", "ITALY", "FRANCE", "GLOBAL"],
                       "language_active": ["ITALIAN", "ENGLISH", "SPANISH", "UNKNOWN", "GERMAN"]})
    kept = filter_language_by_country(df, language_column="language_active")
    assert kept["language_active"].tolist() == ["ITALIAN", "ENGLISH", "GERMAN"]
