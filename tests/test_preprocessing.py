"""Preprocessing end to end on 15 sample rows per market (downloads the models).

Skipped by default: run with `pytest --run-models`. Nothing is written to the
real data folders.
"""
import pandas as pd
import pytest

ALLOWED_CHANNELS = ["JSG Inc UK&IE", "JSG Inc Italy", "JSG Inc Spain", "JSG Inc France"]
ALLOWED_NETWORKS = ["instagram", "tiktok", "facebook"]
ROWS_PER_MARKET = 15
REQUIRED = [
    "conversation_id", "date", "content", "transformer_text", "vader_text", "clean_text",
    "sentiment_label", "sentiment_score", "sentiment_active",
    "language_active", "country", "network", "channel_name",
    "topic_tokens", "sentiment_tokens", "is_brand",
]

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def processed(repo_root, tmp_path_factory):
    from src.orchestration.preprocessing import prepare_dataset

    tmp = tmp_path_factory.mktemp("preprocessing")
    raw = pd.read_csv(repo_root / "data" / "sample" / "sample_engage_export.csv",
                      sep=";", dtype=str, encoding="utf-8-sig")
    sample = pd.concat([raw[raw["Channel name"] == ch].head(ROWS_PER_MARKET) for ch in ALLOWED_CHANNELS],
                       ignore_index=True)
    sample_path = tmp / "test_input.csv"
    sample.to_csv(sample_path, sep=";", index=False, encoding="utf-8-sig")
    df = prepare_dataset(
        input_file=sample_path,
        processed_pkl=tmp / "test_processed.pkl",
        processed_output_base=tmp / "test_processed",
        run_preprocessing=True,
        force_full_preprocessing=True,
        allowed_channels=ALLOWED_CHANNELS,
        allowed_networks=ALLOWED_NETWORKS,
        use_our_language=True,
        use_our_sentiment=True,
    )
    return df, tmp


def test_not_empty_and_columns(processed):
    df, _ = processed
    assert len(df) > 0
    missing = [c for c in REQUIRED if c not in df.columns]
    assert not missing, missing


def test_dates_parsed(processed):
    df, _ = processed
    assert df["date"].notna().any()


def test_sentiment_labels_valid(processed):
    df, _ = processed
    assert set(df["sentiment_label"].dropna().str.lower()) <= {"positive", "neutral", "negative"}
    assert df["sentiment_score"].between(-1, 1).all()


def test_language_country_network(processed):
    df, _ = processed
    assert df["language_active"].notna().any()
    assert df["country"].dropna().nunique() > 0
    assert df["network"].dropna().nunique() > 0


def test_topic_tokens(processed):
    df, _ = processed
    assert df["topic_tokens"].apply(lambda x: isinstance(x, list) and len(x) > 0).any()


def test_watermark_written(processed):
    _, tmp = processed
    assert (tmp / "preprocessing_watermark.json").exists()
