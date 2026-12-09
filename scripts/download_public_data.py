"""Download the public multilingual tweet sentiment corpus used for the sample data.

Source: Cardiff NLP, XLM-T (Barbieri et al., 2022), Apache-2.0.
https://github.com/cardiffnlp/xlm-t  (also on Hugging Face as
cardiffnlp/tweet_sentiment_multilingual)

Files land in data/raw/xlm_t/<language>/, which is git-ignored.
Usage:  python scripts/download_public_data.py
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/cardiffnlp/xlm-t/main/data/sentiment"
LANGUAGES = ["english", "spanish", "italian", "french", "german", "portuguese", "arabic", "hindi"]
SPLITS = ["train", "val", "test"]
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "xlm_t"


def download(language: str, split: str, kind: str) -> Path:
    target = OUT_DIR / language / f"{split}_{kind}.txt"
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/{language}/{split}_{kind}.txt"
    with urllib.request.urlopen(url, timeout=60) as response:
        target.write_bytes(response.read())
    return target


def main() -> None:
    for language in LANGUAGES:
        for split in SPLITS:
            text = download(language, split, "text")
            download(language, split, "labels")
        print(f"{language:<11} ok  ({sum(1 for _ in open(text, encoding='utf-8'))} rows in test split)")
    print(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
