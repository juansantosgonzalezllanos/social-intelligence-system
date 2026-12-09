"""Build a sample social-listening export in the Brandwatch Engage format.

Text:     real public tweets with human sentiment labels (Cardiff NLP XLM-T,
          Apache-2.0), downloaded by scripts/download_public_data.py.
Metadata: synthetic. Networks, content types, conversation threads, dates,
          likes and moderation flags follow the proportions of a production
          deployment (a retail brand's Instagram, TikTok and Facebook channels),
          so the pipeline sees the same shape of data it was built for.

Outputs (committed, so the pipeline runs right after cloning):
    data/sample/sample_engage_export.csv   full sample, input for RUN_MODE = "sample"
    data/sample/sample_labels.csv          human label per row, for model evaluation

Usage:  python scripts/download_public_data.py
        python scripts/make_sample_data.py [--seed 7]
"""
from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from config import BRAND_NAME, BRAND_HANDLE_PREFIX  # noqa: E402

RAW = REPO / "data" / "raw"
XLMT = RAW / "xlm_t"
SAMPLE = REPO / "data" / "sample"
START, END = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-11-30 23:59:59")

# market -> (corpus language, Engage language name, handle suffix)
MARKETS = {
    "UK&IE":   ("english", "ENGLISH", "uk"),
    "Spain":   ("spanish", "SPANISH", "es"),
    "Italy":   ("italian", "ITALIAN", "it"),
    "France":  ("french", "FRENCH", "fr"),
    "Germany": ("german", "GERMAN", "de"),   # not in ALLOWED_CHANNELS: shows the market filter
}

# Network and content-type shares (customer rows only; brand posts are added separately)
NETWORK_SHARE = {"instagram": 0.64, "tiktok": 0.19, "facebook": 0.17}
CONTENT_MIX = {
    "instagram": {"DM": 0.62, "Comment": 0.32, "Reply": 0.03, "Post": 0.03},
    "tiktok":    {"Comment": 0.71, "Reply": 0.26, "Post": 0.03},
    "facebook":  {"DM": 0.51, "Comment": 0.36, "Reply": 0.10, "Post": 0.03},
}
LABELS = {0: "negative", 1: "neutral", 2: "positive"}

# Months with more conversation (seasonal campaigns, gifting)
MONTH_WEIGHT = {1: .8, 2: .8, 3: .9, 4: 1, 5: .9, 6: .9, 7: .8, 8: .9, 9: 1, 10: 1.2, 11: 1.5, 12: 1.6}
WEEKDAY_WEIGHT = [1.0, 1.0, 1.0, 1.05, 1.1, 1.15, 1.0]

# Synthetic incidents: a share of negative comments is moved into these windows,
# so the weekly flags and the "what's going badly" stories have something to find.
INCIDENTS = [
    ("2025-03-10", "2025-03-23", ["UK&IE"]),                         # delivery delays
    ("2025-11-24", "2025-12-07", ["UK&IE", "Spain", "Italy", "France"]),  # web shop outage
    ("2026-06-01", "2026-06-14", ["Spain"]),                         # product recall
]
INCIDENT_SHARE = 0.12
POSITIVE_WINDOWS = [("2025-12-08", "2025-12-24"), ("2026-04-01", "2026-04-14")]  # gifting, spring launch
POSITIVE_SHARE = 0.08

BRAND_POSTS = {
    "english": ["New spring colours just landed in store 🌷 #{h}", "Gift ideas for everyone on your list 🎁 #{h}",
                "Which one would you pick? Tell us below 👇 #{h}", "Autumn is here 🍂 New season now in store #{h}",
                "Share your favourite find with us this weekend 📸 #{h}"],
    "spanish": ["Nuevos colores de primavera ya en tienda 🌷 #{h}", "Ideas de regalo para todos 🎁 #{h}",
                "¿Cuál elegirías? Cuéntanos 👇 #{h}", "Llega el otoño 🍂 Novedades en tienda #{h}",
                "Comparte con nosotros tu hallazgo favorito este fin de semana 📸 #{h}"],
    "italian": ["Nuovi colori di primavera in negozio 🌷 #{h}", "Idee regalo per tutti 🎁 #{h}",
                "Quale scegli? Dicci qui sotto 👇 #{h}", "Arriva l'autunno 🍂 Novità in negozio #{h}",
                "Condividi con noi la tua scoperta preferita del weekend 📸 #{h}"],
    "french":  ["Les couleurs du printemps sont en magasin 🌷 #{h}", "Des idées cadeaux pour tous 🎁 #{h}",
                "Lequel choisiriez-vous ? Dites-le nous 👇 #{h}", "L'automne arrive 🍂 Nouveautés en magasin #{h}",
                "Partagez avec nous votre trouvaille préférée du week-end 📸 #{h}"],
    "german":  ["Neue Frühlingsfarben im Laden 🌷 #{h}", "Geschenkideen für alle 🎁 #{h}",
                "Welches nimmst du? Sag es uns 👇 #{h}", "Der Herbst ist da 🍂 Neuheiten im Laden #{h}",
                "Zeig uns deinen Lieblingsfund vom Wochenende 📸 #{h}"],
}
BRAND_REPLIES = {
    "english": "Hi! Sorry to hear that, please send us a DM with your order number and we'll help 💛",
    "spanish": "¡Hola! Sentimos lo ocurrido, escríbenos por DM con tu número de pedido y te ayudamos 💛",
    "italian": "Ciao! Ci dispiace, scrivici in DM con il numero d'ordine e ti aiutiamo 💛",
    "french":  "Bonjour ! Désolés, écrivez-nous en DM avec votre numéro de commande et on vous aide 💛",
    "german":  "Hallo! Das tut uns leid, schreib uns bitte eine DM mit deiner Bestellnummer 💛",
}
COLUMNS = ["Network", "Channel name", "Author name", "Falcon user name", "Content type", "Content",
           "Date created (UTC)", "Sentiment (assigned manually)", "Sentiment (assigned automatically)",
           "Label", "Falcon URL", "Network URL", "Media URL", "Deleted", "Hidden", "Number of likes",
           "Comment and reply count", "Author follower count", "Conversation ID", "Conversation item ID",
           "Parent comment ID", "Audience labels", "Detected language", "Corrected language",
           "Marked as spam", "Case number", "Case status", "Review rating", "Audience profile data",
           "Author ID"]


def load_corpus(language: str) -> pd.DataFrame:
    frames = []
    for split in ("train", "val", "test"):
        text = (XLMT / language / f"{split}_text.txt").read_text(encoding="utf-8").splitlines()
        lab = (XLMT / language / f"{split}_labels.txt").read_text(encoding="utf-8").splitlines()
        frames.append(pd.DataFrame({"text": text, "label": [LABELS[int(x)] for x in lab], "split": split}))
    return pd.concat(frames, ignore_index=True)


def day_weights() -> tuple[pd.DatetimeIndex, np.ndarray]:
    days = pd.date_range(START.normalize(), END.normalize(), freq="D")
    w = np.array([MONTH_WEIGHT[d.month] * WEEKDAY_WEIGHT[d.weekday()] for d in days])
    trend = np.linspace(0.85, 1.15, len(days))            # slow audience growth
    w = w * trend
    return days, w / w.sum()


def random_dates(rng, n, days, weights) -> pd.Series:
    d = rng.choice(days, size=n, p=weights)
    secs = rng.integers(7 * 3600, 23 * 3600, size=n)       # daytime activity
    return pd.Series(pd.to_datetime(d) + pd.to_timedelta(secs, unit="s"))


def window_dates(rng, n, start, end) -> pd.Series:
    days = pd.date_range(start, end, freq="D")
    return random_dates(rng, n, days, np.full(len(days), 1 / len(days)))


def uid(rng) -> str:
    return str(uuid.UUID(int=int(rng.integers(0, 2**63)) << 64 | int(rng.integers(0, 2**63))))


def build(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    days, weights = day_weights()
    rows, truth = [], []
    for market, (lang, lang_name, suffix) in MARKETS.items():
        channel = f"{BRAND_NAME} {market}"
        brand_author = f"{BRAND_NAME} {market}"
        brand_handle = f"{BRAND_HANDLE_PREFIX}inc{suffix}"
        corpus = load_corpus(lang).sample(frac=1, random_state=seed).reset_index(drop=True)
        n = len(corpus)
        corpus["network"] = rng.choice(list(NETWORK_SHARE), size=n, p=list(NETWORK_SHARE.values()))
        corpus["content_type"] = [rng.choice(list(CONTENT_MIX[net]), p=list(CONTENT_MIX[net].values()))
                                  for net in corpus["network"]]
        corpus["date"] = random_dates(rng, n, days, weights)

        # move some negatives into incident windows and some positives into good weeks
        for start, end, markets in INCIDENTS:
            if market in markets:
                idx = corpus.index[corpus["label"] == "negative"]
                pick = rng.choice(idx, size=int(len(idx) * INCIDENT_SHARE), replace=False)
                corpus.loc[pick, "date"] = window_dates(rng, len(pick), start, end).values
        for start, end in POSITIVE_WINDOWS:
            idx = corpus.index[corpus["label"] == "positive"]
            pick = rng.choice(idx, size=int(len(idx) * POSITIVE_SHARE), replace=False)
            corpus.loc[pick, "date"] = window_dates(rng, len(pick), start, end).values

        # brand posts: one every ~3 days per network, the roots that comments hang under
        posts = {}
        for net in NETWORK_SHARE:
            post_dates = pd.date_range(START, END, freq="3D") + pd.to_timedelta(
                rng.integers(9 * 3600, 18 * 3600, size=len(pd.date_range(START, END, freq="3D"))), unit="s")
            posts[net] = []
            for d in post_dates:
                pid = uid(rng)
                posts[net].append((d, pid))
                rows.append(dict(net=net, channel=channel, author=brand_author, handle=brand_handle,
                                 ctype="Post", text=rng.choice(BRAND_POSTS[lang]).format(h=f"{BRAND_HANDLE_PREFIX}inc"),
                                 date=d, conv=pid, item=pid, parent=pid, likes=int(rng.gamma(1.2, 60)),
                                 lang=lang_name, vendor=None))
            posts[net] = pd.DataFrame(posts[net], columns=["date", "id"]).sort_values("date")

        comments = {net: [] for net in NETWORK_SHARE}
        for r in corpus.sort_values("date").itertuples():
            item = uid(rng)
            author = f"user_{rng.integers(10**6, 10**7)}"
            if r.content_type == "Post":                      # creator / customer post: own thread
                conv = parent = item
            elif r.content_type == "DM":
                conv = uid(rng)
                parent = conv
            else:
                p = posts[r.network]
                before = p[p["date"] <= r.date].tail(5)          # one of the latest posts
                conv = before["id"].iloc[rng.integers(len(before))] if len(before) else p["id"].iloc[0]
                parent = conv
                if r.content_type == "Reply" and comments[r.network]:
                    parent = comments[r.network][-int(rng.integers(1, min(20, len(comments[r.network])) + 1))]
            if r.content_type == "Comment":
                comments[r.network].append(item)
            vendor = None
            if rng.random() < 0.5:                            # vendor baseline sentiment, noisy
                vendor = (r.label if rng.random() < 0.6 else "neutral").upper()
            rows.append(dict(net=r.network, channel=channel, author=author, handle=author,
                             ctype=r.content_type, text=r.text, date=r.date, conv=conv, item=item,
                             parent=parent, likes=int(rng.random() < 0.25) * int(rng.geometric(0.3)),
                             lang=lang_name if rng.random() < 0.7 else "UNKNOWN_LANGUAGE", vendor=vendor))
            truth.append((item, r.label, lang, r.split))
            # the brand answers some negative comments in public
            if r.label == "negative" and r.content_type == "Comment" and rng.random() < 0.3:
                rid = uid(rng)
                rows.append(dict(net=r.network, channel=channel, author=brand_author, handle=brand_handle,
                                 ctype="Reply", text=BRAND_REPLIES[lang],
                                 date=r.date + pd.Timedelta(minutes=int(rng.integers(20, 600))),
                                 conv=conv, item=rid, parent=item, likes=0, lang=lang_name, vendor=None))

    df = pd.DataFrame(rows)
    df = df[(df["date"] >= START) & (df["date"] <= END)].sort_values("date").reset_index(drop=True)
    n = len(df)
    hidden = rng.random(n) < 0.015
    deleted = rng.random(n) < 0.005
    out = pd.DataFrame({
        "Network": df["net"], "Channel name": df["channel"], "Author name": df["author"],
        "Falcon user name": df["handle"], "Content type": df["ctype"], "Content": df["text"],
        "Date created (UTC)": df["date"].dt.strftime("%Y-%m-%d %H:%M:%S"),
        "Sentiment (assigned manually)": None, "Sentiment (assigned automatically)": df["vendor"],
        "Label": None, "Falcon URL": None, "Network URL": None, "Media URL": None,
        "Deleted": np.where(deleted, "true", "false"), "Hidden": np.where(hidden, "true", "false"),
        "Number of likes": df["likes"], "Comment and reply count": 0, "Author follower count": None,
        "Conversation ID": df["conv"], "Conversation item ID": df["item"], "Parent comment ID": df["parent"],
        "Audience labels": None, "Detected language": df["lang"], "Corrected language": None,
        "Marked as spam": "false", "Case number": None, "Case status": None, "Review rating": None,
        "Audience profile data": None, "Author ID": None,
    })[COLUMNS]
    replies = out.groupby("Parent comment ID").size()
    out["Comment and reply count"] = out["Conversation item ID"].map(replies).fillna(0).astype(int)
    labels = pd.DataFrame(truth, columns=["conversation_item_id", "human_sentiment", "corpus_language", "corpus_split"])
    return out, labels


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    if not XLMT.exists():
        sys.exit("Public corpus missing: run  python scripts/download_public_data.py  first.")
    out, labels = build(args.seed)
    SAMPLE.mkdir(parents=True, exist_ok=True)
    out.to_csv(SAMPLE / "sample_engage_export.csv", sep=";", index=False, encoding="utf-8-sig")
    labels.to_csv(SAMPLE / "sample_labels.csv", index=False, encoding="utf-8")
    print(f"{len(out):,} rows -> data/sample/sample_engage_export.csv")
    print(out.groupby(["Channel name", "Network"]).size().unstack().to_string())
    print(out["Content type"].value_counts().to_string())


if __name__ == "__main__":
    main()
