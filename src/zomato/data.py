"""Loading + cleaning the review data.

The raw Bangalore file has a lot of repeated reviews (same text scraped more
than once), so dedup is NOT optional here. See experiments/03_supervised.py
for how much the duplicates inflate the scores if you skip this step.
"""
from __future__ import annotations

import re
from pathlib import Path

import ftfy
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "raw" / "zomato_bangalore_reviews.csv"
SYNTH_PATH = ROOT / "data" / "synthetic" / "zomato_reviews_synthetic.csv"

LABELS = ["Negative", "Neutral", "Positive"]


def stars_to_label(r: float) -> str:
    # 1-2.5 -> neg, 3-3.5 -> neutral, 4-5 -> pos
    # half stars are rare (~5% of rows) so the exact cut doesn't change much,
    # I checked 2.5 -> neutral as well and macro-F1 moved by <0.01
    if r <= 2.5:
        return "Negative"
    if r < 4.0:
        return "Neutral"
    return "Positive"


_ws = re.compile(r"\s+")


def normalize_for_dedup(text: str) -> str:
    """Key used only for finding duplicates (not fed to models)."""
    t = str(text).lower()
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    return _ws.sub(" ", t).strip()


_leftover = re.compile(r"[\u00c2\u00c3\u0080-\u009f]+")


def clean_text(text: str) -> str:
    """Light cleaning. Keeps punctuation/case because VADER uses them.

    ~9.5% of the raw reviews have mojibake like "IsnÃ\x83\x83Ã..t" (the text got
    re-encoded several times somewhere before it was published). ftfy fixes
    most of it, and whatever "Â" junk is left after that gets dropped.
    I expected this to help VADER (the junk breaks "isn't" -> negation) but
    the overall scores barely moved (<0.002 macro-F1). Mainly it makes the
    examples readable again.
    """
    t = ftfy.fix_text(str(text))
    t = _leftover.sub("", t)
    t = t.replace("\r", " ").replace("\n", " ")
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"<[^>]+>", " ", t)
    return _ws.sub(" ", t).strip()


def load_raw(path: Path | str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={"review_text": "review"})
    df = df.dropna(subset=["review", "rating"]).copy()
    df["review"] = df["review"].map(clean_text)
    df = df[df["review"].str.len() > 0]
    df["rating"] = df["rating"].astype(float)
    df["label"] = df["rating"].map(stars_to_label)
    return df.reset_index(drop=True)


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """Drop repeated reviews.

    A handful of texts (36) show up with *different* star ratings. Can't tell
    which one is right so I keep the median rating for those.
    """
    df = df.copy()
    df["_key"] = df["review"].map(normalize_for_dedup)
    df = df[df["_key"].str.len() > 0]
    med = df.groupby("_key")["rating"].median()
    out = df.drop_duplicates("_key").copy()
    out["rating"] = out["_key"].map(med)
    out["label"] = out["rating"].map(stars_to_label)
    return out.drop(columns="_key").reset_index(drop=True)


def load_clean(path: Path | str = RAW_PATH) -> pd.DataFrame:
    df = dedupe(load_raw(path))
    df["n_words"] = df["review"].str.split().str.len()
    return df


def load_synthetic(path: Path | str = SYNTH_PATH) -> pd.DataFrame:
    return pd.read_csv(path)
