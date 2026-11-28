"""Unsupervised (lexicon) baselines: VADER and TextBlob.

VADER was built for tweets, and a bunch of very common restaurant words are
missing from it - "bland", "overpriced", "stale", "soggy" all score 0. So
there's an optional small food-domain add-on below. The word list is just
common restaurant-review vocabulary, written down up front - it was NOT
built by looking at test-set errors. Valences are on VADER's -4..+4 scale
and roughly match similar words that VADER already has.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

FOOD_LEXICON = {
    # negative
    "bland": -1.8, "tasteless": -2.2, "overpriced": -2.0, "stale": -2.2, "soggy": -1.6,
    "undercooked": -2.0, "overcooked": -1.5, "uncooked": -2.0, "raw": -1.0, "oily": -1.3,
    "greasy": -1.3, "salty": -1.0, "rubbery": -1.6, "chewy": -0.8, "cold": -0.8,
    "lukewarm": -1.0, "unhygienic": -2.6, "cockroach": -2.8, "hair": -1.2, "smelly": -2.0,
    "rude": -2.2, "delayed": -1.4, "late": -0.8, "pathetic": -2.8, "overrated": -1.6,
    "meh": -1.0, "watery": -1.3, "burnt": -1.6, "insipid": -1.8, "costly": -0.9,
    # positive
    "yummy": 2.4, "lip-smacking": 2.6, "mouthwatering": 2.4, "flavourful": 2.0, "flavorful": 2.0,
    "succulent": 2.0, "crispy": 1.2, "tender": 1.2, "juicy": 1.4, "authentic": 1.2,
    "must-try": 2.0, "value-for-money": 1.8, "courteous": 1.8, "prompt": 1.2, "cozy": 1.4,
    "cosy": 1.4, "generous": 1.4, "fresh": 1.2, "hot": 0.3,
}


@lru_cache(maxsize=2)
def _vader(domain: bool = False) -> SentimentIntensityAnalyzer:
    sia = SentimentIntensityAnalyzer()
    if domain:
        sia.lexicon.update(FOOD_LEXICON)
    return sia


def vader_compound(text: str, domain: bool = False) -> float:
    return _vader(domain).polarity_scores(text)["compound"]


def textblob_polarity(text: str) -> float:
    return TextBlob(text).sentiment.polarity


def score_to_label(score: float, pos: float = 0.05, neg: float = -0.05) -> str:
    # +-0.05 is the threshold recommended by the VADER authors
    if score >= pos:
        return "Positive"
    if score <= neg:
        return "Negative"
    return "Neutral"


def vader_batch(texts, domain: bool = False) -> np.ndarray:
    return np.array([vader_compound(t, domain) for t in texts])


def textblob_batch(texts) -> np.ndarray:
    return np.array([textblob_polarity(t) for t in texts])
