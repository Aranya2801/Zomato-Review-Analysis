"""Supervised models. All plain scikit-learn, trains in seconds on a laptop."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .lexicon import textblob_batch, vader_batch


class LexiconFeatures(BaseEstimator, TransformerMixin):
    """VADER compound + TextBlob polarity as 2 extra dense features."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = list(X)
        return np.column_stack([vader_batch(X), textblob_batch(X)])


def _word_tfidf(**kw):
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           strip_accents="unicode", **kw)


def _char_tfidf():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                           sublinear_tf=True, max_features=150_000)


def build(name: str) -> Pipeline:
    if name == "nb_word":
        return Pipeline([("tfidf", _word_tfidf()), ("clf", ComplementNB(alpha=0.3))])
    if name == "lr_word":
        return Pipeline([("tfidf", _word_tfidf()),
                         ("clf", LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced"))])
    if name == "svm_word":
        return Pipeline([("tfidf", _word_tfidf()),
                         ("clf", LinearSVC(C=0.5, class_weight="balanced"))])
    if name == "lr_word_char":
        feats = FeatureUnion([("w", _word_tfidf()), ("c", _char_tfidf())])
        return Pipeline([("feats", feats),
                         ("clf", LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced"))])
    if name == "lr_word_char_lex":
        # lexicon scores scaled so they're on a similar range to tf-idf weights
        lex = Pipeline([("lex", LexiconFeatures()), ("sc", StandardScaler())])
        feats = FeatureUnion([("w", _word_tfidf()), ("c", _char_tfidf()), ("lex", lex)])
        return Pipeline([("feats", feats),
                         ("clf", LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced"))])
    raise ValueError(f"unknown model {name}")


MODEL_NAMES = ["nb_word", "lr_word", "svm_word", "lr_word_char", "lr_word_char_lex"]
