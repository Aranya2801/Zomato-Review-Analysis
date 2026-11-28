"""Very simple aspect-based sentiment.

Idea: split a review into sentences, find sentences that mention an aspect
(by keyword), and score just those sentences with VADER. It's crude - a
sentence like "food was great but service was slow" counts for both aspects
with the same score - so there's an option to also split on "but"/"however".

Honest note: I expected the contrast split to help a lot. On the full data
it barely matters (service rho +0.01, the rest go down slightly - see
results/04_aspects.json). Kept it on by default because it gives the
"right" answer on mixed reviews, which is what the dashboard shows.
Also, "place" in the ambience list is too generic; people say "great place"
for everything. Left it in for now, it's listed under limitations.
"""
from __future__ import annotations

import re

import numpy as np

from .lexicon import vader_compound

ASPECTS = {
    "food": ["food", "taste", "tasty", "dish", "dishes", "biryani", "dosa", "chicken", "pizza",
             "burger", "starter", "starters", "dessert", "desserts", "flavour", "flavor", "spicy",
             "bland", "menu", "curry", "paneer", "noodles", "fries", "coffee", "drinks"],
    "service": ["service", "staff", "waiter", "waiters", "served", "serve", "manager", "rude",
                "friendly", "courteous", "attentive", "hospitality", "behaviour", "behavior"],
    "ambience": ["ambience", "ambiance", "atmosphere", "decor", "interior", "music", "seating",
                 "crowd", "vibe", "place", "noisy", "cozy", "cosy"],
    "price": ["price", "prices", "pricing", "cost", "costly", "expensive", "cheap", "worth",
              "overpriced", "affordable", "value", "bill", "money", "pocket"],
    "delivery": ["delivery", "delivered", "packaging", "packed", "swiggy", "order", "ordered",
                 "late", "cold"],
    "hygiene": ["hygiene", "hygienic", "clean", "dirty", "unhygienic", "stale", "hair",
                "cockroach", "smell"],
}

_split = re.compile(r"[.!?;\n]+|\bbut\b|\bhowever\b|\balthough\b", flags=re.I)
_split_sent_only = re.compile(r"[.!?;\n]+")
_patterns = {a: re.compile(r"\b(" + "|".join(map(re.escape, kws)) + r")\b", re.I)
             for a, kws in ASPECTS.items()}


def split_clauses(text: str, contrast: bool = True) -> list[str]:
    pat = _split if contrast else _split_sent_only
    return [c.strip() for c in pat.split(text) if c and len(c.strip()) > 2]


def aspect_scores(text: str, contrast: bool = True) -> dict[str, float]:
    """Return {aspect: mean VADER compound over clauses mentioning it}.

    Aspects that aren't mentioned get NaN (important: NaN != neutral).
    """
    hits: dict[str, list[float]] = {a: [] for a in ASPECTS}
    for clause in split_clauses(text, contrast):
        found = [a for a, p in _patterns.items() if p.search(clause)]
        if not found:
            continue
        s = vader_compound(clause)
        for a in found:
            hits[a].append(s)
    return {a: (float(np.mean(v)) if v else np.nan) for a, v in hits.items()}
