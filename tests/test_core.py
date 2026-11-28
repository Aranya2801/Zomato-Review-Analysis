import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zomato.aspects import aspect_scores, split_clauses
from zomato.data import clean_text, dedupe, normalize_for_dedup, stars_to_label
from zomato.evaluate import bootstrap_ci, summary
from zomato.lexicon import score_to_label, vader_compound
from zomato.models import MODEL_NAMES, build


@pytest.mark.parametrize("r,expected", [(1, "Negative"), (2.5, "Negative"), (3, "Neutral"),
                                        (3.5, "Neutral"), (4, "Positive"), (5, "Positive")])
def test_stars_to_label(r, expected):
    assert stars_to_label(r) == expected


def test_clean_text_fixes_mojibake_and_whitespace():
    raw = "IsnÃ\u0083Â¢Ã\u0082Â\u0080Ã\u0082Â\u0099t it good?\r\n\r\n see http://x.com"
    out = clean_text(raw)
    assert "Ã" not in out and "Â" not in out
    assert "http" not in out
    assert "  " not in out


def test_normalize_for_dedup_ignores_case_and_punct():
    assert normalize_for_dedup("Great food!!") == normalize_for_dedup("great   FOOD")


def test_dedupe_keeps_one_row_and_median_rating():
    df = pd.DataFrame({"review": ["Nice place", "nice place!", "Bad"], "rating": [4.0, 2.0, 1.0]})
    df["label"] = df["rating"].map(stars_to_label)
    out = dedupe(df)
    assert len(out) == 2
    assert out.loc[out["review"].str.lower().str.startswith("nice"), "rating"].item() == 3.0


def test_score_to_label_thresholds():
    assert score_to_label(0.5) == "Positive"
    assert score_to_label(0.0) == "Neutral"
    assert score_to_label(-0.5) == "Negative"
    assert score_to_label(0.5, pos=0.75, neg=0.0) == "Neutral"


def test_food_lexicon_changes_bland():
    assert vader_compound("the food was bland") == 0
    assert vader_compound("the food was bland", domain=True) < 0


def test_split_clauses_on_but():
    assert len(split_clauses("food was great but service was slow")) == 2
    assert len(split_clauses("food was great but service was slow", contrast=False)) == 1


def test_aspect_scores_mixed_review():
    s = aspect_scores("The food was amazing but the staff was very rude.")
    assert s["food"] > 0 > s["service"]
    assert np.isnan(s["price"])  # not mentioned != neutral


def test_summary_perfect_and_ci():
    y = ["Positive", "Negative", "Neutral"] * 20
    m = summary(y, y)
    assert m["macro_f1"] == 1.0 and m["accuracy"] == 1.0
    lo, hi = bootstrap_ci(y, y, n=50)
    assert lo == hi == 1.0


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_fit_predict(name):
    X = ["great food loved it", "amazing taste", "terrible and cold", "worst service ever",
         "it was okay", "average nothing special"] * 5
    y = ["Positive", "Positive", "Negative", "Negative", "Neutral", "Neutral"] * 5
    m = build(name).fit(X, y)
    assert set(m.predict(["loved the food", "cold and terrible"])) <= {"Positive", "Negative", "Neutral"}


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build("bert")
