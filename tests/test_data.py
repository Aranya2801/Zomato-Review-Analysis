"""Checks on the actual dataset (skipped if the csv isn't there)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zomato.data import RAW_PATH, load_clean

pytestmark = pytest.mark.skipif(not RAW_PATH.exists(), reason="dataset not downloaded")


@pytest.fixture(scope="module")
def df():
    return load_clean()


def test_no_duplicates_after_cleaning(df):
    from zomato.data import normalize_for_dedup
    assert df["review"].map(normalize_for_dedup).is_unique


def test_ratings_in_range(df):
    assert df["rating"].between(1, 5).all()


def test_all_three_labels_present(df):
    assert set(df["label"]) == {"Negative", "Neutral", "Positive"}


def test_no_mojibake_left(df):
    assert not df["review"].str.contains("Ã|Â").any()


def test_expected_size(df):
    # if this changes, the numbers in the README need re-running
    assert len(df) == 10430
