# Data

## `raw/zomato_bangalore_reviews.csv`

27,762 rows, 2 columns: `rating` (1–5, half stars allowed) and `review_text`.

These are public user reviews from Zomato for restaurants in Bangalore (lots of Koramangala / Indiranagar / Whitefield mentions in the text). I took the CSV from the public GitHub repo [kashamcrash/ZomatoReviews](https://github.com/kashamcrash/ZomatoReviews). It appears to be a subset of the widely used Kaggle "Zomato Bangalore Restaurants" scrape. All credit for collecting it goes to them.

Known issues (all handled in `src/zomato/data.py`):
- 14 empty reviews
- heavy duplication: only 10,430 unique texts after normalising case and punctuation
- 36 texts that appear with different ratings
- ~9.5% of rows have broken encoding (mojibake), fixed with `ftfy`

## `synthetic/zomato_reviews_synthetic.csv`

The dataset this project originally used. It is **not** real review data: 37 template sentences repeated over 5,000 rows, with random restaurant/city/cuisine metadata. It's kept only so `experiments/01_audit_synthetic.py` can show why it shouldn't be used. Please don't train on it.
