# Zomato Review Analysis

How well can we read sentiment from Zomato restaurant reviews, and which parts of the experience (food, service, delivery…) actually move the star rating?

This started as a weekend project with a Streamlit dashboard and a 5,000-row CSV. Every model scored suspiciously high on that CSV. When I looked closely, the data turned out to be **37 sentences copy-pasted 5,000 times**. So I threw it out, switched to ~28k real Zomato reviews from Bangalore, and redid everything properly: deduplication, a fixed test split, cross-validation and confidence intervals. The old data is still in the repo because the audit of it is one of the more useful parts of the project (see [Lesson 1](#1-the-original-dataset-was-not-real-data)).

Full write-up with all the numbers: **[REPORT.md](REPORT.md)**

---

## TL;DR

| | macro-F1 (test, 95% CI) | accuracy |
|---|---|---|
| VADER, default thresholds | 0.536 (0.516–0.556) | 0.719 |
| VADER + small food lexicon, thresholds tuned on train | 0.626 (0.605–0.647) | 0.711 |
| TextBlob, tuned thresholds | 0.617 (0.595–0.638) | 0.692 |
| TF-IDF (word) + Complement NB | 0.652 (0.630–0.673) | 0.784 |
| TF-IDF (word) + Linear SVM | 0.708 (0.686–0.728) | 0.788 |
| **TF-IDF (word) + Logistic Regression** | **0.726 (0.704–0.747)** | 0.787 |
| TF-IDF (word + char) + LR ← best in 5-fold CV | 0.724 (0.701–0.744) | 0.789 |
| … + VADER/TextBlob scores as features | 0.721 (0.700–0.741) | 0.786 |

3 classes: 1–2.5★ = Negative, 3–3.5★ = Neutral, 4–5★ = Positive. Test set = 2,086 deduplicated reviews.

**What I found:**
- **Duplicates fake your accuracy.** 77% of test reviews in a naive random split also appear in the training set. The same LR model gets **0.917** macro-F1 on that split and **0.726** after deduplication.
- **Neutral is the hard part.** Positive and negative are both above 0.82 F1, neutral sits around 0.48. 88% of all errors involve the neutral class; only 55 of 2,086 test reviews flip from positive to negative or the other way.
- **Lexicons are miscalibrated for food reviews.** The median VADER score of a 3★ review is +0.74. The best VADER cut-offs (tuned on train) are ≤0 → negative and ≥0.75 → positive, nowhere near the usual ±0.05.
- **Supervised learning is clearly better** (McNemar p ≈ 1e-12), and only ~400 labelled reviews already match a tuned lexicon. Adding lexicon scores to TF-IDF doesn't help.
- **Food drives the rating.** One unit of food-sentiment is worth ~1.4★, about twice service (0.63★). Just *mentioning* hygiene (−0.57★) or delivery (−0.36★) predicts a lower rating even at the same sentiment, because people mostly bring these up to complain.

<p align="center">
  <img src="results/figures/vader_by_star.png" width="48%"/>
  <img src="results/figures/aspect_coefficients.png" width="48%"/>
</p>

---

## Lessons

### 1. The original dataset was not real data

`experiments/01_audit_synthetic.py` checks the old `data/synthetic/zomato_reviews_synthetic.csv`:

- 5,000 rows but only **37 unique review texts** (each one repeated ~135 times)
- the label is just a threshold on `Rating` (a depth-2 decision tree on rating alone gets 98%)
- every restaurant appears in all 8 cities and under all 10 cuisines (KFC is listed as "Continental", "Thai", …)
- random 80/20 split → **100%** accuracy, because every test sentence is also in train
- split so that test sentences are never seen in train → **0.54** macro-F1 (5 splits, very noisy)

The old README's "~91% ensemble accuracy" came from this kind of setup, so I removed it. Nothing in this repo is reported without a script that reproduces it.

### 2. Dedupe before you split

The real Bangalore file has 27,748 non-empty rows but only 10,430 unique reviews once case and punctuation are normalised. 36 texts appear with different star ratings, and for those I keep the median. Skipping this step inflates macro-F1 by ~0.19 (see above).

### 3. Neutral ≠ "VADER near zero"

People writing a 3★ review still use mostly positive words ("food was good, nothing special, a bit pricey"). That's why the default ±0.05 neutral band almost never fires, and why every model mixes neutral up with positive (39% of neutral reviews get predicted as positive).

<p align="center">
  <img src="results/figures/confusion_best.png" width="38%"/>
  <img src="results/figures/learning_curve.png" width="52%"/>
</p>

---

## Repo layout

```
data/
  raw/zomato_bangalore_reviews.csv       real reviews (rating, review_text)
  synthetic/zomato_reviews_synthetic.csv the old dataset, kept for the audit
  README.md                              where the data comes from
src/zomato/
  data.py       loading, mojibake fix (ftfy), dedup, star -> label
  lexicon.py    VADER / TextBlob + small food-domain lexicon
  models.py     sklearn pipelines (NB, SVM, LR, word+char, +lexicon)
  aspects.py    keyword aspects + clause-level VADER
  evaluate.py   macro-F1, per-class F1, bootstrap CIs
experiments/    01..05, each one writes results/*.json + figures
results/        all numbers and plots in this README come from here
app/            small Streamlit demo
tests/          pytest (unit tests + checks on the dataset)
REPORT.md       the longer write-up
```

## Running it

```bash
git clone https://github.com/Aranya2801/Zomato-Review-Analysis.git
cd Zomato-Review-Analysis
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_analysis.py          # all experiments, ~5-6 min on a laptop CPU
python run_analysis.py 03       # just one
pytest -q                       # tests
streamlit run app/streamlit_app.py
```

Everything uses `random_state=42` and the same deduplicated 80/20 stratified split, so the numbers should match `results/` exactly. If you get something different, please open an issue.

## Limitations / what I'd do next

- **Single city, single source.** All reviews are from Bangalore. I haven't tested whether this transfers to other cities.
- **Stars are a noisy label.** Half-star reviews are much harder (61% accuracy vs 81% for whole stars). Some reviews are clearly mislabelled, e.g. a 5★ review that just says "nothing".
- **Code-mixed text.** A few reviews are Hinglish ("Tum se na ho paye gaa"), and nothing here handles that.
- **Aspect extraction is keyword-based.** "place" is too generic for ambience, and splitting on "but" barely changed the correlations (it was supposed to help).
- **No transformers yet.** Fine-tuning something like DistilBERT or IndicBERT is the obvious next step, especially for the neutral class. Ordinal regression (treating stars as ordered) is another thing to try.

## Data & license

Code is MIT (see `LICENSE`). The review text is public Zomato user content, and the source is in [`data/README.md`](data/README.md). Please use it for research/learning only.
