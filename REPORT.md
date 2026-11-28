# Sentiment and aspect analysis of Zomato restaurant reviews

*Aranya Ghosh*. All numbers come from `results/*.json` and can be regenerated with `python run_analysis.py`.

## 1. Questions

1. How well do off-the-shelf sentiment lexicons (VADER, TextBlob) agree with the star rating a reviewer actually gave?
2. How much better do simple supervised models do, and how much labelled data do they need?
3. Which aspects of a visit (food, service, ambience, price, delivery, hygiene) explain the star rating?
4. Along the way: how much do data problems (synthetic data, duplicates) distort the results?

## 2. Data

**Main dataset.** 27,762 Zomato reviews from Bangalore with a 1–5 star rating (half stars allowed). Cleaning steps (`src/zomato/data.py`):

| step | rows |
|---|---|
| raw file | 27,762 |
| drop empty text | 27,748 |
| deduplicate (lower-case, strip punctuation) | **10,430** |

- 2,646 raw rows (9.5%) had multiply-encoded mojibake (`IsnÃƒÂ¢â‚¬â„¢t`). I repaired them with `ftfy`. Surprisingly this changed the scores by less than 0.002 macro-F1, but it makes the examples readable.
- 36 texts appear with conflicting ratings, and I keep the median rating for each.
- Labels: ≤2.5★ Negative (2,091), 3–3.5★ Neutral (1,917), ≥4★ Positive (6,422). Moving 2.5★ to neutral changes LR macro-F1 from 0.726 to 0.724, so the cut-off doesn't matter much.
- One stratified 80/20 split (seed 42) is used for **every** experiment: 8,344 train / 2,086 test.

**Old synthetic dataset.** This is the 5,000-row CSV the project originally used. It's only kept for the audit in §3.1.

## 3. Results

### 3.1 Audit of the original data (`01_audit_synthetic.py`)

| check | result |
|---|---|
| unique review texts | 37 of 5,000 rows |
| label vs rating | Neg 1.0–2.9, Neu 2.9–3.8, Pos 3.8–5.0 (pure threshold) |
| depth-2 tree on `Rating` only | 98.0% accuracy |
| cuisines / cities per restaurant | 10 / 8 (i.e. random) |
| TF-IDF+LR, random split | 100% accuracy, test texts seen in train: 100% |
| TF-IDF+LR, unseen-text split | 0.54 macro-F1 (runs: 0.58, 0.37, 0.58, 0.82, 0.38) |

Any accuracy reported on this file measures memorisation, not sentiment analysis.

### 3.2 Lexicon baselines (`02_lexicon_vs_stars.py`)

| method | thresholds (neg, pos) | macro-F1 [95% CI] | acc | Spearman ρ vs stars |
|---|---|---|---|---|
| VADER | −0.05, 0.05 | 0.536 [0.516, 0.556] | 0.719 | 0.557 |
| VADER | 0.00, 0.75 (tuned on train) | 0.619 [0.597, 0.640] | 0.702 | |
| VADER + food lexicon | −0.05, 0.05 | 0.546 [0.528, 0.565] | 0.730 | 0.567 |
| VADER + food lexicon | 0.00, 0.75 | **0.626** [0.605, 0.647] | 0.711 | |
| TextBlob | −0.05, 0.05 | 0.546 [0.525, 0.567] | 0.703 | 0.583 |
| TextBlob | 0.00, 0.20 | 0.617 [0.595, 0.638] | 0.692 | |

- The median VADER compound score for an exactly-3★ review is **+0.74**. Restaurant reviews are written in a positive register, so "neutral" for this domain means "mildly positive" for VADER. Tuning just the two thresholds gives +0.08 macro-F1.
- The food lexicon (~50 words such as *bland, overpriced, stale, soggy, yummy*; written up front, not fitted to errors) gives a small, consistent gain of about +0.01, but the CIs overlap.
- About 8–9% of 1★ test reviews get a VADER score above 0.5. These are mostly sarcasm, or praise for one thing followed by a complaint about another.

### 3.3 Supervised models (`03_supervised.py`)

5-fold CV on train (macro-F1, mean ± sd) and held-out test:

| model | CV | test macro-F1 [95% CI] | F1 neg | F1 neu | F1 pos |
|---|---|---|---|---|---|
| word TF-IDF + ComplementNB | 0.634 ± 0.011 | 0.652 [0.630, 0.673] | 0.805 | 0.280 | 0.869 |
| word TF-IDF + LinearSVC | 0.711 ± 0.011 | 0.708 [0.686, 0.728] | 0.825 | 0.430 | 0.868 |
| word TF-IDF + LR | 0.719 ± 0.013 | **0.726** [0.704, 0.747] | 0.820 | 0.494 | 0.865 |
| word + char TF-IDF + LR | **0.723** ± 0.017 | 0.724 [0.701, 0.744] | 0.820 | 0.484 | 0.867 |
| word + char + lexicon + LR | 0.720 ± 0.017 | 0.721 [0.700, 0.741] | 0.827 | 0.469 | 0.865 |

- The three LR variants are statistically indistinguishable. I report word+char as "best" because that was decided by CV *before* looking at test. Plain word-LR happens to be marginally better on test.
- Lexicon features add nothing once the model has TF-IDF. It already learns the sentiment words, along with domain words like *bland* that VADER lacks.
- **Learning curve** (word+char LR, same test set): 417 reviews → 0.620, 834 → 0.663, 1.7k → 0.687, 3.3k → 0.694, 5k → 0.710, 6.7k → 0.720, 8.3k → 0.724. About 400 labels already match a tuned lexicon. The curve is still rising slowly at 8k.
- **Duplicate leakage:** on the raw (non-deduplicated) file, 76.6% of test rows have their exact text in train. Word-LR then reports 0.917 macro-F1 / 0.939 accuracy, against 0.726 / 0.787 when deduplicated.

### 3.4 Error analysis (`05_error_analysis.py`)

- Error rate 21.1%. 87.5% of errors are off by one class (always involving neutral), and only 55 / 2,086 are positive↔negative swaps.
- Row-normalised confusion: 39% of true-neutral reviews are predicted positive, 13% negative.
- Best model vs tuned food-VADER, McNemar χ² = 50.3, p ≈ 1.3e-12 (best right & VADER wrong: 335; the reverse: 174).
- Half-star reviews: 61.5% accuracy vs 80.7% for whole stars.
- By length: ≤20 words 0.69, 21–40 words 0.71, 41–80 words 0.74, >80 words 0.71 macro-F1. Very short reviews ("better", "nothing", "excess amount") carry almost no signal.
- Typical failure types (see `results/error_examples.md`): mild complaints with 3★ ("curry was too spicy!"), Hinglish ("Tum se na ho paye gaa"), sarcasm, and ratings that don't match the text.

### 3.5 What drives the rating? (`04_aspects.py`)

Each review is split into clauses (on sentence punctuation and on *but / however / although*). A clause counts toward an aspect if it contains one of that aspect's keywords, and its VADER score becomes that aspect's sentiment. I then regress stars on all six aspect scores plus a "mentioned" dummy per aspect (OLS, HC3 robust SEs, n = 10,430, R² = 0.35).

| aspect | coverage | stars per +1 sentiment [95% CI] | effect of just mentioning it |
|---|---|---|---|
| food | 83% | **1.40** [1.33, 1.47] | −0.11 |
| delivery | 36% | 0.81 [0.71, 0.91] | **−0.36** |
| hygiene | 5% | 0.78 [0.60, 0.96] | **−0.57** |
| service | 42% | 0.63 [0.55, 0.71] | −0.14 |
| price | 26% | 0.38 [0.27, 0.49] | −0.08 |
| ambience | 57% | 0.24 [0.16, 0.32] | +0.32 |

- Food sentiment matters more than twice as much as service.
- Hygiene and delivery are "complaint topics": mentioning them predicts a lower rating even at the same sentiment score.
- The ambience dummy is positive mostly because "place" is in its keyword list, and people write "great place". So I wouldn't read much into that one.
- Mixed reviews: good food + bad service (n = 39) average 3.41★, and bad food + good service (n = 19) average 3.26★. That's consistent with food carrying more weight, though the groups are small.
- The *but*-split didn't help in aggregate: service ρ went 0.448 → 0.459, and the other aspects dropped by ≤0.013. It does fix individual mixed sentences, which is why the demo app uses it.

## 4. Takeaways

1. Check the data before the model. Both the synthetic file and the duplicated real file produced impressive numbers that were wrong.
2. On restaurant reviews, generic lexicons need re-thresholding to be usable at all. A plain TF-IDF + LR trained on a few hundred labels beats them anyway.
3. Three-class star sentiment is bottlenecked by the neutral class. That's partly a label problem (3★ text reads positive), so better models will only go so far without better labels.
4. For a restaurant, food quality dominates the rating. Hygiene and delivery mostly come up when something has gone wrong.

## 5. Limitations

Single city and single platform; star ratings used as noisy ground truth; keyword-based aspects; no transformer baseline (planned: DistilBERT / IndicBERT fine-tuning, ordinal loss); the OLS is associational, not causal.
