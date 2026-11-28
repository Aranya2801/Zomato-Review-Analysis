"""How well do off-the-shelf lexicons (VADER, TextBlob) agree with star ratings?

No training needed, but to be fair to the supervised models I evaluate on the
exact same test split. Thresholds are either the defaults (+-0.05) or tuned
on the train split only.
"""
from common import FIGS, get_split, save_json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from zomato.evaluate import summary
from zomato.lexicon import score_to_label, textblob_batch, vader_batch

tr, te = get_split()
SCORERS = {
    "vader": lambda x: vader_batch(x),
    "vader_food": lambda x: vader_batch(x, domain=True),
    "textblob": textblob_batch,
}
for d in (tr, te):
    for name, fn in SCORERS.items():
        d[name] = fn(d["review"])

res = {"label_counts_train": tr["label"].value_counts().to_dict(),
       "label_counts_test": te["label"].value_counts().to_dict(),
       "spearman_vs_stars_test": {}, "test": {}}


def to_labels(scores, neg, pos):
    return np.where(scores >= pos, "Positive", np.where(scores <= neg, "Negative", "Neutral"))


def tune(scores, y):
    best = (-1.0, (0.0, 0.0))
    for neg in np.arange(-0.6, 0.41, 0.05):
        for pos in np.arange(neg + 0.05, 0.96, 0.05):
            f = summary(y, to_labels(scores, neg, pos), with_ci=False)["macro_f1"]
            if f > best[0]:
                best = (f, (round(float(neg), 2), round(float(pos), 2)))
    return best[1]


for name in SCORERS:
    rho, _ = spearmanr(te[name], te["rating"])
    res["spearman_vs_stars_test"][name] = round(float(rho), 4)
    res["test"][f"{name}_default_thr"] = summary(te["label"], te[name].map(score_to_label))
    neg, pos = tune(tr[name].values, tr["label"].values)
    r = summary(te["label"], to_labels(te[name].values, neg, pos))
    r["thresholds_neg_pos"] = [neg, pos]
    res["test"][f"{name}_tuned_thr"] = r

for k, v in res["test"].items():
    print(f"{k:24s} acc={v['accuracy']:.3f}  macroF1={v['macro_f1']:.3f} "
          f"CI={v['macro_f1_ci']}  {v.get('thresholds_neg_pos', '')}")
print("spearman:", res["spearman_vs_stars_test"])

# share of 1-star reviews that VADER thinks are clearly positive
one = te[te["rating"] <= 1.5]
res["test_1star_vader_gt_0.5"] = {
    "vader": round(float((one["vader"] > 0.5).mean()), 4),
    "vader_food": round(float((one["vader_food"] > 0.5).mean()), 4),
}
print(res["test_1star_vader_gt_0.5"])

# figure on all data (train+test, no labels used for fitting anything)
alld = pd.concat([tr, te])
stars = [1, 2, 3, 4, 5]
r = alld["rating"].round().clip(1, 5)
fig, ax = plt.subplots(figsize=(7, 4))
ax.boxplot([alld.loc[r == s, "vader"] for s in stars], showfliers=False)
ax.set_xticks(range(1, 6), [str(s) for s in stars])
ax.axhline(0.05, ls="--", lw=0.8, c="gray")
ax.axhline(-0.05, ls="--", lw=0.8, c="gray")
ax.set_xlabel("star rating (rounded)")
ax.set_ylabel("VADER compound")
ax.set_title("VADER compound by star rating (dashed = default thresholds)")
fig.tight_layout()
fig.savefig(FIGS / "vader_by_star.png", dpi=150)

save_json(res, "02_lexicon.json")
