"""Where does the best model go wrong? (run 03_supervised.py first)"""
from common import FIGS, RESULTS, get_split, save_json

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

from zomato.data import LABELS
from zomato.evaluate import summary
from zomato.lexicon import vader_batch

te = pd.read_csv(RESULTS / "test_predictions.csv")
lex = json.loads((RESULTS / "02_lexicon.json").read_text())
neg, pos = lex["test"]["vader_food_tuned_thr"]["thresholds_neg_pos"]
te["vader_food"] = vader_batch(te["review"], domain=True)
te["vader_pred"] = np.where(te["vader_food"] >= pos, "Positive",
                            np.where(te["vader_food"] <= neg, "Negative", "Neutral"))

res = {}
order = {l: i for i, l in enumerate(LABELS)}
dist = (te["label"].map(order) - te["pred"].map(order)).abs()
wrong = te[dist > 0]
res["error_rate"] = round(float((dist > 0).mean()), 4)
res["errors_off_by_one_class"] = round(float((dist[dist > 0] == 1).mean()), 4)
res["errors_pos_neg_swap"] = int((dist == 2).sum())
res["errors_involving_neutral"] = round(float(((wrong["label"] == "Neutral") | (wrong["pred"] == "Neutral")).mean()), 4)

# McNemar: best supervised vs tuned food-VADER on the same test reviews
a = te["pred"] == te["label"]
b = te["vader_pred"] == te["label"]
table = [[int((a & b).sum()), int((a & ~b).sum())], [int((~a & b).sum()), int((~a & ~b).sum())]]
mc = mcnemar(table, exact=False, correction=True)
res["mcnemar_best_vs_vader_food"] = {"table": table, "stat": round(float(mc.statistic), 2), "p": float(f"{mc.pvalue:.3g}")}

# by review length
te["len_bin"] = pd.cut(te["n_words"], [0, 20, 40, 80, 1000], labels=["<=20", "21-40", "41-80", ">80"])
res["macro_f1_by_length"] = {str(k): summary(g["label"], g["pred"], with_ci=False)["macro_f1"]
                             for k, g in te.groupby("len_bin", observed=True)}
res["n_by_length"] = te["len_bin"].value_counts().sort_index().astype(int).to_dict()
res["n_by_length"] = {str(k): v for k, v in res["n_by_length"].items()}

# half stars vs whole stars
half = te["rating"] % 1 != 0
res["accuracy_half_star_reviews"] = round(float(a[half].mean()), 4)
res["accuracy_whole_star_reviews"] = round(float(a[~half].mean()), 4)

for k, v in res.items():
    print(f"{k:32s} {v}")

fig, ax = plt.subplots(figsize=(5.5, 3.4))
ax.bar(list(res["macro_f1_by_length"]), list(res["macro_f1_by_length"].values()))
ax.set_ylim(0.5, 0.85)
ax.set_xlabel("review length (words)")
ax.set_ylabel("macro-F1")
ax.set_title("Best model by review length")
fig.tight_layout()
fig.savefig(FIGS / "f1_by_length.png", dpi=150)

# a few examples for the report (shortest ones so they're readable)
lines = ["# Error examples (test set, best model)\n",
         "Picked the shortest misclassified reviews per (true, predicted) pair. Not cherry-picked otherwise.\n"]
for (t, p), g in wrong.groupby(["label", "pred"]):
    lines.append(f"\n## true = {t}, predicted = {p}  (n = {len(g)})\n")
    for _, r in g.sort_values("n_words").head(4).iterrows():
        lines.append(f"- [{r['rating']}*] {r['review'][:220]}")
(RESULTS / "error_examples.md").write_text("\n".join(lines) + "\n")
save_json(res, "05_errors.json")
