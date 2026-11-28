"""Why I stopped using the original dataset.

The first version of this repo used a 5,000-row CSV (now in data/synthetic/).
Every model scored really high on it, which made me suspicious. This script
shows what's actually going on.
"""
from common import SEED, save_json

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.tree import DecisionTreeClassifier

from zomato.data import load_synthetic
from zomato.evaluate import summary
from zomato.models import build

df = load_synthetic()
res = {"n_rows": len(df), "n_unique_reviews": int(df["Review"].nunique())}

# 1) how many different texts are there really?
res["rows_per_unique_text_mean"] = round(len(df) / df["Review"].nunique(), 1)
res["texts_with_more_than_one_label"] = int((df.groupby("Review")["Sentiment_Label"].nunique() > 1).sum())

# 2) the label is just a threshold on Rating
rng = df.groupby("Sentiment_Label")["Rating"].agg(["min", "max"])
res["rating_range_per_label"] = {k: [float(a), float(b)] for k, (a, b) in rng.iterrows()}
tree = DecisionTreeClassifier(max_depth=2).fit(df[["Rating"]], df["Sentiment_Label"])
res["depth2_tree_on_rating_accuracy"] = float((tree.predict(df[["Rating"]]) == df["Sentiment_Label"]).mean())

# 3) metadata is random: every restaurant appears under every cuisine
res["cuisines_per_restaurant"] = float(df.groupby("Restaurant_Name")["Cuisine"].nunique().mean())
res["cities_per_restaurant"] = float(df.groupby("Restaurant_Name")["City"].nunique().mean())

# 4) random split vs split by text -> leakage
X, y = df["Review"], df["Sentiment_Label"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
m = build("lr_word").fit(Xtr, ytr)
res["random_split"] = summary(yte, m.predict(Xte), with_ci=False)
res["random_split_test_texts_seen_in_train"] = float(Xte.isin(set(Xtr)).mean())

gss = GroupShuffleSplit(n_splits=5, test_size=0.25, random_state=SEED)
f1s = []
for tr_i, te_i in gss.split(X, y, groups=X):
    if y.iloc[te_i].nunique() < 3:
        continue
    m = build("lr_word").fit(X.iloc[tr_i], y.iloc[tr_i])
    f1s.append(summary(y.iloc[te_i], m.predict(X.iloc[te_i]), with_ci=False)["macro_f1"])
res["grouped_split_macro_f1_mean"] = round(float(np.mean(f1s)), 4)
res["grouped_split_macro_f1_runs"] = f1s
res["grouped_split_note"] = "test reviews never seen in train; only ~9 unique texts per test fold so this is very noisy"

for k, v in res.items():
    print(f"{k:42s} {v}")
save_json(res, "01_synthetic_audit.json")
