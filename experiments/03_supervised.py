"""Supervised models on the deduplicated data.

1. 5-fold CV on train for every model -> pick the best
2. evaluate on held-out test with bootstrap CI
3. leakage check: what happens if you DON'T dedupe
4. learning curve for the best model
5. sanity check on the 2.5-star cut-off
"""
import time

from common import FIGS, SEED, TEST_SIZE, get_split, save_json

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from zomato.data import LABELS, load_clean, load_raw
from zomato.evaluate import summary
from zomato.models import MODEL_NAMES, build

tr, te = get_split()
print(f"train={len(tr)} test={len(te)}")
res = {"n_train": len(tr), "n_test": len(te), "cv": {}, "test": {}}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
for name in MODEL_NAMES:
    t0 = time.time()
    s = cross_val_score(build(name), tr["review"], tr["label"], cv=skf, scoring="f1_macro", n_jobs=-1)
    res["cv"][name] = {"macro_f1_mean": round(s.mean(), 4), "macro_f1_std": round(s.std(), 4)}
    print(f"CV {name:18s} {s.mean():.4f} +- {s.std():.4f}  ({time.time()-t0:.0f}s)")

best = max(res["cv"], key=lambda k: res["cv"][k]["macro_f1_mean"])
res["best_by_cv"] = best

preds = {}
for name in MODEL_NAMES:
    m = build(name).fit(tr["review"], tr["label"])
    preds[name] = m.predict(te["review"])
    res["test"][name] = summary(te["label"], preds[name])
    print(f"TEST {name:18s} {res['test'][name]}")
    if name == best:
        (FIGS.parent / "models").mkdir(exist_ok=True)
        joblib.dump(m, FIGS.parent / "models" / "best_model.joblib", compress=3)

te.assign(pred=preds[best]).to_csv(FIGS.parent / "test_predictions.csv", index=False)

cm = confusion_matrix(te["label"], preds[best], labels=LABELS, normalize="true")
fig, ax = plt.subplots(figsize=(4.6, 4))
ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, values_format=".2f", cmap="Blues", colorbar=False)
ax.set_title(f"{best} (row-normalised)")
fig.tight_layout()
fig.savefig(FIGS / "confusion_best.png", dpi=150)

# --- leakage: random split on the raw (non-deduped) file
raw = load_raw()
rtr, rte = train_test_split(raw, test_size=TEST_SIZE, stratify=raw["label"], random_state=SEED)
m = build("lr_word").fit(rtr["review"], rtr["label"])
seen = rte["review"].isin(set(rtr["review"]))
res["leakage"] = {
    "raw_rows": len(raw),
    "test_rows_whose_text_is_in_train": round(float(seen.mean()), 4),
    "lr_word_on_raw_split": summary(rte["label"], m.predict(rte["review"]), with_ci=False),
    "lr_word_on_dedup_split": {k: res["test"]["lr_word"][k] for k in ["accuracy", "macro_f1"]},
}
print("leakage:", res["leakage"])

# --- learning curve (best model), fixed test set
fracs = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
lc = []
for f in fracs:
    sub = tr if f == 1.0 else tr.sample(frac=f, random_state=SEED)
    m = build(best).fit(sub["review"], sub["label"])
    lc.append({"n_train": len(sub), "macro_f1": summary(te["label"], m.predict(te["review"]), with_ci=False)["macro_f1"]})
    print("LC", lc[-1])
res["learning_curve"] = lc
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot([d["n_train"] for d in lc], [d["macro_f1"] for d in lc], marker="o")
ax.set_xscale("log")
ax.set_xticks([500, 1000, 2000, 4000, 8000], ["500", "1k", "2k", "4k", "8k"])
ax.minorticks_off()
ax.set_xlabel("training reviews (log scale)")
ax.set_ylabel("test macro-F1")
ax.set_title(f"Learning curve - {best}")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIGS / "learning_curve.png", dpi=150)

# --- cut-off check: treat 2.5 stars as neutral instead of negative
def alt(r):
    return "Negative" if r <= 2.0 else ("Neutral" if r < 4.0 else "Positive")

df = load_clean()
df["label"] = df["rating"].map(alt)
a_tr, a_te = train_test_split(df, test_size=TEST_SIZE, stratify=df["label"], random_state=SEED)
m = build("lr_word").fit(a_tr["review"], a_tr["label"])
res["cutoff_2.5_as_neutral_lr_word"] = summary(a_te["label"], m.predict(a_te["review"]), with_ci=False)
print("alt cut-off:", res["cutoff_2.5_as_neutral_lr_word"])

save_json(res, "03_supervised.json")
