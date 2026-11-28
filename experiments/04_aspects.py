"""Which aspect of the experience actually drives the star rating?

For every review I get a VADER score per aspect (only from the clauses that
mention it), then regress the star rating on those scores. Unmentioned
aspects are set to 0 and get a separate "mentioned" dummy so that "not
talked about" isn't confused with "neutral".
"""
from common import FIGS, save_json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

from zomato.aspects import ASPECTS, aspect_scores
from zomato.data import load_clean

df = load_clean()
A = list(ASPECTS)

with_split = pd.DataFrame([aspect_scores(t, contrast=True) for t in df["review"]])
no_split = pd.DataFrame([aspect_scores(t, contrast=False) for t in df["review"]])

res = {"coverage": {}, "spearman_vs_stars": {}, "mean_score_by_label": {}}
for a in A:
    m = with_split[a].notna()
    res["coverage"][a] = round(float(m.mean()), 4)
    r1, _ = spearmanr(with_split.loc[m, a], df.loc[m, "rating"])
    m2 = no_split[a].notna()
    r0, _ = spearmanr(no_split.loc[m2, a], df.loc[m2, "rating"])
    res["spearman_vs_stars"][a] = {"sentence_split": round(float(r0), 4),
                                   "sentence+contrast_split": round(float(r1), 4)}
    res["mean_score_by_label"][a] = (with_split[a].groupby(df["label"]).mean().round(3).to_dict())

# OLS: rating ~ aspect scores + mention dummies
X = pd.DataFrame(index=df.index)
for a in A:
    X[f"{a}_score"] = with_split[a].fillna(0.0)
    X[f"{a}_mentioned"] = with_split[a].notna().astype(int)
X = sm.add_constant(X)
ols = sm.OLS(df["rating"], X).fit(cov_type="HC3")  # robust SEs
res["ols_r2"] = round(float(ols.rsquared), 4)
res["ols_n"] = int(ols.nobs)
res["ols_coefs"] = {
    k: {"coef": round(float(ols.params[k]), 4),
        "ci95": [round(float(x), 4) for x in ols.conf_int().loc[k]],
        "p": float(f"{ols.pvalues[k]:.3g}")}
    for k in ols.params.index if k.endswith("_score")
}
print(ols.summary().tables[1])

# "mixed" reviews: food clearly good but service clearly bad (and vice versa)
f, s = with_split["food"], with_split["service"]
good_food_bad_service = (f > 0.3) & (s < -0.3)
bad_food_good_service = (f < -0.3) & (s > 0.3)
res["mixed"] = {
    "good_food_bad_service_n": int(good_food_bad_service.sum()),
    "good_food_bad_service_mean_stars": round(float(df.loc[good_food_bad_service, "rating"].mean()), 3),
    "bad_food_good_service_n": int(bad_food_good_service.sum()),
    "bad_food_good_service_mean_stars": round(float(df.loc[bad_food_good_service, "rating"].mean()), 3),
}
print(res["mixed"])

# figure: coefficients with CI
co = pd.DataFrame(res["ols_coefs"]).T.sort_values("coef")
fig, ax = plt.subplots(figsize=(6, 3.6))
y = np.arange(len(co))
err = np.array([[c - lo, hi - c] for c, (lo, hi) in zip(co["coef"], co["ci95"])]).T
ax.errorbar(co["coef"], y, xerr=err, fmt="o", capsize=3)
ax.set_yticks(y, [i.replace("_score", "") for i in co.index])
ax.axvline(0, c="gray", lw=0.8)
ax.set_xlabel("stars per +1 aspect sentiment (OLS, 95% CI)")
ax.set_title(f"What moves the rating? (R² = {res['ols_r2']:.2f})")
fig.tight_layout()
fig.savefig(FIGS / "aspect_coefficients.png", dpi=150)

fig, ax = plt.subplots(figsize=(6, 3.2))
cov = pd.Series(res["coverage"]).sort_values()
ax.barh(cov.index, cov.values)
ax.set_xlabel("share of reviews mentioning aspect")
fig.tight_layout()
fig.savefig(FIGS / "aspect_coverage.png", dpi=150)

for a in A:
    print(f"{a:9s} cov={res['coverage'][a]:.2f}  rho={res['spearman_vs_stars'][a]}")
save_json(res, "04_aspects.json")
