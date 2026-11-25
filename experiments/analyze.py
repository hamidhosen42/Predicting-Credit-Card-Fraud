"""E1/E6/E7: OOF correlation, paired fold deltas, public-LB-size bootstrap noise, blending comparisons.
Usage: py -3.10 experiments/analyze.py <exp_id> [<exp_id> ...]"""
import sys, os
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from common import load, folds, T, OOF_DIR, ROOT
import pandas as pd

ids = sys.argv[1:]
y = pd.read_csv(os.path.join(ROOT, "data", "train.csv"), usecols=[T])[T].values.astype(int)
f = folds(y)
O = {e: np.load(os.path.join(OOF_DIR, f"{e}_oof.npy")) for e in ids}
R = {e: rankdata(v) / len(v) for e, v in O.items()}
rng = np.random.default_rng(0)

print("=== single-model OOF AUC and per-fold ===")
for e in ids:
    fa = [roc_auc_score(y[f == k], O[e][f == k]) for k in range(5)]
    print(f"{e:22s} {roc_auc_score(y, O[e]):.5f} folds={np.round(fa,5).tolist()}")

print("\n=== Spearman OOF correlation ===")
print(pd.DataFrame([[spearmanr(O[a], O[b])[0] for b in ids] for a in ids], ids, ids).round(4).to_string())

print("\n=== Paired deltas vs first model: per-fold, and bootstrap over public-sized (60k) subsets ===")
base = ids[0]
n_pub = 60000
draws = [rng.choice(len(y), n_pub, replace=False) for _ in range(200)]
sd_single = np.std([roc_auc_score(y[d], O[base][d]) for d in draws])
print(f"sd of a single model's AUC over 200 random 60k subsets: {sd_single:.5f}")
for e in ids[1:]:
    fd = [roc_auc_score(y[f == k], O[e][f == k]) - roc_auc_score(y[f == k], O[base][f == k]) for k in range(5)]
    dd = np.array([roc_auc_score(y[d], O[e][d]) - roc_auc_score(y[d], O[base][d]) for d in draws])
    print(f"{e:22s} fold deltas={np.round(fd,5).tolist()} wins={sum(np.array(fd)>0)}/5 | "
          f"60k-subset delta mean={dd.mean():+.5f} sd={dd.std():.5f} P(better)={np.mean(dd>0):.2f}")

if len(ids) > 1:
    print("\n=== Blends (equal weight) ===")
    prob = np.mean([O[e] if O[e].min() >= 0 and O[e].max() <= 1 else 1 / (1 + np.exp(-O[e])) for e in ids], 0)
    lg = np.mean([logit(np.clip(O[e], 1e-7, 1 - 1e-7)) if O[e].min() >= 0 and O[e].max() <= 1 else O[e] for e in ids], 0)
    rk = np.mean([R[e] for e in ids], 0)
    for name, v in [("prob-avg", prob), ("logit-avg", lg), ("rank-avg", rk)]:
        print(f"{name:10s} {roc_auc_score(y, v):.5f}")
    # Nested stacking: logistic regression on logit-ranks, fitted on 4 folds, scored on the 5th
    Z = np.c_[[logit(np.clip(R[e], 1e-6, 1 - 1e-6)) for e in ids]].T
    st = np.zeros(len(y)); coefs = []
    for k in range(5):
        m = LogisticRegression(C=1.0, max_iter=1000).fit(Z[f != k], y[f != k])
        st[f == k] = m.decision_function(Z[f == k]); coefs.append(m.coef_[0])
    print(f"LR-stack (fold-nested) {roc_auc_score(y, st):.5f} mean coefs={np.round(np.mean(coefs,0),3).tolist()}")
