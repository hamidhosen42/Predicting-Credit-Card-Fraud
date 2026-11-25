"""Adversarial validation (train vs test) + analytic/empirical leaderboard-noise estimate."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from common import load, FEATS, T

tr, te = load()
X = pd.concat([tr[FEATS], te[FEATS]], ignore_index=True)
y = np.r_[np.zeros(len(tr)), np.ones(len(te))]
oof = np.zeros(len(y))
imp = np.zeros(len(FEATS))
for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)):
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, verbose=-1, n_jobs=12)
    m.fit(X.iloc[a], y[a]); oof[b] = m.predict_proba(X.iloc[b])[:, 1]; imp += m.booster_.feature_importance("gain")
print("ADVERSARIAL AUC (train vs test):", round(roc_auc_score(y, oof), 5))
print(pd.Series(imp, FEATS).sort_values(ascending=False).head(8).round(0).to_string())

# Hanley-McNeil SE of AUC for given positive/negative counts
def hm_se(auc, npos, nneg):
    q1 = auc / (2 - auc); q2 = 2 * auc ** 2 / (1 + auc)
    return np.sqrt((auc * (1 - auc) + (npos - 1) * (q1 - auc ** 2) + (nneg - 1) * (q2 - auc ** 2)) / (npos * nneg))
p = tr[T].mean(); nte = len(te)
for frac, name in [(0.2, "public(20%,assumed)"), (0.8, "private(80%,assumed)"), (0.2 * 0.7 / 0.7, "")]:
    if not name: continue
    n = int(nte * frac); npos = int(n * p)
    print(f"{name}: n={n} est_pos={npos} AUC SE at 0.95 = {hm_se(0.95, npos, n - npos):.5f}")
