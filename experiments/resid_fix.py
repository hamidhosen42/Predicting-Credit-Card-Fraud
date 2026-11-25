"""2026-11-23 H1/H2: can raw features correct the honest F13Z ranking? Nested on the frozen folds (fit on 4, score the 5th).
H1: LR offset on F13Z logit + one-hot segments (categoricals, small ints, flags, numeric deciles).
H2: LightGBM with init_score = F13Z logit on raw features (residual boosting), early stop on an inner split."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import rankdata
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import stack2 as S, zones_f13 as ZF
y, f, tr = S.y, S.f, ZF.tr
z = ZF.Z[0] | ZF.Z[1] | ZF.Z[2]
F13Z = ZF.F13 - 20 * z
def fr(v):
    o = np.zeros(len(v))
    for k in range(5): o[f == k] = (rankdata(v[f == k]) - 0.5) / (f == k).sum()
    return logit(o)
base = fr(F13Z)
fa = lambda o: np.array([roc_auc_score(y[f == k], o[f == k]) for k in range(5)])
ref = fa(base); print(f"F13Z fold-mean {ref.mean():.6f}", flush=True)
rep = lambda nm, o: (lambda d: print(f"{nm:28s} {d.mean():+6.2f} pts ({(d > 0).sum()}/5) {np.round(d, 1).tolist()}", flush=True))(1e5 * (fa(o) - ref))
X = tr.drop(columns=["id", "is_fraud"])
parts = []
for c in X.columns:
    s = X[c]
    if str(s.dtype) == "category" or s.nunique() <= 64: parts.append(pd.get_dummies(s.astype(str), prefix=c))
    else: parts.append(pd.get_dummies(pd.qcut(s, 10, duplicates="drop").astype(str), prefix=c))
OH = pd.concat(parts, axis=1).values.astype(np.float32); print("one-hot cols", OH.shape[1], flush=True)
if "h1" in sys.argv:
    for C in (0.001, 0.01, 0.1):
        o = np.zeros(len(y))
        for k in range(5):
            m = LogisticRegression(C=C, max_iter=500)
            A = np.column_stack([base, OH]); m.fit(A[f != k], y[f != k]); o[f == k] = m.decision_function(A[f == k])
        rep(f"H1 LR offset C={C}", o)
if "h2" in sys.argv:
    Xl = X.copy()
    for lr_, nl in ((0.02, 4), (0.02, 16)):
        o = np.zeros(len(y)); its = []
        for k in range(5):
            trn = np.where(f != k)[0]; rng = np.random.default_rng(k); rng.shuffle(trn); va, fit = trn[:60000], trn[60000:]
            ds = lgb.Dataset(Xl.iloc[fit], y[fit], init_score=base[fit]); dv = lgb.Dataset(Xl.iloc[va], y[va], init_score=base[va])
            p = dict(objective="binary", learning_rate=lr_, num_leaves=nl, min_data_in_leaf=500, feature_fraction=0.7, lambda_l2=10, verbose=-1, num_threads=4, metric="auc")
            b = lgb.train(p, ds, 2000, valid_sets=[dv], callbacks=[lgb.early_stopping(100, verbose=False)])
            its.append(b.best_iteration); o[f == k] = base[f == k] + b.predict(Xl[f == k], raw_score=True, num_iteration=max(b.best_iteration, 1))
        rep(f"H2 LGB resid lr{lr_} nl{nl} it{its}", o)
