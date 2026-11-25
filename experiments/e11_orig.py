"""E11: label-free / original-only members. Distances from each train/test row to ORIGINAL fraud and non-fraud rows
(train labels never used -> honest), and LGB trained only on the original 20k. Evaluated inside the F14N stack."""
import os, warnings, numpy as np, pandas as pd, rx
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
from common import load, CAT, NUM, BOOL, ROOT
warnings.filterwarnings("ignore")
tr, te = load(); y = rx.y
o = pd.read_csv(os.path.join(ROOT, "banks_new/milanfx__s6e11originaldata/credit_card_fraud_2026.csv"))
for c in BOOL: o[c] = o[c].astype(str).str.lower().map({"true": 1, "false": 0}).astype(int)
yo = o.is_fraud.values.astype(int)
A = pd.concat([tr[NUM + CAT + BOOL], te[NUM + CAT + BOOL], o[NUM + CAT + BOOL]], ignore_index=True); ntr, nte = len(tr), len(te)
Z = [ndtri(rankdata(A[c].values) / (len(A) + 1)) for c in NUM]
Z += [pd.get_dummies(A[c].astype(str)).values.astype(np.float32) / np.sqrt(2) for c in CAT]
Z += [(A[c].astype(float).values - A[c].astype(float).mean()) / (A[c].astype(float).std() + 1e-9) for c in BOOL]
Z = np.column_stack(Z).astype(np.float32); Zq, Zo = Z[:ntr + nte], Z[ntr + nte:]
M = {}
dF = NearestNeighbors(n_neighbors=10, n_jobs=4).fit(Zo[yo == 1]).kneighbors(Zq)[0]
dN = NearestNeighbors(n_neighbors=10, n_jobs=4).fit(Zo[yo == 0]).kneighbors(Zq)[0]
M["o_d1any"] = np.minimum(dF[:, 0], dN[:, 0])
M["o_dN1"] = dN[:, 0]; M["o_dF1"] = -dF[:, 0]
M["o_ratio1"] = np.log(dN[:, 0] + 1e-3) - np.log(dF[:, 0] + 1e-3)
M["o_ratio10"] = np.log(dN.mean(1) + 1e-3) - np.log(dF.mean(1) + 1e-3)
X = A.copy()
for c in CAT: X[c] = X[c].astype("category")
X = X.astype({c: float for c in NUM + BOOL})
g = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=4)
g.fit(X.iloc[ntr + nte:], yo); M["o_lgb_origonly"] = g.predict_proba(X.iloc[:ntr + nte])[:, 1]
b = rx.base()
for n, v in M.items():
    oo, tt = v[:ntr].astype(np.float64), v[ntr:].astype(np.float64)
    a = roc_auc_score(y, oo); print(f"{n}: alone AUC {a:.5f}", flush=True)
    d, _, _ = rx.add("E11_" + n, oo, tt); rx.rep("  +" + n, d)
    np.save(f"../research/E11_{n}_oof.npy", oo); np.save(f"../research/E11_{n}_test.npy", tt)
    rx.S.BO.drop(columns=["own:E11_" + n], inplace=True); rx.S.BT.drop(columns=["own:E11_" + n], inplace=True)
