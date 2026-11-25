"""Replay guide for lab_t553 candidates: ridge of 289 bank members' test preds -> same weights on OOF (no labels in the fit)."""
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
exec(open("lab_t553.py").read().split("src = {")[0])
import stack2 as SS
from scipy.special import logit as lg
y, f = SS.y, SS.f
def fr(v):
    o = np.zeros(len(v))
    for k in range(5): o[f == k] = (rankdata(v[f == k]) - 0.5) / (f == k).sum()
    return lg(o)
fa = lambda o: np.array([roc_auc_score(y[f == k], o[f == k]) for k in range(5)])
pool = [c for c in SS.clean_members() if c in SS.BT.columns and c in SS.BO.columns]
XT = np.column_stack([L(SS.BT[c].values) for c in pool]); XO = np.column_stack([fr(SS.BO[c].values) for c in pool])
XT = (XT - XT.mean(0)) / XT.std(0); XO = (XO - XO.mean(0)) / XO.std(0)
rp = lambda v: XO @ Ridge(alpha=1.0).fit(XT, v).coef_
src = {n: get(SUB + n + ".csv") for n in ("PM8r8b", "F13Z_zones", "PMCV3Z_zones", "PM9r1b")}
RT = rp(T); RB = np.column_stack([rp(B[:, i]) for i in range(B.shape[1])])
def orth_r(d, Bm): return d - Bm @ np.linalg.lstsq(Bm, d, rcond=None)[0]
base = fa(RT); print(f"replayed T AUC {base.mean():.6f}")
R8 = orth_r(rp(src["PM8r8b"]) - RT, RB)
RF = orth_r(rp(src["F13Z_zones"]) - RT, np.column_stack([RB, R8]))
RC = orth_r(rp(src["PMCV3Z_zones"]) - RT, np.column_stack([RB, R8]))
rep = lambda lab, v: (lambda d: print(f"{lab:26s} {d.mean():+6.1f} pts ({(d > 0).sum()}/5)"))(1e5 * (fa(v) - base))
for a in (0.15, 0.3, 0.45): rep(f"T + {a} R8", RT + a * R8)
for b in (0.1, 0.2, 0.3): rep(f"T + {b} RF(F13Z)", RT + b * RF)
for b in (0.1, 0.2, 0.3): rep(f"T + {b} RC(PMCV3Z)", RT + b * RC)
rep("T + 0.3 R8 + 0.2 RF", RT + 0.3 * R8 + 0.2 * RF)
