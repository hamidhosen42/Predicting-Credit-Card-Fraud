"""2026-11-23 H3: do the Nov 18-23 public OOF members (busyaprime 52+TabM, megayak target-first LM + RealMLP, next2060 3) add to F13Z?
Nested: LR on [F13Z, member] fit on 4 folds, scored on the 5th (all inputs fold-ranked logit)."""
import numpy as np, pandas as pd
from scipy.stats import rankdata
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import stack2 as S, zones_f13 as ZF
y, f = S.y, S.f
z = ZF.Z[0] | ZF.Z[1] | ZF.Z[2]
def fr(v):
    o = np.zeros(len(v))
    for k in range(5): o[f == k] = (rankdata(v[f == k]) - 0.5) / (f == k).sum()
    return logit(o)
base = fr(ZF.F13 - 20 * z)
fa = lambda o: np.array([roc_auc_score(y[f == k], o[f == k]) for k in range(5)])
ref = fa(base)
N = "../banks_new/nov23/"
M = {}
bo = np.load(N + "busyaprime_s6e11-33-own-members/oof.npy", allow_pickle=False).astype(np.float64)
names = pd.read_csv(N + "busyaprime_s6e11-33-own-members/manifest.csv").name.tolist()
for i in range(bo.shape[1]): M["busya:" + (names[i] if i < len(names) else str(i))] = bo[:, i]
M["busya:tabm"] = np.load(N + "busyaprime_s6e11-33-own-members/tabm_oof.npy", allow_pickle=False)
for n in ("lm_oof",): M["megayak:tf_lm"] = np.load(N + "megayak_s6e11-target-first-lm/lm_oof.npy", allow_pickle=False)
for n in ("mlp", "mlp4"): M["megayak:" + n] = np.load(N + f"megayak_s6e11-realmlp-member/{n}_oof.npy", allow_pickle=False)
nx = pd.read_csv(N + "next2060_s6e11-next2060-oof/oof.csv")
assert (nx.is_fraud.values == y).all(), "next2060 row order"
for c in ("glmboost", "glmboost_pair", "realmlp"): M["next2060:" + c] = nx[c].values
lmA = fr(np.load("oof/LM_lmA_oof.npy", allow_pickle=False).astype(np.float64)) if __import__("os").path.exists("oof/LM_lmA_oof.npy") else None
rows = []
def gain(cols):
    o = np.zeros(len(y)); A = np.column_stack([base] + cols)
    for k in range(5):
        m = LogisticRegression(C=1.0, max_iter=300).fit(A[f != k], y[f != k]); o[f == k] = m.decision_function(A[f == k])
    return 1e5 * (fa(o) - ref)
R = {}
for n, v in M.items():
    v = np.asarray(v, np.float64)
    if np.isnan(v).any(): print(n, "has NaN", np.isnan(v).sum()); continue
    R[n] = fr(v); d = gain([R[n]])
    rows.append((n, roc_auc_score(y, v), np.corrcoef(R[n], base)[0, 1], d.mean(), (d > 0).sum()))
T = pd.DataFrame(rows, columns=["member", "auc", "corr_F13Z", "gain_pts", "folds_up"]).sort_values("gain_pts", ascending=False)
print(T.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
if lmA is not None: print("corr megayak tf_lm vs our LM_lmA %.4f" % np.corrcoef(R["megayak:tf_lm"], lmA)[0, 1])
top = T.member.head(8).tolist(); d = gain([R[n] for n in top]); print("top8 together", np.round(d, 1).tolist(), f"{d.mean():+.2f}")
T.to_csv("new_oof_gain.csv", index=False)
