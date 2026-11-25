"""2026-11-22: replay of E1's leftover direction R on OOF rows (answer to a notebook comment).
Each test file (logit ranks) is fit as a ridge blend of bank members' test predictions; the same weights applied to the members'
OOF predictions (per-fold logit ranks) give a replayed OOF vector. No labels in the fit. R = replay(P8) - replay(O) with its
projection on the replayed step directions removed; then AUC of replay(O) + t R per fold."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
import stack2 as S
y, f = S.y, S.f
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
def fr(v):
    o = np.zeros(len(v))
    for k in range(5): o[f == k] = (rankdata(v[f == k]) - 0.5) / (f == k).sum()
    return logit(o)
fa = lambda o: np.array([roc_auc_score(y[f == k], o[f == k]) for k in range(5)])
pool = [c for c in S.clean_members() if c in S.BT.columns and c in S.BO.columns]
XT = np.column_stack([L(S.BT[c].values) for c in pool]); XO = np.column_stack([fr(S.BO[c].values) for c in pool])
mu, sd = XT.mean(0), XT.std(0); XT = (XT - mu) / sd; XO = (XO - XO.mean(0)) / XO.std(0)
print(f"{len(pool)} members")
G = "../banks_new/nov21/goodpjw_536/"; SUB = "../submissions/files/"
ids = pd.read_csv("../data/test.csv", usecols=["id"]).id.values
get = lambda p: L(pd.read_csv(p).set_index("id").loc[ids].is_fraud.values)
files = {s: get(G + f"submission_step_{s}.csv") for s in "jklmn"}
files["o"] = get(G + "submission.csv"); files["p8"] = get(SUB + "PM8r8b.csv")
rep, r2 = {}, {}
for n, v in files.items():
    m = Ridge(alpha=1.0).fit(XT, v); r2[n] = m.score(XT, v); rep[n] = XO @ m.coef_ + m.intercept_
print("test fit R2:", {k: round(x, 5) for k, x in r2.items()})
# share of each test-side direction explained by the members
def dirshare(a, b):
    d = files[a] - files[b]; dm = Ridge(alpha=1.0).fit(XT, d); return dm.score(XT, d)
print("R2 of directions: P8-O %.3f, O-N %.3f, K-J %.3f" % (dirshare("p8", "o"), dirshare("o", "n"), dirshare("k", "j")))
B = np.column_stack([rep["k"] - rep["j"], rep["l"] - rep["k"], rep["m"] - rep["l"], rep["n"] - rep["m"], rep["o"] - rep["n"]])
dP = rep["p8"] - rep["o"]; R = dP - B @ np.linalg.lstsq(B, dP, rcond=None)[0]
base = fa(rep["o"]); print(f"replayed O AUC {base.mean():.6f}; replayed P8 {fa(rep['p8']).mean():.6f}")
for t in (0.15, 0.30, 0.45, 0.60):
    d = 1e5 * (fa(rep["o"] + t * R) - base); d2 = 1e5 * (fa(rep["o"] + t * dP) - base)
    print(f"t={t:.2f}: O+tR {d.mean():+.1f} pts ({(d > 0).sum()}/5)   plain O+t(P8-O) {d2.mean():+.1f} ({(d2 > 0).sum()}/5)")
