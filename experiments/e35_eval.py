"""E35 (GPT real-data handoff): pair composite-likelihood members inside F14N + cluster gate + per-fold test transfer check."""
import time, numpy as np, pandas as pd, rx
from scipy.stats import rankdata, spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
t0 = time.time(); y, f, S = rx.y, rx.f, rx.S; D = "../incoming/e35/"
tr_id = pd.read_csv("../data/train.csv", usecols=["id"]).id.values
print("X folds.npy match:", (np.load(D + "folds.npy", allow_pickle=False) == f).all())
O = pd.read_csv(D + "oof.csv").set_index("id").loc[tr_id]; T = pd.read_csv(D + "test.csv").set_index("id").loc[S.ids_test]
assert (O.fold.values == f).all()
P = np.load(D + "test_per_fold.npz", allow_pickle=False); print("X npz keys", list(P.keys())[:8])
Xo, Xt = S.X(rx.POOL); b = rx.base()
lab = fcluster(linkage(squareform(1 - np.corrcoef(Xo.T), checks=False), "average"), 0.005, "distance")
Xc = np.column_stack([Xo[:, lab == c].mean(1) for c in range(1, lab.max() + 1)])
def run(X):
    s = np.zeros(len(y))
    for k in range(5): s[f == k] = LogisticRegression(C=0.005, solver="newton-cholesky", max_iter=300).fit(X[f != k], y[f != k]).decision_function(X[f == k])
    return rx.fa(rx.final(s)[0])
base_c = run(Xc)
for n in ("marginal_lr", "allpair_lr", "allpair_strongreg"):
    oo, tt = O[n].values.astype(np.float64), T[n].values.astype(np.float64)
    fa = [roc_auc_score(y[f == k], oo[f == k]) for k in range(5)]
    ro = rankdata(oo); mc = max(abs(np.corrcoef(ro, rankdata(Xo[:, j]))[0, 1]) for j in range(Xo.shape[1]))
    d, _, t1 = rx.add("E35_" + n, oo, tt)
    rx.S.BO.drop(columns=["own:E35_" + n], inplace=True); rx.S.BT.drop(columns=["own:E35_" + n], inplace=True)
    dc = 1e5 * (run(np.c_[Xc, rx.fr(oo)]) - base_c)
    print(f"X {n}: alone {np.mean(fa):.6f} {np.round(fa,5).tolist()} | max spearman pool {mc:.4f} | stack {d.mean():+.2f} ({(d>0).sum()}/5) {np.round(d,2).tolist()} | cluster {dc.mean():+.2f} ({(dc>0).sum()}/5)", flush=True)
# transfer: sd of rank-logit OOF vs test (per-fold test spread)
k0 = [k for k in P.keys() if "allpair_lr" in k]
print("X per-fold test keys for allpair_lr:", k0[:5])
print(f"X runtime {(time.time()-t0)/60:.1f} min")
