"""TabICL (Kaggle T4, 20k context, 1 estimator) inside F14N + cluster gate."""
import sys, numpy as np, pandas as pd, rx
from scipy.stats import rankdata
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
y, f, S = rx.y, rx.f, rx.S; D = sys.argv[1]; tag = sys.argv[2]
tr_id = pd.read_csv("../data/train.csv", usecols=["id"]).id.values
O = pd.read_csv(D + "/oof.csv").set_index("id").loc[tr_id]; assert (O.fold.values == f).all()
oo = O.score.values.astype(np.float64); tt = pd.read_csv(D + "/test.csv").set_index("id").loc[S.ids_test, "score"].values.astype(np.float64)
assert np.isfinite(oo).all() and np.isfinite(tt).all()
Xo, Xt = S.X(rx.POOL); b = rx.base(); ro = rankdata(oo)
cs = np.array([np.corrcoef(ro, rankdata(Xo[:, j]))[0, 1] for j in range(Xo.shape[1])]); j = cs.argmax()
print(f"X {tag}: alone {roc_auc_score(y, oo):.6f} folds {[round(roc_auc_score(y[f==k], oo[f==k]),5) for k in range(5)]} | max spearman {cs[j]:.4f} ({rx.POOL[j]})")
d, o1, t1 = rx.add(tag, oo, tt); print(f"X stack {d.mean():+.2f} ({(d>0).sum()}/5) {np.round(d,2).tolist()}", flush=True)
lab = fcluster(linkage(squareform(1 - np.corrcoef(Xo.T), checks=False), "average"), 0.005, "distance")
Xc = np.column_stack([Xo[:, lab == c].mean(1) for c in range(1, lab.max() + 1)])
def run(X):
    s = np.zeros(len(y))
    for k in range(5): s[f == k] = LogisticRegression(C=0.005, solver="newton-cholesky", max_iter=300).fit(X[f != k], y[f != k]).decision_function(X[f == k])
    return rx.fa(rx.final(s)[0])
dc = 1e5 * (run(np.c_[Xc, rx.fr(oo)]) - run(Xc)); print(f"X cluster {dc.mean():+.2f} ({(dc>0).sum()}/5) {np.round(dc,2).tolist()}")
np.save(f"../research/{tag}_final_oof.npy", o1); np.save(f"../research/{tag}_final_test.npy", t1)
