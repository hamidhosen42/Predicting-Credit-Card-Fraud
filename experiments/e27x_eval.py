"""E27x: GPT density GRU (exact numeric values, Colab T4) inside F14N stack + cluster gate; writes submission CSV."""
import json, numpy as np, pandas as pd, rx
from scipy.stats import rankdata
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
y, f, S = rx.y, rx.f, rx.S; D = "../incoming/density_gru_out/"
cfg = json.load(open(D + "config.json")); print("X fold sha", cfg["fold_sha256"][:16])
tr_id = pd.read_csv("../data/train.csv", usecols=["id"]).id.values
o = pd.read_csv(D + "oof.csv"); assert o.id.is_unique and len(o) == len(tr_id)
assert (o.set_index("id").loc[tr_id, "fold"].values == f).all(), "fold mismatch"
oo = o.set_index("id").loc[tr_id, "score"].values.astype(np.float64)
tt = pd.read_csv(D + "test.csv").set_index("id").loc[S.ids_test, "score"].values.astype(np.float64)
assert np.isfinite(oo).all() and np.isfinite(tt).all()
print(f"X alone AUC {roc_auc_score(y, oo):.5f}; folds {[round(roc_auc_score(y[f==k], oo[f==k]),5) for k in range(5)]}")
Xo, Xt = S.X(rx.POOL); lo = rx.L(oo)
print(f"X max corr to pool {max(np.corrcoef(lo, Xo[:, j])[0,1] for j in range(Xo.shape[1])):.4f}; corr lmA {np.corrcoef(lo, rx.L(np.load('oof/LM_lmA_oof.npy')))[0,1]:.4f}")
b = rx.base()
d, o1, t1 = rx.add("E27x_density_gru", oo, tt); print(f"X stack +E27x {d.mean():+.2f} ({(d>0).sum()}/5) {np.round(d,2).tolist()}", flush=True)
np.save("../research/E27x_final_oof.npy", o1); np.save("../research/E27x_final_test.npy", t1)
pd.DataFrame({"id": S.ids_test, "is_fraud": (rankdata(t1) - 0.5) / len(t1)}).to_csv("../submissions/files/F16D_density_gru_stack.csv", index=False)
# cluster gate: LR on 143 clusters with vs without new member
lab = fcluster(linkage(squareform(1 - np.corrcoef(Xo.T), checks=False), "average"), 0.005, "distance")
Xc = np.column_stack([Xo[:, lab == c].mean(1) for c in range(1, lab.max() + 1)])
def run(X):
    s = np.zeros(len(y))
    for k in range(5): s[f == k] = LogisticRegression(C=0.005, solver="newton-cholesky", max_iter=300).fit(X[f != k], y[f != k]).decision_function(X[f == k])
    return rx.fa(rx.final(s)[0])
dc = 1e5 * (run(np.c_[Xc, rx.fr(oo)]) - run(Xc)); print(f"X cluster gate {dc.mean():+.2f} ({(dc>0).sum()}/5) {np.round(dc,2).tolist()}")
