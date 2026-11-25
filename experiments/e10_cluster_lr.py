"""E10a: does F14N's own LR stack depend on near-duplicate differences? Refit LR C=0.005 on 143 corr-cluster averages."""
import warnings, numpy as np, rx
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
y, f, S = rx.y, rx.f, rx.S
Xo0, Xt0 = S.X(rx.POOL); b = rx.base()
for thr in (0.005, 0.02):
    lab = fcluster(linkage(squareform(1 - np.corrcoef(Xo0.T), checks=False), "average"), thr, "distance"); K = lab.max()
    Xo = np.column_stack([Xo0[:, lab == c].mean(1) for c in range(1, K + 1)]); Xt = np.column_stack([Xt0[:, lab == c].mean(1) for c in range(1, K + 1)])
    so = np.zeros(len(y))
    for k in range(5):
        so[f == k] = LogisticRegression(C=0.005, solver="newton-cholesky", max_iter=300).fit(Xo[f != k], y[f != k]).decision_function(Xo[f == k])
    st = LogisticRegression(C=0.005, solver="newton-cholesky", max_iter=300).fit(Xo, y).decision_function(Xt)
    o, t = rx.final(so, st); d = 1e5 * (rx.fa(o) - b["folds"])
    print(f"E10a LR on {K} clusters: {d.mean():+.2f} ({(d>0).sum()}/5) {np.round(d,1).tolist()} testcorr {np.corrcoef(t, b['test'])[0,1]:.5f}", flush=True)
