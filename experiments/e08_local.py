"""E08: local re-ranking inside the top-q region of F14N, using cluster-averaged member features (transfer gate built in)."""
import warnings, numpy as np, rx
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
y, f, S = rx.y, rx.f, rx.S
Xo0, Xt0 = S.X(rx.POOL); b = rx.base(); F, Ft = b["oof"], b["test"]
lab = fcluster(linkage(squareform(1 - np.corrcoef(Xo0.T), checks=False), "average"), 0.005, "distance"); K = lab.max()
Xo = np.column_stack([Xo0[:, lab == c].mean(1) for c in range(1, K + 1)]); Xt = np.column_stack([Xt0[:, lab == c].mean(1) for c in range(1, K + 1)])
def top(v, q): return v >= np.quantile(v, 1 - q)
for q in (0.05, 0.1, 0.2):
    for C in (0.001, 0.01):
        loc = np.zeros(len(y)); 
        for k in range(5):
            tr = (f != k) & top(np.where(f != k, F, -np.inf), q * 0.8 / 0.8) if False else None
            trm = np.zeros(len(y), bool)
            for j in range(5):
                if j != k: m = f == j; trm[np.where(m)[0][top(F[m], q)]] = True
            md = LogisticRegression(C=C, solver="newton-cholesky", max_iter=300).fit(np.c_[Xo[trm], F[trm]], y[trm])
            m = f == k; loc[m] = md.decision_function(np.c_[Xo[m], F[m]])
        res = {}
        for lam in (0.25, 0.5, 1.0):
            o = F.copy()
            for k in range(5):
                m = np.where(f == k)[0]; tm = m[top(F[m], q)]
                s = (loc[tm] - loc[tm].mean()) / loc[tm].std(); g = (F[tm] - F[tm].mean()) / F[tm].std()
                o[tm] = 1e3 + g + lam * s
            d = 1e5 * (rx.fa(o) - b["folds"]); res[lam] = d
            print(f"E08 q={q} C={C} lam={lam}: {d.mean():+7.2f} ({(d>0).sum()}/5) {np.round(d,1).tolist()}", flush=True)
