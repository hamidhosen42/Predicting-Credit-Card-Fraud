"""E07b: pairwise stack on cluster-averaged members (kills seed-vs-bag difference exploitation). Tests the transfer-failure hypothesis."""
import warnings, numpy as np, rx
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
y, f, S = rx.y, rx.f, rx.S
Xo0, Xt0 = S.X(rx.POOL); b = rx.base()
Cm = np.corrcoef(Xo0.T); D = squareform(1 - Cm, checks=False); Z = linkage(D, "average")
def pw_fit(Xo, idx, seed, C):
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]; rng = np.random.default_rng(seed)
    s = LogisticRegression(C=0.005, solver="newton-cholesky", max_iter=200, tol=1e-8).fit(Xo[idx], y[idx]).decision_function(Xo[neg])
    top = neg[s >= np.quantile(s, 0.9)]; n = 400000
    nn = np.r_[rng.choice(top, n // 2), rng.choice(neg, n // 2)]; pp = rng.choice(pos, n); sg = rng.integers(0, 2, n) * 2 - 1
    return LogisticRegression(C=C, fit_intercept=False, solver="lbfgs", max_iter=2000, tol=1e-7).fit((Xo[pp] - Xo[nn]) * sg[:, None], (sg > 0).astype(int)).coef_[0]
for thr in (0.005, 0.02):
    lab = fcluster(Z, thr, "distance"); K = lab.max()
    Xo = np.column_stack([Xo0[:, lab == c].mean(1) for c in range(1, K + 1)]); Xt = np.column_stack([Xt0[:, lab == c].mean(1) for c in range(1, K + 1)])
    so = np.zeros(len(y))
    for k in range(5): so[f == k] = Xo[f == k] @ pw_fit(Xo, np.where(f != k)[0], k, 0.1)
    w = pw_fit(Xo, np.arange(len(y)), 99, 0.1); st = Xt @ w
    o, t = rx.final(so, st); d = 1e5 * (rx.fa(o) - b["folds"])
    ct = np.corrcoef(t, b["test"])[0, 1]; co = np.corrcoef(o, b["oof"])[0, 1]
    print(f"E07b thr={thr} clusters={K}: {rx.fa(o).mean():.6f} {d.mean():+.2f} ({(d > 0).sum()}/5) {np.round(d, 1).tolist()} L1 {np.abs(w).sum():.1f} sd o/t {so.std():.3f}/{st.std():.3f} corrF14N oof {co:.5f} test {ct:.5f}", flush=True)
    np.save(f"../research/E07b_thr{thr}_oof.npy", o); np.save(f"../research/E07b_thr{thr}_test.npy", t)
