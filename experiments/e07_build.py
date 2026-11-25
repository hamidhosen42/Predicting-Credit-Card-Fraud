"""E07 build: pairwise hard-negative stack (C=1, q=0.9, 400k pairs, hard share 0.5), OOF on frozen folds + test from a fit on
all training rows. Then (a) the F14N recipe with it, (b) nested 2nd-level weights over [LR stack, PW stack, wideLM, 18_wide],
(c) where the gain sits (AUC of pairs by rank region of the F14N score)."""
import warnings, numpy as np, pandas as pd, rx
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
y, f, S = rx.y, rx.f, rx.S
Xo, Xt = S.X(rx.POOL); b = rx.base(); r0, t0 = b["r"]["oof"], b["r"]["test"]
def pw_fit(idx, seed):
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]; rng = np.random.default_rng(seed)
    s = LogisticRegression(C=0.005, solver="newton-cholesky", max_iter=200, tol=1e-8).fit(Xo[idx], y[idx]).decision_function(Xo[neg])
    top = neg[s >= np.quantile(s, 0.9)]; n = 400000
    nn = np.r_[rng.choice(top, n // 2), rng.choice(neg, n // 2)]; pp = rng.choice(pos, n); sg = rng.integers(0, 2, n) * 2 - 1
    return LogisticRegression(C=1.0, fit_intercept=False, solver="lbfgs", max_iter=2000, tol=1e-7).fit((Xo[pp] - Xo[nn]) * sg[:, None], (sg > 0).astype(int)).coef_[0]
so = np.zeros(len(y))
for k in range(5): so[f == k] = Xo[f == k] @ pw_fit(np.where(f != k)[0], k)
st = Xt @ pw_fit(np.arange(len(y)), 99)
np.save("../research/E07_pw_stack_oof.npy", so); np.save("../research/E07_pw_stack_test.npy", st)
o, t = rx.final(so); d = 1e5 * (rx.fa(o) - b["folds"]); print(f"(a) F14N recipe with PW stack: {rx.fa(o).mean():.6f} {d.mean():+.2f} ({(d > 0).sum()}/5) {np.round(d, 1).tolist()}", flush=True)
np.save("../research/E07_final_oof.npy", o); np.save("../research/E07_final_test.npy", t)
fr = rx.fr; A = np.column_stack([fr(r0), fr(so), rx.W_o, rx.D_o])
for nm, cols in (("LR+W+D", [0, 2, 3]), ("PW+W+D", [1, 2, 3]), ("LR+PW+W+D", [0, 1, 2, 3])):
    oo = np.zeros(len(y)); ws = []
    for k in range(5):
        a = f != k; m = LogisticRegression(C=1.0, max_iter=500).fit(A[a][:, cols], y[a]); oo[f == k] = m.decision_function(A[f == k][:, cols]); ws.append(m.coef_[0])
    oo = fr(oo - 20 * rx.z); dd = 1e5 * (rx.fa(oo) - b["folds"])
    print(f"(b) nested weights {nm:10s} {dd.mean():+7.2f} ({(dd > 0).sum()}/5) {np.round(dd, 1).tolist()} w {np.round(np.mean(ws, 0), 3).tolist()}", flush=True)
print("(c) corr of fold-ranked comps:", np.round(np.corrcoef(A.T), 4).tolist())
# gain by region: AUC restricted to positives vs negatives in F14N-score deciles
base = b["oof"]
for lo, hi in ((0, .5), (.5, .9), (.9, .99), (.99, 1)):
    tot = 0
    for k in range(5):
        m = f == k; q = np.quantile(base[m], [lo, hi]); neg = m & (y == 0) & (base >= q[0]) & (base <= q[1]); pos = m & (y == 1)
        sel = neg | pos; tot += roc_auc_score(y[sel], o[sel]) - roc_auc_score(y[sel], base[sel])
    print(f"(c) negatives in F14N quantile {lo}-{hi}: AUC(all pos vs these neg) change {1e5 * tot / 5:+.2f} pts", flush=True)
