"""E07 at C=0.1 (smaller weights) with test, + E10 paired stratified bootstrap of F15P (C=1) / F15Pc (C=0.1) vs F14N."""
import warnings, numpy as np, pandas as pd, rx
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
y, f, S = rx.y, rx.f, rx.S
Xo, Xt = S.X(rx.POOL); b = rx.base()
def pw_fit(idx, seed, C):
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]; rng = np.random.default_rng(seed)
    s = LogisticRegression(C=0.005, solver="newton-cholesky", max_iter=200, tol=1e-8).fit(Xo[idx], y[idx]).decision_function(Xo[neg])
    top = neg[s >= np.quantile(s, 0.9)]; n = 400000
    nn = np.r_[rng.choice(top, n // 2), rng.choice(neg, n // 2)]; pp = rng.choice(pos, n); sg = rng.integers(0, 2, n) * 2 - 1
    return LogisticRegression(C=C, fit_intercept=False, solver="lbfgs", max_iter=2000, tol=1e-7).fit((Xo[pp] - Xo[nn]) * sg[:, None], (sg > 0).astype(int)).coef_[0]
so = np.zeros(len(y))
for k in range(5): so[f == k] = Xo[f == k] @ pw_fit(np.where(f != k)[0], k, 0.1)
w = pw_fit(np.arange(len(y)), 99, 0.1); st = Xt @ w
np.save("../research/E07c01_pw_stack_oof.npy", so); np.save("../research/E07c01_pw_stack_test.npy", st)
o, t = rx.final(so, st); d = 1e5 * (rx.fa(o) - b["folds"])
print(f"F15Pc (C=0.1): {rx.fa(o).mean():.6f} {d.mean():+.2f} ({(d > 0).sum()}/5) {np.round(d, 1).tolist()} weight L1 {np.abs(w).sum():.1f}", flush=True)
pd.DataFrame({"id": S.ids_test, "is_fraud": (rankdata(t) - 0.5) / len(t)}).to_csv("../submissions/files/F15Pc_pairwise_stack_C01.csv", index=False)
np.save("../research/E07c01_final_oof.npy", o)
o1 = np.load("../research/E07_final_oof.npy"); base = b["oof"]; rng = np.random.default_rng(7)
for nm, cand in (("F15P C=1", o1), ("F15Pc C=0.1", o)):
    ds = []
    for _ in range(200):
        dd = 0
        for k in range(5):
            m = np.where(f == k)[0]; p, n_ = m[y[m] == 1], m[y[m] == 0]
            idx = np.r_[rng.choice(p, len(p)), rng.choice(n_, len(n_))]
            dd += roc_auc_score(y[idx], cand[idx]) - roc_auc_score(y[idx], base[idx])
        ds.append(1e5 * dd / 5)
    ds = np.array(ds); print(f"bootstrap {nm}: mean {ds.mean():+.2f} pts, 95% CI [{np.quantile(ds, .025):+.2f}, {np.quantile(ds, .975):+.2f}], P(better) {np.mean(ds > 0):.3f}", flush=True)
# simulated 20% public / 80% private split of each fold: how often does the candidate win on an 80% subset
wins = []
for _ in range(200):
    w8 = 0
    for k in range(5):
        m = np.where(f == k)[0]; sub = rng.random(len(m)) < 0.8; mm = m[sub]
        w8 += roc_auc_score(y[mm], o[mm]) - roc_auc_score(y[mm], base[mm])
    wins.append(w8 > 0)
print(f"F15Pc wins on simulated 80% private subsets: {np.mean(wins):.3f}", flush=True)
