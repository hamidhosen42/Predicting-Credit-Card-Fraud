"""Direction B (2026-11-24): change the stacker itself, keep the F14N recipe around it (3-way blend + zones).
E07 pairwise: linear ranking model on member logit-ranks, logistic loss on (pos - neg) differences sampled from the training
     folds only (uniform pairs, and 'hard' pairs: negatives drawn from the top of the training-fold LR stack score).
E06 PCA: LR on k principal components of the members (PCA fitted on training folds only), k = 8/16/32/64.
E05 gating: LR on [members, 16 PCA comps x 3 risk-region indicators]; regions from training-fold quantiles of the LR stack score."""
import sys, numpy as np, rx
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
y, f, S = rx.y, rx.f, rx.S
Xo, Xt = S.X(rx.POOL); b = rx.base(); r0 = b["r"]["oof"]
print(f"members {Xo.shape[1]}; F14N {b['folds'].mean():.6f}", flush=True)
def evaluate(tag, so):
    o, _ = rx.final(so); rx.rep(tag, 1e5 * (rx.fa(o) - b["folds"]))
def lr_fit(A, yy, C): return LogisticRegression(C=C, solver="newton-cholesky", max_iter=200, tol=1e-8).fit(A, yy)
inner = {}                      # training-fold LR stack scores (inner refit) for hard pairs / regions
def inner_score(k):
    if k not in inner:
        a = f != k; m = lr_fit(Xo[a], y[a], 0.005); inner[k] = (m.decision_function(Xo[a]), m.decision_function(Xo[f == k]))
    return inner[k]
which = sys.argv[1:] or ["e07", "e06", "e05"]
if "e07" in which:
    for mode, npairs, C in (("uniform", 400000, 0.01), ("hard", 400000, 0.01), ("hard", 400000, 0.1)):
        so = np.zeros(len(y))
        for k in range(5):
            a = np.where(f != k)[0]; pos, neg = a[y[a] == 1], a[y[a] == 0]; rng = np.random.default_rng(k)
            if mode == "hard":
                s = inner_score(k)[0]; sn = s[y[a] == 0]; top = neg[sn >= np.quantile(sn, 0.9)]
                nn = np.r_[rng.choice(top, npairs // 2), rng.choice(neg, npairs // 2)]
            else: nn = rng.choice(neg, npairs)
            pp = rng.choice(pos, npairs); D = Xo[pp] - Xo[nn]; sg = rng.integers(0, 2, npairs) * 2 - 1
            m = LogisticRegression(C=C, fit_intercept=False, solver="lbfgs", max_iter=500).fit(D * sg[:, None], (sg > 0).astype(int))
            so[f == k] = Xo[f == k] @ m.coef_[0]
        evaluate(f"E07 pairwise {mode} C={C}", so)
if "e06" in which:
    for kc in (8, 16, 32, 64):
        so = np.zeros(len(y))
        for k in range(5):
            a = f != k; p = PCA(kc, random_state=0).fit(Xo[a][::4]); m = lr_fit(p.transform(Xo[a]), y[a], 1.0); so[f == k] = m.decision_function(p.transform(Xo[f == k]))
        evaluate(f"E06 PCA k={kc}", so)
if "e05" in which:
    for C in (0.005, 0.0005):
        so = np.zeros(len(y))
        for k in range(5):
            a = f != k; sa, sb = inner_score(k); q = np.quantile(sa, [0.90, 0.99])
            reg = lambda s: np.column_stack([(s >= q[0]) & (s < q[1]), s >= q[1]]).astype(np.float32)
            p = PCA(16, random_state=0).fit(Xo[a][::4]); Pa, Pb = p.transform(Xo[a]), p.transform(Xo[f == k]); Ra, Rb = reg(sa), reg(sb)
            Aa = np.column_stack([Xo[a], Ra, (Pa[:, :, None] * Ra[:, None, :]).reshape(len(Pa), -1)])
            Ab = np.column_stack([Xo[f == k], Rb, (Pb[:, :, None] * Rb[:, None, :]).reshape(len(Pb), -1)])
            so[f == k] = lr_fit(Aa, y[a], C).decision_function(Ab)
        evaluate(f"E05 gating 3 regions C={C}", so)
