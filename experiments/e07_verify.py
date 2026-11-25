"""E07 verification: stack-alone AUC, seeds, C, hard quantile, pair count, and a hardness source that is not a fitted model
(mean member logit-rank), to rule out leakage through the inner LR."""
import sys, time, warnings, numpy as np, rx
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
y, f, S = rx.y, rx.f, rx.S
Xo, Xt = S.X(rx.POOL); b = rx.base(); r0 = b["r"]["oof"]
lr_alone = rx.fa(r0); print(f"LR stack alone fold-mean {lr_alone.mean():.6f}; F14N {b['folds'].mean():.6f}", flush=True)
def lr_fit(A, yy, C): return LogisticRegression(C=C, solver="newton-cholesky", max_iter=200, tol=1e-8).fit(A, yy)
inner = {}
def hard_src(k, src):
    a = f != k
    if src == "meanrank": return Xo[a].mean(1)
    if k not in inner: inner[k] = lr_fit(Xo[a], y[a], 0.005).decision_function(Xo[a])
    return inner[k]
def pairwise(seed=0, C=0.1, q=0.9, npairs=400000, hard_share=0.5, src="lr", iters=2000):
    so = np.zeros(len(y)); W = []
    for k in range(5):
        a = np.where(f != k)[0]; pos, neg = a[y[a] == 1], a[y[a] == 0]; rng = np.random.default_rng(1000 * seed + k)
        sn = hard_src(k, src)[y[a] == 0]; top = neg[sn >= np.quantile(sn, q)]; nh = int(npairs * hard_share)
        nn = np.r_[rng.choice(top, nh), rng.choice(neg, npairs - nh)]; pp = rng.choice(pos, npairs)
        sg = rng.integers(0, 2, npairs) * 2 - 1; D = (Xo[pp] - Xo[nn]) * sg[:, None]
        m = LogisticRegression(C=C, fit_intercept=False, solver="lbfgs", max_iter=iters, tol=1e-7).fit(D, (sg > 0).astype(int))
        so[f == k] = Xo[f == k] @ m.coef_[0]; W.append(m.coef_[0])
    return so, np.array(W)
def show(tag, so):
    o, _ = rx.final(so); d = 1e5 * (rx.fa(o) - b["folds"]); da = 1e5 * (rx.fa(so) - lr_alone)
    print(f"  {tag:44s} final {d.mean():+7.2f} ({(d > 0).sum()}/5) {np.round(d, 1).tolist()} | stack alone vs LR {da.mean():+7.2f} ({(da > 0).sum()}/5)", flush=True)
t = time.time(); so, W = pairwise(); show("ref: C=0.1 q=0.9 400k seed0", so); print(f"   ({time.time() - t:.0f}s)", flush=True)
for s in (1, 2): show(f"seed {s}", pairwise(seed=s)[0])
for C in (1.0, 10.0): show(f"C={C}", pairwise(C=C)[0])
for q in (0.8, 0.97): show(f"hard quantile {q}", pairwise(q=q)[0])
show("hard share 1.0", pairwise(hard_share=1.0)[0])
show("hardness from mean member rank (no model)", pairwise(src="meanrank")[0])
show("800k pairs", pairwise(npairs=800000)[0])
