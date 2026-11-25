"""2026-11-23 H3b: F13Z + megayak mlp4 + busyaprime TabM (+ megayak mlp), nested LR on frozen folds; weight stability."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import new_oof_gain as G
y, f, base, R, fa, ref = G.y, G.f, G.base, G.R, G.fa, G.ref
def run(cols, C=1.0, show=True):
    o = np.zeros(len(y)); A = np.column_stack([base] + [R[c] for c in cols]); W = []
    for k in range(5):
        m = LogisticRegression(C=C, max_iter=300).fit(A[f != k], y[f != k]); o[f == k] = m.decision_function(A[f == k]); W.append(m.coef_[0] / m.coef_[0][0])
    d = 1e5 * (fa(o) - ref)
    if show: print(f"{'+'.join(c.split(':')[1] for c in cols):28s} C={C:<6} {d.mean():+6.2f} ({(d > 0).sum()}/5) {np.round(d, 1).tolist()}  rel.w {np.round(np.mean(W, 0)[1:], 3).tolist()} sd {np.round(np.std(W, 0)[1:], 3).tolist()}")
    return o
for cols in (["megayak:mlp4"], ["busya:tabm"], ["megayak:mlp4", "busya:tabm"], ["megayak:mlp4", "busya:tabm", "megayak:mlp"],
             ["megayak:mlp4", "busya:tabm", "busya:glm_ohk_g2_c001"]):
    run(cols)
run(["megayak:mlp4", "busya:tabm"], C=0.01)
# fixed simple blend (no fitting): F13Z + a*(mlp4) + b*(tabm) in logit-rank
for a, b in ((0.10, 0.05), (0.15, 0.10), (0.20, 0.10), (0.10, 0.10)):
    d = 1e5 * (fa(base + a * R["megayak:mlp4"] + b * R["busya:tabm"]) - ref)
    print(f"fixed a={a} b={b}: {d.mean():+.2f} ({(d > 0).sum()}/5) {np.round(d, 1).tolist()}")
