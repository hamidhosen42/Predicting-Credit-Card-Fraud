"""E32 (GPT plan): additive splines + predeclared tensor-product interactions (velocity x merchant_risk, amount x velocity), LR, nested folds."""
import warnings, time, numpy as np, pandas as pd, rx
from scipy.stats import rankdata
from sklearn.preprocessing import SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import load, CAT, NUM, BOOL
warnings.filterwarnings("ignore")
tr, te = load(); y, f = rx.y, rx.f; ntr = len(tr)
A = pd.concat([tr[NUM + CAT + BOOL], te[NUM + CAT + BOOL]], ignore_index=True)
Q = {c: rankdata(A[c].values) / (len(A) + 1) for c in NUM}          # label-free rank transform
sp = lambda c, k: SplineTransformer(n_knots=k, degree=3).fit_transform(Q[c][:, None])
B = {c: sp(c, 10) for c in NUM}
cat = pd.get_dummies(A[CAT].astype(str)).values.astype(np.float32); bo = A[BOOL].astype(float).values
add = np.column_stack([B[c] for c in NUM] + [cat, bo]).astype(np.float32)
def tens(a, b):
    sa, sb = sp(a, 6), sp(b, 6); return np.einsum("ni,nj->nij", sa, sb).reshape(len(sa), -1)
inter = np.column_stack([tens("velocity_score", "merchant_risk_score"), tens("amount_usd", "velocity_score")]).astype(np.float32)
mu, sd = None, None
rx.base()
for n, X in (("additive", add), ("tensor", np.column_stack([add, inter]))):
    t0 = time.time(); X = (X - X[:ntr].mean(0)) / (X[:ntr].std(0) + 1e-6); oo = np.zeros(ntr)
    for k in range(5):
        m = LogisticRegression(C=0.05, solver="newton-cholesky", max_iter=100).fit(X[:ntr][f != k], y[f != k]); oo[f == k] = m.decision_function(X[:ntr][f == k])
    tt = LogisticRegression(C=0.05, solver="newton-cholesky", max_iter=100).fit(X[:ntr], y).decision_function(X[ntr:])
    fa = [roc_auc_score(y[f == k], oo[f == k]) for k in range(5)]
    print(f"X {n}: cols {X.shape[1]} alone AUC {np.mean(fa):.5f} {np.round(fa,4).tolist()} {(time.time()-t0)/60:.1f} min", flush=True)
    np.save(f"../research/E32_{n}_oof.npy", oo); np.save(f"../research/E32_{n}_test.npy", tt)
    d, _, _ = rx.add("E32_" + n, oo, tt); print(f"X   +{n} {d.mean():+.2f} ({(d>0).sum()}/5) {np.round(d,2).tolist()}", flush=True)
    rx.S.BO.drop(columns=["own:E32_" + n], inplace=True); rx.S.BT.drop(columns=["own:E32_" + n], inplace=True)
