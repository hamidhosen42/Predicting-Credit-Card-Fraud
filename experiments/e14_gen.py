"""E14/E16: class-conditional generative scores, nested per fold. log p1(x) - log p0(x).
(a) Gaussian copula-QDA on rank-gauss numerics (Ledoit-Wolf), (b) + categorical/bool NB, (c) per-class GMM K=4/8 on numerics."""
import warnings, numpy as np, pandas as pd, rx
from scipy.special import ndtri
from scipy.stats import rankdata, multivariate_normal
from sklearn.covariance import LedoitWolf
from sklearn.mixture import GaussianMixture
from sklearn.metrics import roc_auc_score
from common import load, CAT, NUM, BOOL
warnings.filterwarnings("ignore")
tr, te = load(); y, f = rx.y, rx.f; ntr = len(tr)
A = pd.concat([tr[NUM + CAT + BOOL], te[NUM + CAT + BOOL]], ignore_index=True)
G = np.column_stack([ndtri(rankdata(A[c].values) / (len(A) + 1)) for c in NUM])
D = A[CAT + BOOL].astype(str).values
def nb(trm, q):
    s = np.zeros(q.sum())
    for j in range(D.shape[1]):
        v = pd.Series(D[trm, j]); t = pd.crosstab(v, y[trm[:ntr]] if False else yy[trm]) + 1
        lr = np.log(t[1] / t[1].sum()) - np.log(t[0] / t[0].sum()); s += pd.Series(D[q, j]).map(lr).fillna(0).values
    return s
yy = np.r_[y, np.full(len(te), -1)]
def qda(trm, q):
    out = 0
    for c, sg in ((1, 1), (0, -1)):
        X = G[trm & (yy == c)]; lw = LedoitWolf().fit(X)
        out = out + sg * multivariate_normal(lw.location_, lw.covariance_, allow_singular=True).logpdf(G[q])
    return out
def gmm(trm, q, K):
    out = 0
    for c, sg in ((1, 1), (0, -1)):
        X = G[trm & (yy == c)]
        if len(X) > 200000: X = X[np.random.default_rng(0).choice(len(X), 200000, replace=False)]
        out = out + sg * GaussianMixture(K, covariance_type="full", reg_covar=1e-3, random_state=0, max_iter=200).fit(X).score_samples(G[q])
    return out
M = {"qda": qda, "qda_nb": lambda a, b: qda(a, b) + nb(a, b), "gmm4": lambda a, b: gmm(a, b, 4), "gmm8": lambda a, b: gmm(a, b, 8)}
rx.base()
for n, fn in M.items():
    oo = np.zeros(ntr)
    for k in range(5):
        trm = np.r_[f != k, np.zeros(len(te), bool)]; q = np.r_[f == k, np.zeros(len(te), bool)]; oo[f == k] = fn(trm, q)
    trm = np.r_[np.ones(ntr, bool), np.zeros(len(te), bool)]; tt = fn(trm, ~trm)
    print(f"X {n}: alone AUC {roc_auc_score(y, oo):.5f}", flush=True)
    np.save(f"../research/E14_{n}_oof.npy", oo); np.save(f"../research/E14_{n}_test.npy", tt)
    d, _, _ = rx.add("E14_" + n, oo, tt); print(f"X   +{n} {d.mean():+.2f} ({(d>0).sum()}/5) {np.round(d,2).tolist()}", flush=True)
    rx.S.BO.drop(columns=["own:E14_" + n], inplace=True); rx.S.BT.drop(columns=["own:E14_" + n], inplace=True)
