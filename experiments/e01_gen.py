"""E01 (2026-11-24): generative class-conditional models -> log-likelihood ratio members.
NB_b: naive Bayes on per-column codes (continuous -> b quantile bins). TAN_b: tree-augmented NB, each feature gets one parent
chosen by conditional mutual information I(Xi;Xj|Y) on the training partition (Chow-Liu max spanning tree, class-conditional),
P(xi | xpa, y) smoothed hierarchically towards P(xi | y). All counts from training folds only; test uses all training rows."""
import sys, numpy as np, pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.metrics import roc_auc_score
from common import load
import stack2 as S
y, f = S.y, S.f
tr, te = load(); cols = [c for c in tr.columns if c not in ("id", "is_fraud")]
def codes(b):
    A, B, K = [], [], []
    for c in cols:
        s, t = tr[c], te[c]
        if str(s.dtype) == "category" or s.nunique() <= b:
            u = pd.Index(pd.concat([s.astype(str), t.astype(str)]).unique()); A.append(u.get_indexer(s.astype(str))); B.append(u.get_indexer(t.astype(str)))
        else:
            q = np.unique(np.quantile(s, np.linspace(0, 1, b + 1)[1:-1])); A.append(np.searchsorted(q, s, "right")); B.append(np.searchsorted(q, t, "right"))
        K.append(max(A[-1].max(), B[-1].max()) + 1)
    return np.column_stack(A).astype(np.int32), np.column_stack(B).astype(np.int32), np.array(K)
def nb_tables(X, yy, K, a=1.0):
    T = []
    for i in range(X.shape[1]):
        c1 = np.bincount(X[yy == 1, i], minlength=K[i]) + a; c0 = np.bincount(X[yy == 0, i], minlength=K[i]) + a
        T.append(np.log(c1 / c1.sum()) - np.log(c0 / c0.sum()))
    return T
def cmi(X, yy, K, i, j):
    tot = 0.0
    for c in (0, 1):
        m = yy == c; n = m.sum(); xi, xj = X[m, i], X[m, j]
        jt = np.bincount(xi * K[j] + xj, minlength=K[i] * K[j]).reshape(K[i], K[j]) / n
        pi, pj = jt.sum(1, keepdims=True), jt.sum(0, keepdims=True); nz = jt > 0
        tot += (n / len(yy)) * (jt[nz] * np.log(jt[nz] / (pi @ pj)[nz])).sum()
    return tot
def tan_fit(X, yy, K, a=1.0, m_back=20.0):
    p = X.shape[1]; M = np.zeros((p, p))
    for i in range(p):
        for j in range(i + 1, p): M[i, j] = M[j, i] = cmi(X, yy, K, i, j)
    T = minimum_spanning_tree(-M).toarray(); adj = (T != 0) | (T.T != 0)
    par = [-1] * p; seen = {0}; order = [0]
    while order:                                   # root at feature 0, BFS for parents
        u = order.pop(0)
        for v in np.where(adj[u])[0]:
            if v not in seen: par[v] = u; seen.add(v); order.append(v)
    nb = nb_tables(X, yy, K, a); tabs = []
    for i in range(p):
        if par[i] < 0: tabs.append(None); continue
        j = par[i]; lt = []
        for c in (0, 1):
            m = yy == c; ci = np.bincount(X[m, i], minlength=K[i]) + a; pi = ci / ci.sum()
            jt = np.bincount(X[m, j] * K[i] + X[m, i], minlength=K[i] * K[j]).reshape(K[j], K[i])
            lt.append(np.log((jt + m_back * pi) / (jt.sum(1, keepdims=True) + m_back)))
        tabs.append(lt[1] - lt[0])
    return par, nb, tabs
def nb_score(X, T): return sum(T[i][X[:, i]] for i in range(X.shape[1]))
def tan_score(X, model):
    par, nb, tabs = model
    return sum(nb[i][X[:, i]] if par[i] < 0 else tabs[i][X[:, par[i]], X[:, i]] for i in range(X.shape[1]))
out = {}
for b in (32, 128):
    Xa, Xt, K = codes(b)
    for kind in ("NB", "TAN"):
        oof = np.zeros(len(y))
        for k in range(5):
            a = f != k
            if kind == "NB": oof[f == k] = nb_score(Xa[f == k], nb_tables(Xa[a], y[a], K))
            else: oof[f == k] = tan_score(Xa[f == k], tan_fit(Xa[a], y[a], K))
        test = nb_score(Xt, nb_tables(Xa, y, K)) if kind == "NB" else tan_score(Xt, tan_fit(Xa, y, K))
        nm = f"E01_{kind}{b}"; out[nm] = (oof, test)
        print(f"{nm}: OOF AUC {roc_auc_score(y, oof):.5f} folds {[round(roc_auc_score(y[f == k], oof[f == k]), 5) for k in range(5)]}", flush=True)
        np.save(f"../research/{nm}_oof.npy", oof); np.save(f"../research/{nm}_test.npy", test)
