"""Nested-CV stacker v2 over bank2 members (+ own OOF in experiments/oof).

Features: logit rank per member, L(v) = logit((rank(v) - 0.5) / n), computed separately on OOF rows and on test rows.
Outer CV: the frozen 5 folds. For each fold k the stacker is fit on the other 4 folds and scores fold k, so the
reported AUC is an honest estimate given honest members. The test prediction refits on all OOF rows.

Methods
  lr    : L2 logistic regression (newton-cholesky), parameter C
  nnlr  : logistic regression with non-negative member weights (L-BFGS-B), L2 penalty lam (per-row scale)
  mean  : equal-weight mean of logit ranks
"""
import os, sys, json, time, re
import numpy as np, pandas as pd
from scipy.special import logit, expit
from scipy.stats import rankdata
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, T, folds, log, OOF_DIR

y = pd.read_csv(os.path.join(ROOT, "data", "train.csv"), usecols=[T])[T].values.astype(int)
f = folds(y)
ids_test = pd.read_csv(os.path.join(ROOT, "data", "sample_submission.csv"), usecols=["id"]).id.values
EXP = os.path.join(ROOT, "experiments")
SUB = os.path.join(ROOT, "submissions", "files")
SOOF = os.path.join(EXP, "stack_oof")
os.makedirs(SUB, exist_ok=True); os.makedirs(SOOF, exist_ok=True)

BO = pd.read_parquet(os.path.join(EXP, "bank2_oof.parquet"))
BT = pd.read_parquet(os.path.join(EXP, "bank2_test.parquet"))
CAT = pd.read_csv(os.path.join(EXP, "bank2_catalog.csv")).set_index("member")
for fn in sorted(os.listdir(OOF_DIR)):
    if fn.endswith("_oof.npy") and os.path.exists(os.path.join(OOF_DIR, fn[:-8] + "_test.npy")):
        e = fn[:-8]
        BO["own:" + e] = np.load(os.path.join(OOF_DIR, fn)).astype(np.float64)  # float32 merges near-ties (E7 AUC 0.7722 -> 0.7702)
        BT["own:" + e] = np.load(os.path.join(OOF_DIR, e + "_test.npy")).astype(np.float64)

L = lambda v: logit((rankdata(v) - 0.5) / len(v))
_c = {}


def X(cols):
    for c in cols:
        if c not in _c:
            _c[c] = (L(BO[c].values).astype(np.float32), L(BT[c].values).astype(np.float32))
    return np.column_stack([_c[c][0] for c in cols]), np.column_stack([_c[c][1] for c in cols])


def flagged(c):
    if c.startswith("own:"):
        return ""
    return str(CAT.loc[c, "flags"]) if c in CAT.index and isinstance(CAT.loc[c, "flags"], str) else ""


def clean_members(allow_stacks=False, min_auc=0.0, exclude=()):
    out = []
    for c in BO.columns:
        fl = flagged(c)
        if "test_oof_mismatch" in fl or "auc_out_of_range" in fl or "corr_shift" in fl:
            continue
        if ("stack" in fl) and not allow_stacks:
            continue
        if any(re.search(p, c) for p in exclude):
            continue
        if roc_auc_score(y, BO[c].values) < min_auc:
            continue
        out.append(c)
    return out


def fit_lr(Xa, ya, C):
    m = LogisticRegression(C=C, solver="newton-cholesky", max_iter=200, tol=1e-8)
    m.fit(Xa, ya)
    return m.coef_[0].astype(np.float64), float(m.intercept_[0])


def fit_nnlr(Xa, ya, lam):
    n, p = Xa.shape
    Xd = Xa.astype(np.float64)
    s = 2 * ya - 1.0

    def fg(wb):
        w, b = wb[:p], wb[p]
        z = Xd @ w + b
        m = -s * z
        lo = np.logaddexp(0, m)
        g = -s * expit(m)
        fval = lo.sum() / n + 0.5 * lam * (w @ w)
        gw = Xd.T @ g / n + lam * w
        return fval, np.r_[gw, g.sum() / n]

    x0 = np.r_[np.full(p, 1.0 / p), logit(ya.mean())]
    r = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * p + [(None, None)],
                 options=dict(maxiter=3000, ftol=1e-12, gtol=1e-9))
    return r.x[:p], r.x[p]


def fit(method, Xa, ya, **kw):
    if method == "lr":
        return fit_lr(Xa, ya, kw.get("C", 0.01))
    if method == "nnlr":
        return fit_nnlr(Xa, ya, kw.get("lam", 1e-5))
    if method == "mean":
        return np.ones(Xa.shape[1]) / Xa.shape[1], 0.0
    raise ValueError(method)


def run(exp_id, members, method="lr", hyp="", parent="", save=True, quiet=False, **kw):
    t0 = time.time()
    Xo, Xt = X(members)
    oof = np.zeros(len(y)); W = []
    for k in range(5):
        a, b = f != k, f == k
        w, b0 = fit(method, Xo[a], y[a], **kw)
        oof[b] = Xo[b] @ w + b0
        W.append(w)
    fa = [roc_auc_score(y[f == k], oof[f == k]) for k in range(5)]
    sc_raw = roc_auc_score(y, oof)
    oofr = np.zeros(len(y))                            # per-fold rank (the public convention for pooled nested AUC)
    for k in range(5):
        oofr[f == k] = (rankdata(oof[f == k]) - 0.5) / (f == k).sum()
    sc = roc_auc_score(y, oofr)
    w, b0 = fit(method, Xo, y, **kw)
    tp = Xt @ w + b0
    ws = float(np.mean([np.corrcoef(W[i], W[j])[0, 1] for i in range(5) for j in range(i + 1, 5)])) if len(members) > 1 else 1.0
    nz, neg = int((np.abs(w) > 1e-6).sum()), int((w < -1e-6).sum())
    if save:
        pd.DataFrame({"id": ids_test, "is_fraud": (rankdata(tp) - 0.5) / len(tp)}).to_csv(os.path.join(SUB, f"{exp_id}.csv"), index=False)
        np.save(os.path.join(SOOF, f"{exp_id}.npy"), oof)
        np.save(os.path.join(SOOF, f"{exp_id}_test.npy"), tp)
        pd.Series(w, index=members).to_csv(os.path.join(SOOF, f"{exp_id}_weights.csv"))
        log(dict(experiment_id=exp_id, parent_id=parent, hypothesis=hyp, change=f"stack2 {method} {json.dumps(kw)}",
                 dataset="bank2 public OOF banks (+own)", features=f"{len(members)} members: " + ";".join(members)[:1500],
                 preprocessing="logit-rank per member (OOF and test ranked separately)", model=f"stack2-{method}",
                 hyperparameters=json.dumps(kw), seed="-", folds="5 (frozen, seed 42)",
                 validation="nested: stacker fit on 4 folds, scored on 5th", cv_score=f"{sc:.6f}",
                 cv_std=f"fold_sd={np.std(fa):.5f}; raw_pooled={sc_raw:.6f}; mean_fold={np.mean(fa):.6f}", public_lb="NOT SUBMITTED", runtime=f"{time.time() - t0:.0f}s",
                 leakage_risk="low (flagged/stacked members excluded unless stated)",
                 overfit_risk=f"nonzero={nz}, neg={neg}, weight_stab={ws:.2f}", result=f"folds {np.round(fa, 5).tolist()}"))
    if not quiet:
        print(f"[{exp_id}] CV={sc:.6f} raw={sc_raw:.6f} meanfold={np.mean(fa):.6f} folds={np.round(fa, 5).tolist()} m={len(members)} nz={nz} neg={neg} "
              f"wstab={ws:.2f} ({time.time() - t0:.0f}s)", flush=True)
    return dict(cv=sc, cv_raw=sc_raw, folds=fa, oof=oof, test=tp, w=pd.Series(w, index=members), b=b0)
