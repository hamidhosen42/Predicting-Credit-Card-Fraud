"""Nested-CV stacking over bank + own OOF members.
Stacker is fit on 4 frozen folds of OOF predictions and scored on the 5th (outer CV = honest estimate).
Final test prediction: stacker refit on all OOF rows, applied to test members.
Usage (as module): run(exp_id, members, method, **kw) -> dict
"""
import os, json, time
import numpy as np, pandas as pd
from scipy.stats import rankdata
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import ROOT, T, folds, log, OOF_DIR

y = pd.read_csv(os.path.join(ROOT, "data", "train.csv"), usecols=[T])[T].values.astype(int)
f = folds(y)
ids_test = pd.read_csv(os.path.join(ROOT, "data", "sample_submission.csv"), usecols=["id"]).id.values
BO = pd.read_parquet(os.path.join(ROOT, "experiments", "bank_oof.parquet"))
BT = pd.read_parquet(os.path.join(ROOT, "experiments", "bank_test.parquet"))
# own models
for fn in sorted(os.listdir(OOF_DIR)):
    if fn.endswith("_oof.npy"):
        e = fn[:-8]
        BO["own:" + e] = np.load(os.path.join(OOF_DIR, fn)); BT["own:" + e] = np.load(os.path.join(OOF_DIR, e + "_test.npy"))


FEAT_MODE = os.environ.get("FEAT_MODE", "ranklogit")


def lr_feat(v):
    """ranklogit: rank -> logit of rank (scale-free). rawlogit: logit of prob (keeps tail spacing), standardized."""
    if FEAT_MODE == "rawlogit":
        z = logit(np.clip(v, 1e-7, 1 - 1e-7)) if (v.min() >= 0 and v.max() <= 1) else np.asarray(v, float)
        return (z - z.mean()) / (z.std() + 1e-12)
    r = (rankdata(v) - 0.5) / len(v)
    return logit(r)


_cache = {}


def feats(cols):
    for c in cols:
        if c not in _cache:
            _cache[c] = (lr_feat(BO[c].values), lr_feat(BT[c].values))
    return np.column_stack([_cache[c][0] for c in cols]), np.column_stack([_cache[c][1] for c in cols])


def fold_scores(p):
    return [roc_auc_score(y[f == k], p[f == k]) for k in range(5)]


def fit_lr(X, yy, C, pos):
    m = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
    if pos:  # non-negative weights via simple projected refit: drop negative-coef members iteratively
        idx = list(range(X.shape[1]))
        for _ in range(50):
            m.fit(X[:, idx], yy)
            neg = [idx[i] for i, w in enumerate(m.coef_[0]) if w < 0]
            if not neg:
                break
            idx = [i for i in idx if i not in neg]
        w = np.zeros(X.shape[1]); w[idx] = m.coef_[0]
        return w, m.intercept_[0]
    m.fit(X, yy)
    return m.coef_[0], m.intercept_[0]


def hill(X, yy, iters=40, sub=150000):
    """Caruana greedy forward selection with replacement on AUC (selection on a fixed stratified subsample for speed)."""
    rs = np.random.default_rng(0); idx = rs.choice(len(yy), min(sub, len(yy)), replace=False)
    X, yy = X[idx], yy[idx]
    n = X.shape[1]; cnt = np.zeros(n); cur = np.zeros(len(yy)); best = -1
    for _ in range(iters):
        sc = [roc_auc_score(yy, cur + X[:, j]) for j in range(n)]
        j = int(np.argmax(sc))
        if sc[j] <= best + 1e-7:
            break
        best = sc[j]; cnt[j] += 1; cur += X[:, j]
    return cnt / max(cnt.sum(), 1)


def run(exp_id, members, method="lr", C=0.05, pos=False, parent="", hyp="", save=True):
    t0 = time.time()
    Xo, Xt = feats(members)
    oof = np.zeros(len(y)); W = []
    for k in range(5):
        a, b = f != k, f == k
        if method == "lr":
            w, b0 = fit_lr(Xo[a], y[a], C, pos); oof[b] = Xo[b] @ w + b0
        elif method == "hill":
            w = hill(Xo[a], y[a]); oof[b] = Xo[b] @ w
        elif method == "mean":
            w = np.ones(len(members)) / len(members); oof[b] = Xo[b] @ w
        W.append(w)
    fa = fold_scores(oof); sc = roc_auc_score(y, oof)
    # refit on all rows
    if method == "lr":
        w, b0 = fit_lr(Xo, y, C, pos); tp = Xt @ w + b0
    elif method == "hill":
        w = hill(Xo, y); tp = Xt @ w
    else:
        w = np.ones(len(members)) / len(members); tp = Xt @ w
    wstab = float(np.mean([np.corrcoef(W[i], W[j])[0, 1] for i in range(5) for j in range(i + 1, 5)])) if len(members) > 1 else 1.0
    nz = int((np.abs(w) > 1e-9).sum()); nneg = int((w < -1e-9).sum())
    res = dict(exp_id=exp_id, cv=sc, folds=fa, n_members=len(members), nonzero=nz, negative=nneg, weight_stability=wstab)
    if save:
        sub_dir = os.path.join(ROOT, "submissions", "files"); os.makedirs(sub_dir, exist_ok=True)
        pd.DataFrame({"id": ids_test, "is_fraud": expit(tp)}).to_csv(os.path.join(sub_dir, f"{exp_id}.csv"), index=False)
        np.save(os.path.join(ROOT, "experiments", "stack_oof", f"{exp_id}.npy"), oof) if os.path.isdir(os.path.join(ROOT, "experiments", "stack_oof")) else None
    log(dict(experiment_id=exp_id, parent_id=parent, hypothesis=hyp, change=f"stack {method} C={C} pos={pos}",
             dataset="public OOF banks + own OOF", features=f"{len(members)} members: " + ";".join(members)[:1500],
             preprocessing="rank->logit per member", model=f"stack-{method}", hyperparameters=json.dumps(dict(C=C, pos=pos)),
             seed="-", folds="5 (frozen, seed 42)", validation="fold-nested stacker (fit 4 folds, score 5th)",
             cv_score=f"{sc:.5f}", cv_std=f"fold_sd={np.std(fa):.5f}", public_lb="NOT SUBMITTED",
             runtime=f"{(time.time()-t0):.0f}s", leakage_risk="medium if members are in-sample stacks",
             overfit_risk=f"nonzero={nz}, neg={nneg}, weight_stab={wstab:.2f}", result=f"folds {np.round(fa,5).tolist()}"))
    print(f"[{exp_id}] CV={sc:.5f} folds={np.round(fa,5).tolist()} members={len(members)} nz={nz} neg={nneg} wstab={wstab:.2f} ({time.time()-t0:.0f}s)", flush=True)
    return res, w
