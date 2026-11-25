"""Stack-boost: LR stack logit as init_score, shallow LightGBM corrects it from member logit-ranks (+ raw features).

Fully nested. For outer fold k:
  * inner OOF of the LR stack on the 4 training folds (fit on 3, predict 1) -> init_score for booster training rows
  * LR stack fit on all 4 training folds -> init_score for fold k rows
  * booster: trained on the 4 training folds with an inner early-stopping split (never fold k), scored on fold k
Test: LR stack refit on all rows -> init_score; booster refit on all rows with the median best iteration.
"""
import os, sys, time, json
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stack2 as S
from common import ROOT, log, load, NUM, CAT, BOOL

y, f = S.y, S.f


def lr_logit(Xa, ya, Xb, C):
    w, b = S.fit_lr(Xa, ya, C)
    return Xb @ w + b


def inner_oof(X, yy, ff, C):
    """LR stack OOF over the folds present in ff (fit on the others)."""
    out = np.zeros(len(yy))
    for k in np.unique(ff):
        a, b = ff != k, ff == k
        out[b] = lr_logit(X[a], yy[a], X[b], C)
    return out


def run(exp_id, members, C=0.01, top_k=40, raw=True, params=None, rounds=3000, hyp="", save=True):
    t0 = time.time()
    Xo, Xt = S.X(members)
    # booster features: top_k members by single AUC + raw features
    auc = np.array([roc_auc_score(y, Xo[:, j]) for j in range(Xo.shape[1])])
    top = np.argsort(-auc)[:top_k]
    Fo, Ft = Xo[:, top], Xt[:, top]
    names = [f"m{j}" for j in top]
    if raw:
        tr, te = load()
        R = tr[NUM + BOOL].values.astype(np.float32), te[NUM + BOOL].values.astype(np.float32)
        Co = np.column_stack([tr[c].cat.codes.values for c in CAT]).astype(np.float32)
        Ct = np.column_stack([te[c].cat.codes.values for c in CAT]).astype(np.float32)
        Fo, Ft = np.c_[Fo, R[0], Co], np.c_[Ft, R[1], Ct]
        names += NUM + BOOL + CAT
    P = dict(objective="binary", learning_rate=0.01, num_leaves=4, min_child_samples=500, feature_fraction=0.5,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, n_jobs=10, metric="auc", seed=0)
    P.update(params or {})
    oof = np.zeros(len(y)); its = []
    rng = np.random.default_rng(0)
    for k in range(5):
        a, b = np.where(f != k)[0], np.where(f == k)[0]
        init_a = inner_oof(Xo[a], y[a], f[a], C)                  # nested LR logits for training rows
        init_b = lr_logit(Xo[a], y[a], Xo[b], C)
        es = rng.random(len(a)) < 0.15                              # inner early-stopping rows, never fold k
        dtr = lgb.Dataset(Fo[a][~es], y[a][~es], init_score=init_a[~es], feature_name=names, free_raw_data=False)
        dva = lgb.Dataset(Fo[a][es], y[a][es], init_score=init_a[es], feature_name=names, reference=dtr)
        m = lgb.train(P, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(200, verbose=False)])
        its.append(m.best_iteration or rounds)
        oof[b] = init_b + m.predict(Fo[b], num_iteration=m.best_iteration, raw_score=True)
        base = roc_auc_score(y[b], init_b)
        print(f"  fold {k}: LR {base:.5f} -> boost {roc_auc_score(y[b], oof[b]):.5f} ({its[-1]} it, {time.time() - t0:.0f}s)", flush=True)
    fa = [roc_auc_score(y[f == k], oof[f == k]) for k in range(5)]
    oofr = np.zeros(len(y))
    for k in range(5):
        oofr[f == k] = (rankdata(oof[f == k]) - 0.5) / (f == k).sum()
    sc = roc_auc_score(y, oofr)
    # test
    init_all = inner_oof(Xo, y, f, C)
    init_t = lr_logit(Xo, y, Xt, C)
    nit = int(np.median(its))
    m = lgb.train(P, lgb.Dataset(Fo, y, init_score=init_all, feature_name=names), nit)
    tp = init_t + m.predict(Ft, raw_score=True)
    print(f"[{exp_id}] CV={sc:.6f} meanfold={np.mean(fa):.6f} folds={np.round(fa, 5).tolist()} its={its} ({time.time() - t0:.0f}s)", flush=True)
    if save:
        pd.DataFrame({"id": S.ids_test, "is_fraud": (rankdata(tp) - 0.5) / len(tp)}).to_csv(os.path.join(S.SUB, f"{exp_id}.csv"), index=False)
        np.save(os.path.join(S.SOOF, f"{exp_id}.npy"), oof); np.save(os.path.join(S.SOOF, f"{exp_id}_test.npy"), tp)
        log(dict(experiment_id=exp_id, hypothesis=hyp, change=f"stackboost C={C} top_k={top_k} raw={raw}", dataset="bank2 (+own)",
                 features=f"{len(members)} members LR + booster on top{top_k}" + ("+raw" if raw else ""), model="LR stack + LGB residual",
                 hyperparameters=json.dumps(P), folds="5 (frozen, seed 42)", validation="fully nested (inner LR OOF, inner ES split)",
                 cv_score=f"{sc:.6f}", cv_std=f"fold_sd={np.std(fa):.5f}; mean_fold={np.mean(fa):.6f}", public_lb="NOT SUBMITTED",
                 runtime=f"{time.time() - t0:.0f}s", leakage_risk="low (nested)", overfit_risk=f"its={its}", result=f"folds {np.round(fa, 5).tolist()}"))
    return dict(cv=sc, folds=fa, oof=oof, test=tp)


if __name__ == "__main__":
    M = S.clean_members()
    run("B01_stackboost_top40_raw", M, C=0.01, top_k=40, raw=True, hyp="GLM-boost idea at the stack level: LR stack logit init, 4-leaf LGB on top-40 members + raw features")
