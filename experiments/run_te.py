"""Nested target-encoding pipeline (per-value TE + digit keys), GLM, LightGBM, GLM-init LightGBM.
All encodings are refit inside each outer training split; training rows get inner-OOF encodings.
Usage: py -3.10 experiments/run_te.py <exp_id> <variant> <seeds> [parent] [hypothesis]
variants:
  lgb4_raw      : 4-leaf LGBM, raw features only (no TE)            -> isolates tree-size effect
  lgb4_te       : 4-leaf LGBM, raw + per-value TE (num+cat)
  lgb4_te_dig   : 4-leaf LGBM, raw + per-value TE + digit keys (TE'd)
  glm_te_dig    : logistic regression on TE logits (+bools)
  glmlgb_te_dig : 4-leaf LGBM boosted from GLM logit (init_score)
"""
import sys, os, time, json
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from common import load, folds, fold_aucs, log, FEATS, CAT, NUM, BOOL, T, OOF_DIR

exp_id, variant, seeds = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3].split(",")]
parent = sys.argv[4] if len(sys.argv) > 4 else ""
hyp = sys.argv[5] if len(sys.argv) > 5 else ""

tr, te = load()
y = tr[T].values
f = folds(y)
P0 = y.mean()

SCALE = {"amount_usd": 100, "hours_since_last_txn": 100, "distance_from_home_km": 100, "account_balance_usd": 100,
         "velocity_score": 10, "merchant_risk_score": 100}


def keys(df):
    """Categorical keys to target-encode: every raw value of every column + digit positions of decimals."""
    K = {}
    for c in NUM + CAT:
        K["v_" + c] = df[c].astype(str).values
    if "dig" in variant:
        for c, s in SCALE.items():
            v = np.round(df[c].values * s).astype(np.int64)
            nd = len(str(v.max()))
            for j in range(nd):
                K[f"d{j}_{c}"] = ((v // 10 ** j) % 10).astype(str)
            K[f"frac_{c}"] = (v % s).astype(str)  # fractional part as a key
    return pd.DataFrame(K)


Ktr, Kte = keys(tr), keys(te)
KCOLS = list(Ktr.columns)
M_SMOOTH = 20.0


def te_fit_apply(kfit, yfit, kapp):
    """Smoothed per-key fraud-rate logit, fit on kfit/yfit, applied to kapp."""
    out = np.empty((len(kapp), len(KCOLS)), dtype=np.float32)
    p0 = yfit.mean()
    for i, c in enumerate(KCOLS):
        g = pd.DataFrame({"k": kfit[c].values, "y": yfit}).groupby("k")["y"].agg(["sum", "count"])
        rate = (g["sum"] + M_SMOOTH * p0) / (g["count"] + M_SMOOTH)
        r = pd.Series(kapp[c].values).map(rate).fillna(p0).values
        out[:, i] = np.log(r / (1 - r))
    return out


def te_nested(ka, ya, others):
    """Inner-OOF TE for training rows; full-fit TE for each df in others."""
    inner = np.empty((len(ka), len(KCOLS)), dtype=np.float32)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=123).split(ka, ya):
        inner[b] = te_fit_apply(ka.iloc[a], ya[a], ka.iloc[b])
    return inner, [te_fit_apply(ka, ya, o) for o in others]


RAW = tr[FEATS], te[FEATS]
LGB4 = dict(objective="binary", learning_rate=0.03, num_leaves=4, min_child_samples=200, feature_fraction=0.6,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, max_cat_to_onehot=16, verbose=-1, n_jobs=12, metric="auc")


def run_fold(k, seed):
    a, b = f != k, f == k
    ya, yb = y[a], y[b]
    Xa, Xb, Xt = RAW[0][a].reset_index(drop=True), RAW[0][b].reset_index(drop=True), RAW[1].reset_index(drop=True)
    if variant == "lgb4_raw":
        ta = tb = tt = None
    else:
        ta, (tb, tt) = te_nested(Ktr[a].reset_index(drop=True), ya, [Ktr[b].reset_index(drop=True), Kte])
    if variant.startswith("lgb4"):
        if ta is not None:
            Xa = pd.concat([Xa, pd.DataFrame(ta, columns=["te_" + c for c in KCOLS])], axis=1)
            Xb = pd.concat([Xb, pd.DataFrame(tb, columns=["te_" + c for c in KCOLS])], axis=1)
            Xt = pd.concat([Xt, pd.DataFrame(tt, columns=["te_" + c for c in KCOLS])], axis=1)
        p = dict(LGB4, seed=seed)
        da = lgb.Dataset(Xa, ya); db = lgb.Dataset(Xb, yb, reference=da)
        m = lgb.train(p, da, 20000, valid_sets=[db], callbacks=[lgb.early_stopping(500, verbose=False)])
        return m.predict(Xb, num_iteration=m.best_iteration), m.predict(Xt, num_iteration=m.best_iteration), m.best_iteration
    # GLM on TE logits + boolean flags
    G = lambda tmat, X: np.c_[tmat, X[BOOL].values]
    sc = StandardScaler().fit(G(ta, Xa))
    glm = LogisticRegression(C=1.0, solver="newton-cholesky", max_iter=200)
    glm.fit(sc.transform(G(ta, Xa)), ya)
    za, zb, zt = (glm.decision_function(sc.transform(G(t, X))) for t, X in ((ta, Xa), (tb, Xb), (tt, Xt)))
    if variant.startswith("glm_"):
        return zb, zt, int(glm.n_iter_[0])
    # GLM-init boosting: trees fit residual structure on raw + TE features
    cols = ["te_" + c for c in KCOLS]
    Xa = pd.concat([Xa, pd.DataFrame(ta, columns=cols)], axis=1)
    Xb = pd.concat([Xb, pd.DataFrame(tb, columns=cols)], axis=1)
    Xt = pd.concat([Xt, pd.DataFrame(tt, columns=cols)], axis=1)
    p = dict(LGB4, seed=seed, learning_rate=0.02)
    da = lgb.Dataset(Xa, ya, init_score=za); db = lgb.Dataset(Xb, yb, init_score=zb, reference=da)
    m = lgb.train(p, da, 20000, valid_sets=[db], callbacks=[lgb.early_stopping(500, verbose=False)])
    pb = m.predict(Xb, num_iteration=m.best_iteration, raw_score=True) + zb
    pt = m.predict(Xt, num_iteration=m.best_iteration, raw_score=True) + zt
    return pb, pt, m.best_iteration


t0 = time.time()
oofs, tes, seed_scores = [], [], []
for s in seeds:
    oof = np.zeros(len(y)); tp = np.zeros(len(te)); its = []
    for k in range(5):
        pb, pt, it = run_fold(k, s)
        oof[f == k] = pb; tp += pt / 5; its.append(it)
        print(f"  fold {k} auc={roc_auc_score(y[f==k], pb):.5f} it={it} ({(time.time()-t0)/60:.1f}m)", flush=True)
    sc = roc_auc_score(y, oof)
    print(f"[{exp_id}] seed={s} OOF AUC={sc:.5f} folds={np.round(fold_aucs(y, oof, f),5).tolist()} iters={its}", flush=True)
    oofs.append(oof); tes.append(tp); seed_scores.append(sc)
oof_m, te_m = np.mean(oofs, 0), np.mean(tes, 0)
sc_m = roc_auc_score(y, oof_m); fa_m = fold_aucs(y, oof_m, f)
np.save(os.path.join(OOF_DIR, f"{exp_id}_oof.npy"), oof_m); np.save(os.path.join(OOF_DIR, f"{exp_id}_test.npy"), te_m)
rt = time.time() - t0
print(f"[{exp_id}] SEED-AVG OOF AUC={sc_m:.5f} | per-seed mean={np.mean(seed_scores):.5f} sd={np.std(seed_scores):.5f} "
      f"| fold sd={np.std(fa_m):.5f} | {rt/60:.1f} min", flush=True)
log(dict(experiment_id=exp_id, parent_id=parent, hypothesis=hyp, change=f"variant={variant}",
         dataset="train.csv (competition only)", features=f"raw{'+TE('+str(len(KCOLS))+' keys)' if variant!='lgb4_raw' else ''}",
         preprocessing="nested per-value TE (outer 5 frozen folds, inner 5 folds seed 123, m=20 smoothing, logit)",
         model=variant, hyperparameters=json.dumps(LGB4), seed=";".join(map(str, seeds)), folds="5 (frozen, seed 42)",
         validation="StratifiedKFold 5, frozen; TE nested", cv_score=f"{sc_m:.5f}",
         cv_std=f"fold_sd={np.std(fa_m):.5f}; seed_sd={np.std(seed_scores):.5f}", public_lb="NOT SUBMITTED",
         runtime=f"{rt/60:.1f} min", leakage_risk="low (nested TE)", overfit_risk="low",
         result=f"per-seed {np.round(seed_scores,5).tolist()}; folds {np.round(fa_m,5).tolist()}"))
