"""Does adding synthetic rows (replica LM, label first) help a GBDT? Same LightGBM (4 leaves, raw features, native cats)
fit per outer fold on real train rows of the other folds, plus optional extra rows; AUC read on the held-out fold.
python3 syn_aug.py <folds e.g. 0,1> <arm> [<arm> ...]
  arm = real | <src>:<weight>[:<max_rows>]   src in t07, t10 (lm/syn_<src>.parquet) or orig (original 20k)
With all 5 folds the arm's OOF and test predictions are saved to oof/_syn/<arm>_{oof,test}.npy."""
import os, sys, time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from common import load, folds, FEATS, CAT, BOOL, T, ROOT

FOLDS = [int(k) for k in sys.argv[1].split(",")]
ARMS = sys.argv[2:]
NT = int(os.environ.get("NT", 4))
P = dict(objective="binary", learning_rate=0.05, num_leaves=4, min_child_samples=200, feature_fraction=0.7,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, max_cat_to_onehot=16, verbose=-1, n_jobs=NT, metric="auc", seed=7)
tr, te = load()
y = tr[T].values; f = folds(y)
EXP = os.path.join(ROOT, "experiments"); SD = os.path.join(EXP, "oof", "_syn"); os.makedirs(SD, exist_ok=True)


def extra(src):
    p = os.path.join(EXP, "lm", f"syn_{src}.parquet") if src != "orig" else \
        os.path.join(ROOT, "banks_new/milanfx__s6e11originaldata/credit_card_fraud_2026.csv")
    d = pd.read_parquet(p) if p.endswith("parquet") else pd.read_csv(p)
    for c in BOOL:
        d[c] = d[c].astype(str).map({"True": 1, "False": 0, "1": 1, "0": 0}).astype(int)
    for c in CAT:
        d[c] = pd.Categorical(d[c].astype(str), categories=tr[c].cat.categories)
    d = d[d[CAT].notna().all(1)]
    return d[FEATS].reset_index(drop=True), d[T].astype(float).astype(int).values


cache = {}
for arm in ARMS:
    parts = arm.split(":")
    if arm != "real":
        src, w = parts[0], float(parts[1]); mx = int(parts[2]) if len(parts) > 2 else 0
        if src not in cache:
            cache[src] = extra(src)
        Xe, ye = cache[src]
        if mx and mx < len(ye):
            i = np.random.RandomState(0).choice(len(ye), mx, replace=False); Xe, ye = Xe.iloc[i], ye[i]
    res, oof, tp = {}, np.zeros(len(y)), np.zeros(len(te))
    t0 = time.time()
    for k in FOLDS:
        a, b = f != k, f == k
        Xa, ya, wa = tr.loc[a, FEATS], y[a], np.ones(a.sum())
        if arm != "real":
            Xa = pd.concat([Xa, Xe], ignore_index=True); ya = np.r_[ya, ye]; wa = np.r_[wa, np.full(len(ye), w)]
        da = lgb.Dataset(Xa, ya, weight=wa, categorical_feature=CAT)
        db = lgb.Dataset(tr.loc[b, FEATS], y[b], reference=da)
        m = lgb.train(P, da, 20000, valid_sets=[db], callbacks=[lgb.early_stopping(300, verbose=False)])
        oof[b] = m.predict(tr.loc[b, FEATS], num_iteration=m.best_iteration)
        res[k] = roc_auc_score(y[b], oof[b])
        if len(FOLDS) == 5:
            tp += m.predict(te[FEATS], num_iteration=m.best_iteration) / 5
        print(f"  {arm:22s} fold {k}: AUC {res[k]:.6f}  iters {m.best_iteration}  rows {len(ya)}", flush=True)
    print(f"{arm:22s} mean {np.mean(list(res.values())):.6f} folds {[round(res[k], 6) for k in FOLDS]} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if len(FOLDS) == 5:
        nm = arm.replace(":", "_")
        np.save(os.path.join(SD, f"{nm}_oof.npy"), oof); np.save(os.path.join(SD, f"{nm}_test.npy"), tp)
