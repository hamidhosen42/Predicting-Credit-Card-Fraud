"""New model family for the stack: bagged randomized trees (sklearn ExtraTrees / RandomForest) on raw features plus
nested per-value and digit-key target encodings (same keys as run_te.py, refit inside each outer fold).
No early stopping, so nothing is tuned on the scored fold.
Usage: python3 run_et.py <exp_id> <et|rf> [n_trees] [min_leaf] [max_features] [n_jobs]
Writes experiments/oof/<exp_id>_{oof,test}.npy (logit of the predicted probability)."""
import sys, os, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from common import load, folds, FEATS, CAT, NUM, BOOL, T, OOF_DIR

exp_id, kind = sys.argv[1], sys.argv[2]
NT = int(sys.argv[3]) if len(sys.argv) > 3 else 200
LEAF = int(sys.argv[4]) if len(sys.argv) > 4 else 50
MF = float(sys.argv[5]) if len(sys.argv) > 5 else 0.35
NJ = int(sys.argv[6]) if len(sys.argv) > 6 else 4

tr, te = load()
y = tr[T].values
f = folds(y)
SCALE = {"amount_usd": 100, "hours_since_last_txn": 100, "distance_from_home_km": 100, "account_balance_usd": 100,
         "velocity_score": 10, "merchant_risk_score": 100}


def keys(df):
    K = {}
    for c in NUM + CAT:
        K["v_" + c] = df[c].astype(str).values
    for c, s in SCALE.items():
        v = np.round(df[c].values * s).astype(np.int64)
        for j in range(len(str(v.max()))):
            K[f"d{j}_{c}"] = ((v // 10 ** j) % 10).astype(str)
        K[f"frac_{c}"] = (v % s).astype(str)
    return pd.DataFrame(K)


Ktr, Kte = keys(tr), keys(te)
KCOLS = list(Ktr.columns)
M_SMOOTH = 20.0


def te_fit_apply(kfit, yfit, kapp):
    out = np.empty((len(kapp), len(KCOLS)), dtype=np.float32)
    p0 = yfit.mean()
    for i, c in enumerate(KCOLS):
        g = pd.DataFrame({"k": kfit[c].values, "y": yfit}).groupby("k")["y"].agg(["sum", "count"])
        rate = (g["sum"] + M_SMOOTH * p0) / (g["count"] + M_SMOOTH)
        r = pd.Series(kapp[c].values).map(rate).fillna(p0).values
        out[:, i] = np.log(r / (1 - r))
    return out


def te_nested(ka, ya, others):
    inner = np.empty((len(ka), len(KCOLS)), dtype=np.float32)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=123).split(ka, ya):
        inner[b] = te_fit_apply(ka.iloc[a], ya[a], ka.iloc[b])
    return inner, [te_fit_apply(ka, ya, o) for o in others]


def raw(df):
    X = df[NUM + BOOL].astype(np.float32).values
    C = np.column_stack([df[c].cat.codes.values for c in CAT]).astype(np.float32)
    return np.c_[X, C]


R_tr, R_te = raw(tr), raw(te)
Model = ExtraTreesClassifier if kind == "et" else RandomForestClassifier
t0 = time.time()
oof = np.zeros(len(y)); tp = np.zeros(len(te))
for k in range(5):
    a, b = f != k, f == k
    ta, (tb, tt) = te_nested(Ktr[a].reset_index(drop=True), y[a], [Ktr[b].reset_index(drop=True), Kte])
    Xa, Xb, Xt = np.c_[R_tr[a], ta], np.c_[R_tr[b], tb], np.c_[R_te, tt]
    m = Model(n_estimators=NT, min_samples_leaf=LEAF, max_features=MF, n_jobs=NJ, random_state=k,
              **({"bootstrap": True, "max_samples": 0.5} if kind == "rf" else {}))
    m.fit(Xa, y[a])
    eps = 1e-6
    pb = np.clip(m.predict_proba(Xb)[:, 1], eps, 1 - eps); pt = np.clip(m.predict_proba(Xt)[:, 1], eps, 1 - eps)
    oof[b] = np.log(pb / (1 - pb)); tp += np.log(pt / (1 - pt)) / 5
    print(f"  fold {k} auc={roc_auc_score(y[b], oof[b]):.5f} ({(time.time() - t0) / 60:.1f}m)", flush=True)
    del m
fa = [roc_auc_score(y[f == k], oof[f == k]) for k in range(5)]
print(f"[{exp_id}] {kind} trees={NT} leaf={LEAF} mf={MF}: OOF AUC {roc_auc_score(y, oof):.5f} folds {np.round(fa, 5).tolist()} "
      f"| {(time.time() - t0) / 60:.1f} min", flush=True)
np.save(os.path.join(OOF_DIR, f"{exp_id}_oof.npy"), oof); np.save(os.path.join(OOF_DIR, f"{exp_id}_test.npy"), tp)
