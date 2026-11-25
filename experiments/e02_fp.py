"""E02 (2026-11-24): numerical fingerprints. Per numeric column: log frequency of the exact value in train+test (label-free),
whether the exact value occurs in the original 20k data, the original data's smoothed fraud rate for that exact value (external
labels, never competition labels), last digit, cents, decimal count. LightGBM on (a) fingerprints only, (b) raw + fingerprints.
5 frozen folds; test = mean of the 5 fold models."""
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from common import load
import stack2 as S
y, f = S.y, S.f
tr, te = load()
og = pd.read_csv("../banks_new/milanfx__s6e11originaldata/credit_card_fraud_2026.csv"); oy = og["is_fraud"].astype(int).values
num = [c for c in tr.columns if c not in ("id", "is_fraud") and str(tr[c].dtype) != "category" and tr[c].nunique() > 2]
FP_tr, FP_te = {}, {}
al = pd.concat([tr[num], te[num]])
for c in num:
    vc = al[c].value_counts(); FP_tr[c + "_lfreq"] = np.log(tr[c].map(vc).values); FP_te[c + "_lfreq"] = np.log(te[c].map(vc).values)
    g = pd.DataFrame({"v": og[c].values, "y": oy}).groupby("v").y.agg(["sum", "count"]); pr = oy.mean()
    te_rate = (g["sum"] + 20 * pr) / (g["count"] + 20)
    for d, D in ((tr, FP_tr), (te, FP_te)):
        D[c + "_inorig"] = d[c].isin(g.index).astype(int).values
        D[c + "_origrate"] = d[c].map(te_rate).fillna(pr).values
        s = d[c].astype(str); D[c + "_last"] = s.str.replace(".", "", regex=False).str[-1].astype(int).values
        D[c + "_ndec"] = s.str.split(".").str[1].fillna("").str.rstrip("0").str.len().values
        D[c + "_cents"] = np.round((d[c].values * 100) % 100).astype(int)
FPa, FPt = pd.DataFrame(FP_tr), pd.DataFrame(FP_te)
print("fingerprint cols", FPa.shape[1], flush=True)
raw = [c for c in tr.columns if c not in ("id", "is_fraud")]
P = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.8,
         bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=8)
for nm, A, B in (("E02_fp_only", FPa, FPt), ("E02_raw_fp", pd.concat([tr[raw].reset_index(drop=True), FPa], axis=1), pd.concat([te[raw].reset_index(drop=True), FPt], axis=1))):
    oof = np.zeros(len(y)); test = np.zeros(len(B))
    for k in range(5):
        a = np.where(f != k)[0]; rng = np.random.default_rng(k); v = rng.choice(a, 50000, replace=False); fi = np.setdiff1d(a, v)
        m = lgb.train(P, lgb.Dataset(A.iloc[fi], y[fi]), 3000, valid_sets=[lgb.Dataset(A.iloc[v], y[v])], callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[f == k] = m.predict(A[f == k], raw_score=True); test += m.predict(B, raw_score=True) / 5
    print(f"{nm}: OOF AUC {roc_auc_score(y, oof):.5f}", flush=True)
    np.save(f"../research/{nm}_oof.npy", oof); np.save(f"../research/{nm}_test.npy", test)
