"""Areeb n30 xgb_oof / lm_oof members: pair with candidate test files, check alone AUC + pool corr + stack delta."""
import numpy as np, pandas as pd, rx
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
y, f, S = rx.y, rx.f, rx.S; A = "../banks_new/nov29/areebbb_s6e11-which-signals-rank-fraud-lb-0-95794/"
tr_id = pd.read_csv("../data/train.csv", usecols=["id"]).id.values; O = pd.read_csv(A + "n30_oof.csv").set_index("id").loc[tr_id]
T = lambda n: pd.read_csv(A + n).set_index("id").loc[S.ids_test, "is_fraud"].values.astype(np.float64)
Xo, Xt = S.X(rx.POOL); rx.base()
for col, tf in (("xgb_oof", "n29_confident_xgb.csv"), ("lm_oof", "n30_lm20.csv")):
    oo = O[col].values.astype(np.float64); tt = T(tf); ro = rankdata(oo)
    cs = [abs(np.corrcoef(ro, rankdata(Xo[:, j]))[0, 1]) for j in range(Xo.shape[1])]; j = int(np.argmax(cs))
    ct = max(abs(np.corrcoef(rankdata(tt), rankdata(Xt[:, i]))[0, 1]) for i in range(Xt.shape[1]))
    d, _, _ = rx.add("areeb_" + col, oo, tt); rx.S.BO.drop(columns=["own:areeb_" + col], inplace=True); rx.S.BT.drop(columns=["own:areeb_" + col], inplace=True)
    print(f"X {col} (test {tf}): alone {roc_auc_score(y, oo):.5f} | max pool corr oof {cs[j]:.4f} ({rx.POOL[j]}) test {ct:.4f} | stack {d.mean():+.2f} ({(d>0).sum()}/5)", flush=True)
