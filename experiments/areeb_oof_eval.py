"""Areeb Nov 29 OOF members (support_distance, calibrated_oof) inside honest F17Z-zone F14N stack."""
import numpy as np, pandas as pd, rx
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
y, f, S = rx.y, rx.f, rx.S; A = "../banks_new/nov29/areebbb_s6e11-which-signals-rank-fraud-lb-0-95794/"
tr_id = pd.read_csv("../data/train.csv", usecols=["id"]).id.values
O1 = pd.read_csv(A + "n29_support_oof.csv").set_index("id").loc[tr_id]; O2 = pd.read_csv(A + "n30_oof.csv").set_index("id").loc[tr_id]
print("X fold match support:", (O1.fold.values == f).mean(), " n30:", (O2.fold.values == f).mean())
T = lambda n: pd.read_csv(A + n).set_index("id").loc[S.ids_test, "is_fraud"].values.astype(np.float64)
Xo, _ = S.X(rx.POOL); rx.base()
for nm, oo, tt in (("support", O1.support_distance.values, T("n29_support.csv")), ("calibrated", O2.calibrated_oof.values, T("n30_oof_calibrated.csv"))):
    oo = oo.astype(np.float64); ro = rankdata(oo)
    mc = max(abs(np.corrcoef(ro, rankdata(Xo[:, j]))[0, 1]) for j in range(Xo.shape[1]))
    d, _, _ = rx.add("areeb_" + nm, oo, tt); rx.S.BO.drop(columns=["own:areeb_" + nm], inplace=True); rx.S.BT.drop(columns=["own:areeb_" + nm], inplace=True)
    print(f"X {nm}: alone {roc_auc_score(y, oo):.5f} | max spearman pool {mc:.4f} | stack {d.mean():+.2f} ({(d>0).sum()}/5) {np.round(d,2).tolist()}", flush=True)
