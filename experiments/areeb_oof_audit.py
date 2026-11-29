"""Transfer audit for Areeb xgb/lm members: OOF vs test corr with F14N and wideLM; test-file pairing check; stack gain with each lm test file."""
import numpy as np, pandas as pd, rx
from scipy.stats import rankdata
y, f, S = rx.y, rx.f, rx.S; A = "../banks_new/nov29/areebbb_s6e11-which-signals-rank-fraud-lb-0-95794/"
tr_id = pd.read_csv("../data/train.csv", usecols=["id"]).id.values; O = pd.read_csv(A + "n30_oof.csv").set_index("id").loc[tr_id]
T = lambda n: pd.read_csv(A + n).set_index("id").loc[S.ids_test, "is_fraud"].values.astype(np.float64)
b = rx.base(); rc = lambda a, c: np.corrcoef(rankdata(a), rankdata(c))[0, 1]
Fo, Ft = b["oof"], b["test"]; Wo, Wt = rx.W_o, rx.W_t
for col in ("xgb_oof", "lm_oof", "calibrated_oof"):
    oo = O[col].values
    print(f"X {col}: corr OOF F14N {rc(oo,Fo):.4f} wideLM {rc(oo,Wo):.4f}")
for tf in ("n29_confident_xgb.csv", "n30_lm14.csv", "n30_lm20.csv", "n30_lm105.csv", "n30_centered_lm.csv", "n30_consensus.csv", "n30_oof_calibrated.csv"):
    tt = T(tf); print(f"X test {tf}: corr F14N {rc(tt,Ft):.4f} wideLM {rc(tt,Wt):.4f}")
print(f"X reference: F14N-wideLM OOF {rc(Fo,Wo):.4f} test {rc(Ft,Wt):.4f}")
