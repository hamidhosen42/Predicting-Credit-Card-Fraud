"""Approximate OOF value of blending the honest blend H with test-only ladder files A (via A's member replay; ~15 pt optimistic)."""
import os, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from common import ROOT, T, folds
y = pd.read_csv(os.path.join(ROOT, "data", "train.csv"), usecols=[T])[T].values.astype(int); f = folds(y)
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
BO = pd.read_parquet("bank2_oof.parquet"); BT = pd.read_parquet("bank2_test.parquet")
CAT = pd.read_csv("bank2_catalog.csv").set_index("member"); fl = CAT["flags"].fillna("")
mem = [c for c in BO.columns if not any(k in fl.get(c, "") for k in ("stack", "test_oof_mismatch", "auc_out_of_range"))]
XO1 = np.c_[np.column_stack([L(BO[c].values) for c in mem]), np.ones(len(BO))]
XT1 = np.c_[np.column_stack([L(BT[c].values) for c in mem]), np.ones(len(BT))]
def fr(v):
    o = np.zeros(len(v))
    for k in range(5): o[f == k] = (rankdata(v[f == k]) - 0.5) / (f == k).sum()
    return logit(o)
H_oof = 0.5 * fr(np.load("stack_oof/C02_shiftall_C0.005.npy")) + 0.5 * fr(BO["goodpjw2008:wide_lm_stack_nested"].values)
H_test = 0.5 * L(np.load("stack_oof/C02_shiftall_C0.005_test.npy")) + 0.5 * L(BT["goodpjw2008:wide_lm_stack_nested"].values)
z = np.load(os.path.join(ROOT, "banks_new/amanatar__s6e11-rank1-q17-meta-bundle/rank1_q17_streams.npz"), allow_pickle=False)
A = {"S10_095340": pd.read_csv(os.path.join(ROOT, "banks_new/amanatar__s6e11-strike10-podium-apex-095340/submission_095340.csv")).is_fraud.values,
     "S9_095330": pd.read_csv(os.path.join(ROOT, "banks_new/moranzavdi__s6e11-strike9-lb-095330/submission_095330.csv")).is_fraud.values,
     "LMladder_095354": pd.read_csv(os.path.join(ROOT, "public_files/goodpjw2008__s6e11-lm-ladder-two-gpt-2-seeds-lb-0-95354/submission.csv")).is_fraud.values,
     "Q17_095370": z["test_anchor_095370"]}
print(f"H (0.5 C02 + 0.5 wideLM) honest OOF {roc_auc_score(y, H_oof):.6f}")
for k, a in A.items():
    At = L(a); c, *_ = np.linalg.lstsq(XT1, At, rcond=None); Ro = L(XO1 @ c)
    print(f"{k:16s} test corr with H {np.corrcoef(At, H_test)[0, 1]:.5f} | replay OOF {roc_auc_score(y, Ro):.6f}")
    for w in [0.75, 0.5, 0.25]:
        v = w * L(H_oof) + (1 - w) * Ro
        print(f"   {w:.2f}*H + {1 - w:.2f}*{k}: OOF {roc_auc_score(y, v):.6f}  (A share {1 - w:.2f} carries ~{(1 - w) * 15:.0f} pt optimism)")
