"""Calibrate the anchor replay: replay test files whose honest nested OOF is known, compare replay AUC vs nested AUC."""
import os, sys, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, T, folds
y = pd.read_csv(os.path.join(ROOT, "data", "train.csv"), usecols=[T])[T].values.astype(int)
BO = pd.read_parquet("bank2_oof.parquet"); BT = pd.read_parquet("bank2_test.parquet")
CAT = pd.read_csv("bank2_catalog.csv").set_index("member"); fl = CAT["flags"].fillna("")
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
mem = [c for c in BO.columns if not any(k in fl.get(c, "") for k in ("stack", "test_oof_mismatch", "auc_out_of_range"))]
XO = np.column_stack([L(BO[c].values) for c in mem]); XT = np.column_stack([L(BT[c].values) for c in mem])
XO1, XT1 = np.c_[XO, np.ones(len(XO))], np.c_[XT, np.ones(len(XT))]
def replay(a_test):
    A = L(a_test); coef, *_ = np.linalg.lstsq(XT1, A, rcond=None)
    return 1 - np.var(A - XT1 @ coef) / np.var(A), roc_auc_score(y, XO1 @ coef)
# 1) known honest stacks from the bank: nested OOF AUC vs replay of their test file
for c in ["goodpjw2008:wide_lm_stack_nested", "goodpjw2008:wide_stack_nested", "amanatar:oof_newton_cholesky_12stream", "amanatar:oof_sovereign_dediluted_0952572"]:
    r2, ra = replay(BT[c].values)
    print(f"{c:45s} nested/OOF AUC {roc_auc_score(y, BO[c].values):.6f} | replay R2 {r2:.4f} AUC {ra:.6f} | optimism {(ra - roc_auc_score(y, BO[c].values)) * 1e5:+.1f} pts", flush=True)
# 2) our own stack: in-sample (refit on all rows) vs nested
import sys; sys.exit(0)
m = LogisticRegression(C=0.01, solver="newton-cholesky", max_iter=200, tol=1e-8).fit(XO[:, :], y) if len(mem) == XO.shape[1] else None
ins = roc_auc_score(y, m.decision_function(XO))
r2, ra = replay(own_t)
print(f"{'own A01_lr_clean_C0.01 (223 public + 5 own)':45s} nested {roc_auc_score(y, own):.6f} | refit in-sample (223 public only) {ins:.6f} | replay R2 {r2:.4f} AUC {ra:.6f}")
