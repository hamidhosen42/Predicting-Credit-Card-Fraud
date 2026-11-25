"""Variance of a stack's linear predictor on OOF vs test, and per-member contribution to the excess (w_j * (Sigma_t - Sigma_o) w)_j."""
import sys, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
BO = pd.read_parquet("bank2_oof.parquet"); BT = pd.read_parquet("bank2_test.parquet")
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
def diag(name, top=12):
    w = pd.read_csv(f"stack_oof/{name}_weights.csv", index_col=0).iloc[:, 0]
    w = w[[c for c in w.index if c in BO.columns]]
    XO = np.column_stack([L(BO[c].values) for c in w.index]); XT = np.column_stack([L(BT[c].values) for c in w.index])
    XO -= XO.mean(0); XT -= XT.mean(0)
    so = XO.T @ XO / len(XO); st = XT.T @ XT / len(XT)
    v = w.values; vo, vt = v @ so @ v, v @ st @ v
    contrib = pd.Series(v * ((st - so) @ v), index=w.index)
    print(f"{name:28s} var_oof {vo:.4f}  var_test {vt:.4f}  ratio {vt / vo:.4f}  (sum|w| {np.abs(v).sum():.2f})")
    print("   largest excess contributors:", ", ".join(f"{k.split(':', 1)[1][:30]} {x:+.4f}" for k, x in contrib.sort_values(ascending=False).head(top).items()))
    return contrib
for n in sys.argv[1:]:
    diag(n)
