"""Blend honest nested-OOF predictors (our stacks + public nested stacks) in logit-rank space and score on OOF.
Usage: python3 blend_honest.py <our_exp_id> [<our_exp_id2> ...]
Every component has an honest nested OOF; the only optimism is the choice of the blend weight (1 parameter)."""
import sys, os, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from common import ROOT, T, folds
y = pd.read_csv(os.path.join(ROOT, "data", "train.csv"), usecols=[T])[T].values.astype(int)
f = folds(y)
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
BO = pd.read_parquet("bank2_oof.parquet"); BT = pd.read_parquet("bank2_test.parquet")


def fr(v):                                   # per-fold rank (nested stacks are scored per fold)
    o = np.zeros(len(v))
    for k in range(5):
        o[f == k] = (rankdata(v[f == k]) - 0.5) / (f == k).sum()
    return logit(o)


comp = {e: (fr(np.load(f"stack_oof/{e}.npy")), L(np.load(f"stack_oof/{e}_test.npy"))) for e in sys.argv[1:]}
comp["wideLM"] = (fr(BO["goodpjw2008:wide_lm_stack_nested"].values), L(BT["goodpjw2008:wide_lm_stack_nested"].values))
auc = lambda v: roc_auc_score(y, v)
fa = lambda v: np.round([roc_auc_score(y[f == k], v[f == k]) for k in range(5)], 5).tolist()
for k, (o, t) in comp.items():
    print(f"{k:32s} OOF {auc(o):.6f} folds {fa(o)}")
ks = list(comp)
print("\npairwise 50/50 and weight sweep with wideLM:")
for a in ks[:-1]:
    oa, ta = comp[a]; ow, tw = comp["wideLM"]
    for w in [0.3, 0.5, 0.7]:
        v = w * oa + (1 - w) * ow
        print(f"  {w:.1f}*{a} + {1 - w:.1f}*wideLM : OOF {auc(v):.6f} folds {fa(v)}  test corr(a,wide) {np.corrcoef(ta, tw)[0, 1]:.5f}")
