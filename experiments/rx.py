"""Research harness (2026-11-24): F14N baseline + 'add a member inside the stack' evaluator. Import, don't run.
F14N = fr( (fr(stackLR_C0.005(pool)) + fr(wideLM) + fr(18_wide)) / 3 - 20*zones ), all nested on the frozen folds."""
import os, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import stack2 as S, zones_f13 as ZF
y, f = S.y, S.f
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
def fr(v):
    o = np.zeros(len(v))
    for k in range(5): o[f == k] = (rankdata(v[f == k]) - 0.5) / (f == k).sum()
    return logit(o)
fa = lambda o: np.array([roc_auc_score(y[f == k], o[f == k]) for k in range(5)])
z = ZF.Z[0] | ZF.Z[1] | ZF.Z[2]; zt = np.load(os.path.join(S.SOOF, "zones_test_all4.npy"))
W_o, W_t = fr(S.BO["goodpjw2008:wide_lm_stack_nested"].values), L(S.BT["goodpjw2008:wide_lm_stack_nested"].values)
DD = os.path.join(S.ROOT, "banks_new/kout__dhananjayk2609__s6e11-fraud-part-3-final-blend-lb-0-953/oof/")
D_o, D_t = fr(np.load(DD + "18_wide_stack_oof.npy")), L(np.load(DD + "18_wide_stack_test.npy"))
POOL = S.clean_members()
def final(stack_oof, stack_test=None):
    o = fr((fr(stack_oof) + W_o + D_o) / 3 - 20 * z)
    t = None if stack_test is None else L(L((L(stack_test) + W_t + D_t) / 3) - 20 * zt)
    return o, t
def stack(pool=None, tag="rx", **kw):
    return S.run(f"RX_{tag}", POOL if pool is None else pool, "lr", C=kw.get("C", 0.005), save=False, quiet=True)
_base = {}
def base():
    if not _base:
        r = stack(tag="base"); o, t = final(r["oof"], r["test"]); _base.update(r=r, oof=o, test=t, folds=fa(o))
    return _base
def add(name, oof, test, pool=None):
    """Evaluate a new member inside the F14N stack. Returns (delta pts per fold, final oof, final test)."""
    S.BO["own:" + name] = np.asarray(oof, np.float64); S.BT["own:" + name] = np.asarray(test, np.float64)
    r = stack((POOL if pool is None else pool) + ["own:" + name], tag=name); o, t = final(r["oof"], r["test"])
    d = 1e5 * (fa(o) - base()["folds"]); return d, o, t
def rep(lab, d): print(f"  {lab:40s} {d.mean():+7.2f} pts ({int((d > 0).sum())}/5) {np.round(d, 2).tolist()}", flush=True)
