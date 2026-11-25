"""Idea #2 (2026-11-19): F13 recipe rebuilt on the Nov 19 bank (47 new public members since Nov 13).
r1 old = saved C04_pool_with_LM_lmA (Nov 13 bank + own members + LM_lmA). r_new = same recipe on the new clean pool.
F13 = (r + wideLM + 18_wide_stack) / 3 per-fold logit ranks. Writes F14_H3_restack.csv only if it beats F13."""
import os, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import stack2 as S
y, f = S.y, S.f
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
fa = lambda o: np.array([roc_auc_score(y[f == k], o[f == k]) for k in range(5)])


def fr(v):
    o = np.zeros(len(v))
    for k in range(5):
        o[f == k] = (rankdata(v[f == k]) - 0.5) / (f == k).sum()
    return logit(o)


W_o, W_t = fr(S.BO["goodpjw2008:wide_lm_stack_nested"].values), L(S.BT["goodpjw2008:wide_lm_stack_nested"].values)
DD = os.path.join(S.ROOT, "banks_new/kout__dhananjayk2609__s6e11-fraud-part-3-final-blend-lb-0-953/oof/")
D_o, D_t = fr(np.load(DD + "18_wide_stack_oof.npy")), L(np.load(DD + "18_wide_stack_test.npy"))
r1_o = fr(np.load(os.path.join(S.SOOF, "C04_pool_with_LM_lmA.npy")))
F13 = (r1_o + W_o + D_o) / 3
ref = fa(F13)
print(f"F13 fold-mean {ref.mean():.6f}")
old = set(pd.read_csv(os.path.join(S.EXP, "bank_v1_nov13/bank2_catalog.csv")).member)
pool = S.clean_members()
print(f"clean pool {len(pool)} members, new since Nov 13: {sum(c not in old and not c.startswith('own:') for c in pool)};",
      "own:", [c for c in pool if c.startswith("own:")])


def rep(lab, v):
    d = 1e5 * (fa(v) - ref)
    print(f"  {lab:46s} fold-mean {fa(v).mean():.6f}  vs F13 {d.mean():+.1f} pts ({int((d > 0).sum())}/5) {np.round(d, 1).tolist()}", flush=True)
    return d


res = {}
for C in (0.005, 0.003):
    r = S.run(f"C05_nov19bank_C{C}", pool, "lr", C=C, hyp="F13 stack recipe on the Nov 19 bank (47 new public members)")
    ro = fr(r["oof"])
    rep(f"stack alone C={C} (vs F13)", ro)
    rep(f"stack old r1 alone", r1_o)
    d = rep(f"F13 recipe with new stack C={C}", (ro + W_o + D_o) / 3)
    res[C] = (d, r)
C = 0.005
d, r = res[C]
if d.mean() >= 1.0 and (d > 0).sum() >= 4:
    v = L((L(r["test"]) + W_t + D_t) / 3)
    pd.DataFrame({"id": S.ids_test, "is_fraud": (rankdata(v) - 0.5) / len(v)}).to_csv(os.path.join(S.SUB, "F14_H3_restack.csv"), index=False)
    print("wrote F14_H3_restack.csv (passes +1 pt, 4/5)")
else:
    print("no file written: F13 stays (kill criterion +1 pt and 4/5 not met at C=0.005)")
