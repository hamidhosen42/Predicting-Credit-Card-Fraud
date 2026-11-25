"""2026-11-23 H4: F13 recipe restacked with the Nov 18-23 public members (own:N1..N5 auto-loaded from oof/) vs F13Z.
F13N = (stack + wideLM + 18_wide_stack)/3, zones to bottom. Compares stack with and without the N members, same pool otherwise."""
import os, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import stack2 as S, zones_f13 as ZF
y, f = S.y, S.f
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
fa = lambda o: np.array([roc_auc_score(y[f == k], o[f == k]) for k in range(5)])
def fr(v):
    o = np.zeros(len(v))
    for k in range(5): o[f == k] = (rankdata(v[f == k]) - 0.5) / (f == k).sum()
    return logit(o)
z = ZF.Z[0] | ZF.Z[1] | ZF.Z[2]; zt = np.load("stack_oof/zones_test_all4.npy")
W_o, W_t = fr(S.BO["goodpjw2008:wide_lm_stack_nested"].values), L(S.BT["goodpjw2008:wide_lm_stack_nested"].values)
DD = os.path.join(S.ROOT, "banks_new/kout__dhananjayk2609__s6e11-fraud-part-3-final-blend-lb-0-953/oof/")
D_o, D_t = fr(np.load(DD + "18_wide_stack_oof.npy")), L(np.load(DD + "18_wide_stack_test.npy"))
ref = fa(fr(ZF.F13 - 20 * z)); print(f"F13Z fold-mean {ref.mean():.6f}", flush=True)
pool = S.clean_members(); N = [c for c in pool if c.startswith("own:N")]; print("new:", N, "pool", len(pool), flush=True)
def rep(lab, v):
    d = 1e5 * (fa(v) - ref); print(f"  {lab:44s} {fa(v).mean():.6f}  vs F13Z {d.mean():+.2f} ({int((d > 0).sum())}/5) {np.round(d, 1).tolist()}", flush=True); return d
out = {}
for lab, P in (("pool without N", [c for c in pool if c not in N]), ("pool with N1-N5", pool), ("pool with N1,N2", [c for c in pool if c not in N or c[4:6] in ("N1", "N2")])):
    r = S.run(f"C06_{lab.replace(' ', '_')}", P, "lr", C=0.005, hyp="F13 recipe + Nov 18-23 public members")
    ro = fr(r["oof"]); v = (ro + W_o + D_o) / 3
    out[lab] = (rep(f"F13Z recipe, {lab}", fr(v - 20 * z)), r)
d, r = out["pool with N1-N5"]
v = (L(r["test"]) + W_t + D_t) / 3; v = L(v) - 20 * zt
pd.DataFrame({"id": S.ids_test, "is_fraud": (rankdata(v) - 0.5) / len(v)}).to_csv(os.path.join(S.SUB, "F14N_restack_nov23.csv"), index=False)
print("wrote F14N_restack_nov23.csv (candidate only)")
