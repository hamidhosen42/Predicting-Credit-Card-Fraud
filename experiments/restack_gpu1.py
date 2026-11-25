"""2026-11-23 G: own Kaggle-GPU RealMLP variants (G1 raw e4, G2 feat e8, G3 big no-LS) inside the F14N stack. Baseline = F14N
(pool with N1-N5, F13 3-way recipe, zones). Nested frozen folds."""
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
pool = S.clean_members(); G = [c for c in pool if c.startswith("own:G")]; print("G:", G, flush=True)
for g in G: print(f"  {g} OOF AUC {roc_auc_score(y, S.BO[g].values) if g in S.BO else 'n/a'}")
def build(P, tag):
    r = S.run(f"C07_{tag}", P, "lr", C=0.005, hyp="F14N + own GPU RealMLP variants"); return r, fr((fr(r["oof"]) + W_o + D_o) / 3 - 20 * z)
r0, b0 = build([c for c in pool if c not in G], "F14N_base"); ref = fa(b0); print(f"F14N rebuilt fold-mean {ref.mean():.6f}", flush=True)
best = None
for tag, P in [("all_G", pool)] + [(g[4:], [c for c in pool if c not in G or c == g]) for g in G]:
    r, v = build(P, tag); d = 1e5 * (fa(v) - ref)
    print(f"  +{tag:22s} {fa(v).mean():.6f} vs F14N {d.mean():+.2f} ({(d > 0).sum()}/5) {np.round(d, 1).tolist()}", flush=True)
    if tag == "all_G": best = (d, r)
d, r = best
if d.mean() >= 1 and (d > 0).sum() >= 4:
    v = L((L(r["test"]) + W_t + D_t) / 3) - 20 * zt
    pd.DataFrame({"id": S.ids_test, "is_fraud": (rankdata(v) - 0.5) / len(v)}).to_csv(os.path.join(S.SUB, "F15G_restack_gpu1.csv"), index=False)
    print("wrote F15G_restack_gpu1.csv (passes +1, 4/5)")
else: print("no file: F14N stays")
