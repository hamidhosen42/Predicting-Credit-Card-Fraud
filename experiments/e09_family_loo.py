"""E09: leave-one-source-out of the F14N LR stack pool (+ E10a: LR stack on 143 corr-clusters, does F14N itself rely on near-duplicate differences?)."""
import warnings, numpy as np, rx
warnings.filterwarnings("ignore")
b = rx.base(); P = rx.POOL
for src in sorted({m.split(":")[0] for m in P}):
    r = rx.stack([m for m in P if not m.startswith(src + ":")], tag="loo_" + src); o, t = rx.final(r["oof"], r["test"])
    d = 1e5 * (rx.fa(o) - b["folds"]); print(f"E09 drop {src:16s} n={sum(m.startswith(src+':') for m in P):3d} {d.mean():+7.2f} ({(d>0).sum()}/5) {np.round(d,1).tolist()} testcorr {np.corrcoef(t, b['test'])[0,1]:.5f}", flush=True)
