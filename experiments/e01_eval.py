import sys, numpy as np, rx
print(f"F14N base {rx.base()['folds'].mean():.6f}", flush=True)
for nm in sys.argv[1:]:
    d, _, _ = rx.add(nm, np.load(f"../research/{nm}_oof.npy"), np.load(f"../research/{nm}_test.npy")); rx.rep(nm, d)
