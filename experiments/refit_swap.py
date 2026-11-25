"""Build a refit-preferred test matrix: for each kept member whose test file has a refit sibling, use the refit."""
import os, re, numpy as np, pandas as pd
from common import ROOT
CAT = pd.read_csv("bank2_catalog.csv").set_index("member")
BT = pd.read_parquet("bank2_test.parquet")
swapped = {}
for c in BT.columns:
    s = CAT["source"].get(c, "")
    if " | " not in s or not s.endswith(".npy"):
        continue
    p_oof, t_name = s.split(" | ")
    d = os.path.join(ROOT, os.path.dirname(p_oof)); o = os.path.basename(p_oof)
    cands = [o.replace("_oof", "_full"), o.replace("oof_", "refit_"), o.replace("oof", "full"), o.replace("oof", "refit")]
    for q in cands:
        qp = os.path.join(d, q)
        if q != o and q != t_name and os.path.exists(qp):
            a = np.load(qp, allow_pickle=False).ravel()
            if a.shape == (len(BT),) and np.isfinite(a).all():
                swapped[c] = (q, a); break
print(f"{len(swapped)} members have a refit sibling different from the test file used:")
for c, (q, _) in swapped.items():
    print(f"  {c:45s} {CAT['source'][c].split(' | ')[1]:28s} -> {q}")
BR = BT.copy()
for c, (q, a) in swapped.items():
    BR[c] = a.astype(np.float32)
BR.to_parquet("bank2_test_refit.parquet")
