"""Rank-blend submission files / bank test vectors.
Usage: py -3.10 make_blend.py <out_name> <src1>:<w1> <src2>:<w2> ...
src = path to a submission csv (id,is_fraud) OR 'bank:<member>' (test vector from bank_test.parquet)."""
import sys, os
import numpy as np, pandas as pd
from scipy.stats import rankdata
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ids = pd.read_csv(os.path.join(ROOT, "data", "sample_submission.csv"), usecols=["id"]).id.values
out, parts = sys.argv[1], sys.argv[2:]
acc = np.zeros(len(ids)); tw = 0
BT = None
for p in parts:
    src, w = p.rsplit(":", 1); w = float(w)
    if src.startswith("bank:"):
        if BT is None:
            BT = pd.read_parquet(os.path.join(ROOT, "experiments", "bank_test.parquet"))
        v = BT[src[5:]].values
    else:
        s = pd.read_csv(src if os.path.isabs(src) else os.path.join(ROOT, src))
        assert (s.id.values == ids).all(), f"id order mismatch in {src}"
        v = s.is_fraud.values
    acc += w * rankdata(v) / len(v); tw += abs(w)
pred = acc / tw
pred = (pred - pred.min()) / (pred.max() - pred.min())
path = os.path.join(ROOT, "submissions", "files", out + ".csv")
pd.DataFrame({"id": ids, "is_fraud": pred}).to_csv(path, index=False)
print("wrote", path)
