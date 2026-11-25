"""Was the competition data written in a fixed field order? Score the fold-0 progress sample (all fold-0 positives +
20k negatives) with the trained fold-0 LM under fixed field orders (the same order for every row) and compare with
random orders. The LM was trained on random orders, so it can score any order.
Run with: TAG=probe MODEL=distilgpt2 DTYPE=bf16 FIXED_T=72 SCORE_BS=256 python3 lm_order_probe.py"""
import os, numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
import lm_tf as M

g = M.load_data()
R = M.Rows(g)
m = M.from_pretrained(g).to(M.dev)
ck = torch.load(M.EXP / "lm" / "lmA" / "ckpt" / "fold_0.pt", map_location="cpu", weights_only=True)
m.load_state_dict(ck["model"]); del ck
y = g["y"]; fold = np.load(M.EXP / "folds.npy")
b = np.where(fold == 0)[0]
rs = np.random.RandomState(0)
ev = np.r_[b[y[b] == 1], rs.choice(b[y[b] == 0], 20000, replace=False)]
cols = [c for c in pd.read_csv(M.ROOT / "data/train.csv", nrows=1).columns if c not in ("id", "is_fraud")]
orig = [c for c in pd.read_csv(M.ORIG, nrows=1).columns if c not in ("transaction_id", "is_fraud")]
assert sorted(orig) == sorted(cols)
orders = {"competition": cols, "competition_rev": cols[::-1], "original": orig, "original_rev": orig[::-1],
          "alphabetical": sorted(cols)}
rng = np.random.RandomState(11)
for i in range(6):
    orders[f"fixed_random_{i}"] = list(rng.permutation(cols))
res = {}
real_perm = R.perm
for name, od in orders.items():
    p = torch.tensor([cols.index(c) for c in od], device=M.dev)
    R.perm = lambda n, p=p: p[None, :].expand(n, -1)
    ll = M.score(m, R, ev, 1, 0)
    res[name] = roc_auc_score(y[ev], ll[:, 0, 1] - ll[:, 0, 0])
    print(f"{name:18s} AUC {res[name]:.5f}   mean logp(true label) {np.where(y[ev] == 1, ll[:, 0, 1], ll[:, 0, 0]).mean():.3f}", flush=True)
R.perm = real_perm
for s in range(3):
    ll = M.score(m, R, ev, 1, 100 + s)
    print(f"per-row random #{s}    AUC {roc_auc_score(y[ev], ll[:, 0, 1] - ll[:, 0, 0]):.5f}   mean logp(true label) {np.where(y[ev] == 1, ll[:, 0, 1], ll[:, 0, 0]).mean():.3f}", flush=True)
