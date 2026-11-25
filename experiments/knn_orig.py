"""kNN to the ORIGINAL labelled dataset (20k rows): for every train/test row, label statistics of its nearest original
rows. Train labels are never used, so the train-side values are honest out-of-fold by construction.
Space: rank-gauss numerics + one-hot categoricals (weight CW) + booleans. Writes oof/E7_knnorig_k{K}_{oof,test}.npy."""
import os, sys, time, numpy as np, pandas as pd
from scipy.special import ndtri, logit
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
from common import load, folds, CAT, NUM, BOOL, T, OOF_DIR, ROOT

CW = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
tr, te = load()
o = pd.read_csv(os.path.join(ROOT, "banks_new/milanfx__s6e11originaldata/credit_card_fraud_2026.csv"))
y = tr[T].values; f = folds(y); yo = o.is_fraud.values.astype(int)
for c in BOOL:
    o[c] = o[c].astype(str).str.lower().map({"true": 1, "false": 0}).astype(int)
A = pd.concat([tr[NUM + CAT + BOOL], te[NUM + CAT + BOOL], o[NUM + CAT + BOOL]], ignore_index=True)
ntr, nte = len(tr), len(te)
Z = []
for c in NUM:                                            # rank-gauss on the pooled values
    r = rankdata(A[c].values) / (len(A) + 1); Z.append(ndtri(r))
for c in CAT:
    d = pd.get_dummies(A[c].astype(str)).values.astype(np.float32) * CW / np.sqrt(2); Z.append(d)
for c in BOOL:
    v = A[c].astype(float).values; Z.append((v - v.mean()) / (v.std() + 1e-9))
Z = np.column_stack(Z).astype(np.float32)
Zq, Zo = Z[:ntr + nte], Z[ntr + nte:]
t0 = time.time()
KS = (5, 20, 50)
nn = NearestNeighbors(n_neighbors=max(KS), n_jobs=3).fit(Zo)
prior = yo.mean()
out = {f"{nm}{K}": np.zeros(len(Zq)) for K in KS for nm in ("k", "kw")}; d1 = np.zeros(len(Zq))
for s in range(0, len(Zq), 50000):
    dist, idx = nn.kneighbors(Zq[s:s + 50000]); lab = yo[idx]; d1[s:s + 50000] = dist[:, 0]
    for K in KS:
        out[f"k{K}"][s:s + 50000] = (lab[:, :K].sum(1) + 2 * prior) / (K + 2)
        w = 1 / (dist[:, :K] + 1e-3)
        out[f"kw{K}"][s:s + 50000] = ((lab[:, :K] * w).sum(1) + 2 * prior * w.mean(1)) / (w.sum(1) + 2 * w.mean(1))
print(f"kNN done {(time.time() - t0) / 60:.1f} min", flush=True)
for nm, v in out.items():
    print(f"  {nm}: train AUC {roc_auc_score(y, v[:ntr]):.5f}", flush=True)
    if nm in ("kw20", "kw50"):
        np.save(os.path.join(OOF_DIR, f"E7_knnorig_{nm}_cw{CW:g}_oof.npy"), logit(np.clip(v[:ntr], 1e-6, 1 - 1e-6)))
        np.save(os.path.join(OOF_DIR, f"E7_knnorig_{nm}_cw{CW:g}_test.npy"), logit(np.clip(v[ntr:], 1e-6, 1 - 1e-6)))
print(f"  nearest-distance alone: AUC {roc_auc_score(y, -d1[:ntr]):.5f}; median d1 train {np.median(d1[:ntr]):.3f} test {np.median(d1[ntr:]):.3f}")
