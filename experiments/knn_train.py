"""kNN member inside the competition data (new family for the stack), honest nested by the frozen folds:
held-out fold rows look up neighbours only among the other four folds; test rows average the five fold lookups.
Space: rank-gauss numerics + one-hot categoricals (weight CW) + standardized booleans. Torch on CPU, chunked top-k.
Usage: python3 knn_train.py <exp_prefix> [CW] [threads]  -> oof/<prefix>_k{K}_{oof,test}.npy (logit of smoothed rate)"""
import os, sys, time, numpy as np, pandas as pd, torch
from scipy.special import ndtri, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from common import load, folds, CAT, NUM, BOOL, T, OOF_DIR

PRE = sys.argv[1]
CW = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 3)
KS = (50, 200, 1000)
tr, te = load()
y = tr[T].values; f = folds(y)
A = pd.concat([tr[NUM + CAT + BOOL], te[NUM + CAT + BOOL]], ignore_index=True)
ntr = len(tr)
Z = []
for c in NUM:
    Z.append(ndtri(rankdata(A[c].values) / (len(A) + 1)))
for c in CAT:
    Z.append(pd.get_dummies(A[c].astype(str)).values.astype(np.float32) * CW / np.sqrt(2))
for c in BOOL:
    v = A[c].astype(float).values; Z.append((v - v.mean()) / (v.std() + 1e-9))
Z = torch.tensor(np.column_stack(Z).astype(np.float32))
sq = (Z * Z).sum(1)
Ztr, Zte = Z[:ntr], Z[ntr:]
yt = torch.tensor(y, dtype=torch.float32)
prior = y.mean()


def lookup(qi, ref_idx, Q, CH=128):
    """label sums of the K nearest references (squared euclidean) for query rows Q (tensor), refs = Ztr[ref_idx]"""
    R = Ztr[ref_idx]; rs = sq[:ntr][ref_idx]; ry = yt[ref_idx]
    out = {K: np.zeros(len(Q), np.float32) for K in KS}
    qs = (Q * Q).sum(1)
    for s in range(0, len(Q), CH):
        d = qs[s:s + CH, None] + rs[None, :] - 2 * Q[s:s + CH] @ R.T
        _, ix = torch.topk(d, max(KS), dim=1, largest=False, sorted=True)
        lab = ry[ix]
        for K in KS:
            out[K][s:s + CH] = lab[:, :K].sum(1).numpy()
    return out


t0 = time.time()
oof = {K: np.zeros(ntr) for K in KS}; tst = {K: np.zeros(len(te)) for K in KS}
for k in range(5):
    a = torch.tensor(np.where(f != k)[0]); b = np.where(f == k)[0]
    ob = lookup(None, a, Ztr[torch.tensor(b)])
    ot = lookup(None, a, Zte)
    for K in KS:
        p = (ob[K] + 5 * prior) / (K + 5); oof[K][b] = logit(p)
        pt = (ot[K] + 5 * prior) / (K + 5); tst[K] += logit(pt) / 5
    print(f"  fold {k}: " + " ".join(f"k{K} {roc_auc_score(y[b], oof[K][b]):.5f}" for K in KS) + f" ({(time.time() - t0) / 60:.1f}m)", flush=True)
for K in KS:
    print(f"[{PRE}_k{K}] OOF AUC {roc_auc_score(y, oof[K]):.5f}", flush=True)
    np.save(os.path.join(OOF_DIR, f"{PRE}_k{K}_oof.npy"), oof[K]); np.save(os.path.join(OOF_DIR, f"{PRE}_k{K}_test.npy"), tst[K])
