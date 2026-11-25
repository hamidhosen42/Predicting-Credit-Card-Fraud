"""Unsupervised atypicality scores as stack members (fraud rows sit far from the original data: d1 AUC 0.78).
No labels are used, so every score is honest out-of-fold by construction. Space as in knn_orig.py.
  E11_d1orig    : distance to the nearest original row
  E11_dk{K}pool : distance to the K-th nearest row of a 100k random sample of train+test (density in the synthetic pool)
  E11_iforest   : IsolationForest score
  E11_ratio     : log(d_pool10 / d1orig) (where the synthetic data is dense but the original is not, and vice versa)"""
import os, sys, time, numpy as np, pandas as pd, torch
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from common import load, folds, CAT, NUM, BOOL, T, OOF_DIR, ROOT

torch.set_num_threads(3)
tr, te = load()
o = pd.read_csv(os.path.join(ROOT, "banks_new/milanfx__s6e11originaldata/credit_card_fraud_2026.csv"))
for c in BOOL:
    o[c] = o[c].astype(str).str.lower().map({"true": 1, "false": 0}).astype(int)
y = tr[T].values; ntr, nte = len(tr), len(te)
A = pd.concat([tr[NUM + CAT + BOOL], te[NUM + CAT + BOOL], o[NUM + CAT + BOOL]], ignore_index=True)
Z = []
for c in NUM:
    Z.append(ndtri(rankdata(A[c].values) / (len(A) + 1)))
for c in CAT:
    Z.append(pd.get_dummies(A[c].astype(str)).values.astype(np.float32) / np.sqrt(2))
for c in BOOL:
    v = A[c].astype(float).values; Z.append((v - v.mean()) / (v.std() + 1e-9))
Z = torch.tensor(np.column_stack(Z).astype(np.float32))
Zq, Zo = Z[:ntr + nte], Z[ntr + nte:]


def kdist(Q, Rf, ks, CH=1024, self_skip=False):
    """euclidean distance to the k-th nearest reference for each k in ks"""
    rs = (Rf * Rf).sum(1); out = {k: np.zeros(len(Q), np.float32) for k in ks}
    kk = max(ks) + (1 if self_skip else 0)
    for s in range(0, len(Q), CH):
        q = Q[s:s + CH]
        d = ((q * q).sum(1)[:, None] + rs[None, :] - 2 * q @ Rf.T).clamp_min(0)
        v, _ = torch.topk(d, kk, dim=1, largest=False, sorted=True)
        for k in ks:
            out[k][s:s + CH] = v[:, k - 1 + (1 if self_skip else 0)].sqrt().numpy()
    return out


t0 = time.time()
do = kdist(Zq, Zo, (1, 5))
rng = np.random.RandomState(0)
samp = torch.tensor(rng.choice(ntr + nte, 100000, replace=False))
dp = kdist(Zq, Zq[samp], (10, 50), self_skip=False)
print(f"distances {(time.time() - t0) / 60:.1f} min", flush=True)
iso = IsolationForest(n_estimators=300, max_samples=4096, random_state=0, n_jobs=3).fit(Zq[samp].numpy())
ifs = -iso.score_samples(Zq.numpy())
S = {"E11_d1orig": do[1], "E11_d5orig": do[5], "E11_dk10pool": dp[10], "E11_dk50pool": dp[50], "E11_iforest": ifs,
     "E11_ratio": np.log(dp[10] + 1e-3) - np.log(do[1] + 1e-3)}
for nm, v in S.items():
    a = roc_auc_score(y, v[:ntr])
    sgn = 1.0 if a >= 0.5 else -1.0
    print(f"  {nm}: train AUC {max(a, 1 - a):.5f} (sign {sgn:+.0f})", flush=True)
    np.save(os.path.join(OOF_DIR, f"{nm}_oof.npy"), sgn * v[:ntr]); np.save(os.path.join(OOF_DIR, f"{nm}_test.npy"), sgn * v[ntr:])
