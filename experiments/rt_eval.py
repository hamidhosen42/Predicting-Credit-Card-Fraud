"""Evaluate the replica-LM temperature / per-field LLR features (kernel hosen42/s6e11-replica-temp) against F13.
python3 rt_eval.py <out_dir with ll_*.npy fld_*.npy rows_*.npy>
Nested protocol on the frozen folds: fit on 4 folds, score the 5th. Gains in pts (1e-5 AUC) over the F13 OOF."""
import os, sys, numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

EXP = os.path.dirname(os.path.abspath(__file__))
D_ = sys.argv[1]
y = pd.read_csv(os.path.join(EXP, "../data/train.csv"), usecols=["is_fraud"]).is_fraud.values.astype(int)
f = np.load(os.path.join(EXP, "folds.npy"))
ntr = len(y)
TEMPS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

rows = np.concatenate([np.load(f"{D_}/rows_{i}.npy") for i in range(2)])
ll = np.concatenate([np.load(f"{D_}/ll_{i}.npy") for i in range(2)])
fld = np.concatenate([np.load(f"{D_}/fld_{i}.npy") for i in range(2)])
o = np.argsort(rows); assert (rows[o] == np.arange(len(rows))).all()
ll, fld = ll[o].astype(np.float64), fld[o].astype(np.float64)
S = {T: np.logaddexp.reduce(ll[:, :, 1, j], 1) - np.logaddexp.reduce(ll[:, :, 0, j], 1) for j, T in enumerate(TEMPS)}


def fr(v):
    out = np.zeros(len(v))
    for k in range(5):
        m = f == k
        out[m] = logit((rankdata(v[m]) - 0.5) / m.sum())
    return out


DD = os.path.join(EXP, "../banks_new/kout__dhananjayk2609__s6e11-fraud-part-3-final-blend-lb-0-953/oof/")
W_o = fr(pq.read_table(os.path.join(EXP, "bank2_oof.parquet"), columns=["goodpjw2008:wide_lm_stack_nested"]).to_pandas().iloc[:, 0].values)
r1_o = fr(np.load(os.path.join(EXP, "stack_oof/C04_pool_with_LM_lmA.npy")))
F13 = (r1_o + W_o + fr(np.load(DD + "18_wide_stack_oof.npy"))) / 3
fa = lambda v: np.array([roc_auc_score(y[f == k], v[f == k]) for k in range(5)])
base = fa(F13)
print(f"F13 fold-mean {base.mean():.6f}")
for T in TEMPS:
    a = fa(S[T][:ntr])
    print(f"replica T={T}: AUC fold-mean {a.mean():.6f}  corr with F13 {np.corrcoef(fr(S[T][:ntr]), F13)[0, 1]:.4f}")


def nested(X, C=1.0):
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    p = np.zeros(ntr)
    for k in range(5):
        a, b = f != k, f == k
        p[b] = LogisticRegression(C=C, max_iter=2000).fit(X[a], y[a]).decision_function(X[b])
    return p


def rep(name, p):
    d = 1e5 * (fa(p) - base)
    print(f"  {name:44s} {d.mean():+6.1f} pts ({int((d > 0).sum())}/5) {np.round(d, 1).tolist()}", flush=True)
    return d


print("\nnested gain over F13:")
rep("F13 alone (LR refit, sanity ~0)", nested(F13[:, None]))
for T in TEMPS:
    rep(f"F13 + replica T={T}", nested(np.column_stack([F13, fr(S[T][:ntr])])))
rep("F13 + all 6 temperatures", nested(np.column_stack([F13] + [fr(S[T][:ntr]) for T in TEMPS])))
rep("F13 + (T0.5 - T1.0) sharpness diff", nested(np.column_stack([F13, S[0.5][:ntr] - S[1.0][:ntr]])))
for i, T in enumerate([1.0, 0.7]):
    for C in (1.0, 0.05):
        rep(f"F13 + 25 field LLRs T={T} C={C}", nested(np.column_stack([F13, fld[:ntr, i]]), C))
rep("F13 + T0.7 score + 25 field LLRs T0.7", nested(np.column_stack([F13, fr(S[0.7][:ntr]), fld[:ntr, 1]])))
rep("F13 + wideLM + r1 + fields T1 (re-stack)", nested(np.column_stack([r1_o, W_o, F13, fld[:ntr, 0]])))
np.savez_compressed(os.path.join(EXP, "stack_oof/rt_features.npz"), S=np.column_stack([S[T] for T in TEMPS]), fld=fld)
print("saved stack_oof/rt_features.npz")
