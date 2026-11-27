"""S6E11 TabICL screen + full OOF/test. Frozen folds StratifiedKFold(5, shuffle, 42). Context = stratified sample of the
outer-training rows only (no validation labels). Fold 0 first; continue only if projected runtime fits."""
import subprocess, sys, time, glob, os, json
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabicl"], check=True)
import numpy as np, pandas as pd, torch, tabicl
from tabicl import TabICLClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
print("tabicl", getattr(tabicl, "__version__", "?"), torch.cuda.get_device_name(0), flush=True)
D = os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0])
tr, te = pd.read_csv(D + "/train.csv"), pd.read_csv(D + "/test.csv")
y = tr.is_fraud.values.astype(int); cols = [c for c in tr.columns if c not in ("id", "is_fraud")]
A = pd.concat([tr[cols], te[cols]], ignore_index=True)
for c in cols:                                   # label-free ordinal encoding of non-numeric columns
    if A[c].dtype == object or str(A[c].dtype).startswith("string") or A[c].dtype == bool:
        A[c] = pd.factorize(A[c].astype(str))[0]
A = A.astype(np.float32).values; X, T = A[:len(tr)], A[len(tr):]
fold = np.full(len(y), -1)
for k, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)): fold[v] = k
CTX, POS_FRAC = 60000, 0.10
def context(idx, seed):
    r = np.random.default_rng(seed); p, n = idx[y[idx] == 1], idx[y[idx] == 0]
    npos = min(len(p), int(CTX * POS_FRAC)); return np.r_[r.choice(p, npos, replace=False), r.choice(n, CTX - npos, replace=False)]
def model():
    try: return TabICLClassifier(n_estimators=8, device="cuda")
    except TypeError: return TabICLClassifier(n_estimators=8)
def score(m, Z, bs=5000):
    out = []
    for s in range(0, len(Z), bs):
        p = m.predict_proba(Z[s:s + bs])[:, 1]; out.append(np.log(np.clip(p, 1e-7, 1)) - np.log(np.clip(1 - p, 1e-7, 1)))
    return np.concatenate(out)
os.makedirs("/kaggle/working/out", exist_ok=True); oof = np.full(len(y), np.nan); budget = 10.5 * 3600; t_start = time.time()
for k in range(5):
    t0 = time.time(); ctx = context(np.where(fold != k)[0], 100 + k); m = model(); m.fit(X[ctx], y[ctx])
    v = np.where(fold == k)[0]; oof[v] = score(m, X[v]); dt = time.time() - t0
    print(f"fold {k}: AUC {roc_auc_score(y[v], oof[v]):.6f} | {len(v)/dt:.0f} rows/s | {dt/60:.1f} min", flush=True)
    pd.DataFrame({"id": tr.id.values[v], "fold": k, "score": oof[v]}).to_csv(f"/kaggle/working/out/oof_fold{k}.csv", index=False)
    if k == 0:
        proj = dt * 4 + dt * len(T) / len(v)
        print(f"projected remaining {proj/3600:.2f} h", flush=True)
        if roc_auc_score(y[v], oof[v]) < 0.93 or proj > budget - (time.time() - t_start): print("STOP after fold 0 (weak or too slow)"); sys.exit(0)
pd.DataFrame({"id": tr.id.values, "fold": fold, "score": oof}).to_csv("/kaggle/working/out/oof.csv", index=False)
ctx = context(np.arange(len(y)), 999); m = model(); m.fit(X[ctx], y[ctx]); t0 = time.time()
pd.DataFrame({"id": te.id.values, "score": score(m, T)}).to_csv("/kaggle/working/out/test.csv", index=False)
print(f"test done {(time.time()-t0)/60:.1f} min; OOF AUC {roc_auc_score(y, oof):.6f}", flush=True)
