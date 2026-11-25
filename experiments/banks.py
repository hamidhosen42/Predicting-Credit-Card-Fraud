"""Collect public OOF/test prediction banks into one aligned matrix.
Output: experiments/bank_oof.parquet, experiments/bank_test.parquet, experiments/bank_catalog.csv
Safety: npy loaded with allow_pickle=False; parquet read as data only. Banks are untrusted data.
"""
import os, re, glob
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from common import ROOT, T, folds

NTR, NTE = 699960, 299984
BANKS = os.path.join(ROOT, "banks")
y = pd.read_csv(os.path.join(ROOT, "data", "train.csv"), usecols=[T])[T].values.astype(int)
f = folds(y)

# Check published fold ids against our frozen folds
for fp in glob.glob(os.path.join(BANKS, "*", "*fold*id*.npy")):
    a = np.load(fp, allow_pickle=False)
    if a.shape == (NTR,):
        # same partition up to relabeling?
        same = pd.crosstab(a, f).gt(0).sum(1).eq(1).all()
        print("fold-id file", os.path.relpath(fp, BANKS), "same partition as ours:", bool(same))

oof, tst = {}, {}


def add(name, o, t):
    o, t = np.asarray(o, float).ravel(), np.asarray(t, float).ravel()
    if o.shape != (NTR,) or t.shape != (NTE,) or not (np.isfinite(o).all() and np.isfinite(t).all()):
        return
    if np.std(o) == 0 or np.std(t) == 0:
        return
    oof[name], tst[name] = o, t


# 1) npy pairs
for d in sorted(glob.glob(os.path.join(BANKS, "*"))):
    if not os.path.isdir(d):
        continue
    src = os.path.basename(d).split("__")[0]
    files = {os.path.basename(p): p for p in glob.glob(os.path.join(d, "**", "*.npy"), recursive=True)}
    shapes = {}
    for n, p in files.items():
        try:
            a = np.load(p, allow_pickle=False, mmap_mode="r"); shapes[n] = a.shape
        except Exception:
            pass
    for n, sh in shapes.items():
        if sh not in [(NTR,), (NTR, 1)] or ("fold" in n.lower() and "id" in n.lower()) or n.startswith("folds"):
            continue
        cands = [n.replace("oof", "test"), n.replace("OOF", "TEST"), n.replace("_oof", "_test"), n.replace("oof_", "test_"),
                 n.replace("oof", "tst"), n.replace("oof", "sub"), n.replace("oof", "preds"), n.replace("oof", "pred"), n.replace("OOF", "test"), n.replace("oof", "full"), n.replace("oof_", "refit_"), n.replace("nested", "test")]
        stem = re.sub(r"(_?oof_?)", "", n)
        cands += [m for m in shapes if m != n and re.sub(r"(_?(test|tst|pred|sub)_?)", "", m) == stem]
        if n == "oof.npy":
            cands.append("test.npy")
        tn = next((c for c in cands if c in shapes and c != n and shapes[c] in [(NTE,), (NTE, 1)]), None)
        if tn is None:
            continue
        add(f"{src}:{n[:-4]}", np.load(files[n], allow_pickle=False), np.load(files[tn], allow_pickle=False))
    # 2) wide parquet
    po = glob.glob(os.path.join(d, "**", "*oof*.parquet"), recursive=True)
    for p in po:
        pt = os.path.join(os.path.dirname(p), os.path.basename(p).replace("oof", "test"))
        if not os.path.exists(pt):
            continue
        A, B = pd.read_parquet(p), pd.read_parquet(pt)
        for c in A.columns:
            if c in B.columns and c.lower() not in ("id", "is_fraud", "target", "fold", "y"):
                add(f"{src}:{c}", A[c].values, B[c].values)

print(f"collected {len(oof)} members")
O = pd.DataFrame(oof); Tt = pd.DataFrame(tst)
cat = []
for c in O.columns:
    sc = roc_auc_score(y, O[c])
    fa = [roc_auc_score(y[f == k], O[c][f == k]) for k in range(5)]
    cat.append(dict(member=c, oof_auc=sc, fold_min=min(fa), fold_max=max(fa),
                    test_oof_rank_corr=np.nan))
C = pd.DataFrame(cat).sort_values("oof_auc", ascending=False)
# drop members with OOF AUC that looks leaked (>0.97) or useless (<0.80)
bad = C[(C.oof_auc > 0.97) | (C.oof_auc < 0.80)].member.tolist()
print("dropped (suspicious/useless):", bad)
keep = [c for c in C.member if c not in bad]
# dedupe near-identical members (rank corr > 0.99995)
O[keep].to_parquet(os.path.join(ROOT, "experiments", "bank_oof.parquet"))
Tt[keep].to_parquet(os.path.join(ROOT, "experiments", "bank_test.parquet"))
C.to_csv(os.path.join(ROOT, "experiments", "bank_catalog.csv"), index=False)
print(C.head(40).to_string())
print("kept", len(keep))
