"""Phase 0: fold check, F14N reproduction, member/fold compatibility audit, zone selection-bias audit."""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import rx
y, f = rx.y, rx.f
g = np.zeros(len(y), np.int8)
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)): g[va] = k
print("folds.npy == StratifiedKFold(5, shuffle, 42):", bool((g == f).all()))
b = rx.base(); print(f"F14N reproduced fold-mean {b['folds'].mean():.6f} folds {np.round(b['folds'], 5).tolist()}  pool {len(rx.POOL)}")
old = pd.read_csv("../submissions/files/F14N_restack_nov23.csv").set_index("id").loc[rx.S.ids_test].is_fraud.values
print("test file identical rank-corr:", np.corrcoef(old, (np.argsort(np.argsort(b['test'])) + .5) / len(old))[0, 1])
# fold-compatibility proxy: a member trained with different folds leaks labels into its OOF on some rows -> its AUC is
# suspiciously high relative to its own fold spread. Flag members whose per-fold AUC varies unlike the stack's fold pattern.
BO = rx.S.BO; ref = rx.fa(b["oof"]); rows = []
for c in rx.POOL:
    v = BO[c].values; a = np.array([roc_auc_score(y[f == k], v[f == k]) for k in range(5)])
    rows.append((c, roc_auc_score(y, v), np.corrcoef(a, ref)[0, 1]))
T = pd.DataFrame(rows, columns=["member", "auc", "foldpattern_corr"])
print("members with fold-AUC pattern unlike the stack (corr<0.5):", (T.foldpattern_corr < 0.5).sum(), "of", len(T))
print(T.sort_values("foldpattern_corr").head(8).to_string(index=False))
T.to_csv("../research/phase0_member_foldpattern.csv", index=False)
# zone selection bias: zones were read off all training rows. Nested check: re-derive "0 frauds" per training partition;
# a zone survives in fold k only if it has 0 frauds in the other 4 folds -> apply only those.
Z = rx.ZF.Z; d = []
for k in range(5):
    keep = [zz for zz in Z if y[(f != k) & zz].sum() == 0]
    print(f"fold {k}: zones with 0 frauds on training folds {len(keep)}/3 groups; frauds in held-out zone rows {int(y[(f == k) & (Z[0] | Z[1] | Z[2])].sum())}")
