"""Add a new LM member to the stacks and final candidates.
Usage: python3 with_lm.py <name>      (reads experiments/oof/<name>_oof.npy and _test.npy, log-odds)
       python3 with_lm.py --standin   (pipeline test with megayak's public LM)
Steps: LM alone (AUC, folds, correlation with public LMs) -> nested LR stack C02 + LM (C=0.005) -> honest blend with wideLM
       -> the new honest blend's gain over F01 on OOF -> candidate files written to submissions/files/.
"""
import os, sys, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import stack2 as S

y, f = S.y, S.f
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
fa = lambda o: np.array([roc_auc_score(y[f == k], o[f == k]) for k in range(5)])


def fr(v):
    o = np.zeros(len(v))
    for k in range(5):
        o[f == k] = (rankdata(v[f == k]) - 0.5) / (f == k).sum()
    return logit(o)


name = sys.argv[1]
if name == "--standin":
    name = "STANDIN"
    o = S.BO["amanatar:rank1_q17_streams:megayak_5f_lm"].values; t = S.BT["amanatar:rank1_q17_streams:megayak_5f_lm"].values
    col = "own:STANDIN"
else:
    o = np.load(os.path.join(S.ROOT, "experiments/oof", f"{name}_oof.npy")); t = np.load(os.path.join(S.ROOT, "experiments/oof", f"{name}_test.npy"))
    col = f"own:{name}"
print(f"[{name}] OOF AUC {roc_auc_score(y, o):.6f} folds {np.round(fa(o), 5).tolist()}")
for c in ["amanatar:rank1_q17_streams:megayak_5f_lm", "amanatar:rank1_q17_streams:masaya_gpt2", "amanatar:rank1_q17_streams:gpt2_seed2026",
          "amanatar:rank1_q17_streams:lm7_5fold", "goodpjw2008:oof_gb_bag5"]:
    print(f"   rank corr with {c.split(':')[-1]:16s} OOF {np.corrcoef(L(o), L(S.BO[c].values))[0, 1]:.4f}  test {np.corrcoef(L(t), L(S.BT[c].values))[0, 1]:.4f}")
S.BO[col] = o.astype(np.float32); S.BT[col] = t.astype(np.float32)
D = pd.read_csv("transfer_diag.csv").set_index("member")["shift"]
base_members = [c for c in S.clean_members() if c != col]
r0 = S.run("C02_ref", base_members, "lr", C=0.005, save=False, quiet=True)
r1 = S.run(f"C03_with_{name}", base_members + [col], "lr", C=0.005, hyp=f"C02 pool + new LM member {name}")
d = 1e5 * (fa(r1["oof"]) - fa(r0["oof"]))
print(f"stack gain from {name}: {d.mean():+.1f} pts per fold mean ({int((d > 0).sum())}/5 folds) {np.round(d, 1).tolist()}")
W_o, W_t = fr(S.BO[S.WIDE].values) if hasattr(S, "WIDE") else None, None
W_o = fr(S.BO["goodpjw2008:wide_lm_stack_nested"].values); W_t = L(S.BT["goodpjw2008:wide_lm_stack_nested"].values)
F01o = 0.5 * fr(r0["oof"]) + 0.5 * W_o
F1o = 0.5 * fr(r1["oof"]) + 0.5 * W_o
F1t = L(0.5 * L(r1["test"]) + 0.5 * W_t)
d = 1e5 * (fa(F1o) - fa(F01o))
print(f"honest blend (stack+LM, wideLM) vs F01: {d.mean():+.1f} pts ({int((d > 0).sum())}/5) | OOF AUC {roc_auc_score(y, F1o):.6f}")
pd.DataFrame({"id": S.ids_test, "is_fraud": (rankdata(F1t) - 0.5) / len(F1t)}).to_csv(os.path.join(S.SUB, f"F11_H_{name}.csv"), index=False)
print("wrote", f"F11_H_{name}.csv")
