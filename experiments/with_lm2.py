"""Final-candidate builder once the own LM exists (python3 with_lm2.py LM_lmA).
All numbers are nested over the frozen folds and compared with the real F01 (saved C02 OOF + wideLM, 50/50 per-fold ranks).
  r0 : C02 pool (clean members) + own members now in experiments/oof (kNN-to-original)       -> effect of the new own members
  r1 : r0 pool + the LM                                                                         -> effect of the LM
  blends: 50/50 with wideLM (F01 recipe) and a 3-way mean with dhananjayk2609's independent nested wide stack
Writes submissions/files/F11_H_<name>.csv (stack r1 + wideLM) and F13_H3_<name>.csv (r1 + wideLM + 18_wide_stack)."""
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
col = f"own:{name}"
o = np.load(os.path.join(S.ROOT, "experiments/oof", f"{name}_oof.npy")); t = np.load(os.path.join(S.ROOT, "experiments/oof", f"{name}_test.npy"))
print(f"[{name}] OOF AUC {roc_auc_score(y, o):.6f} folds {np.round(fa(o), 5).tolist()}")
for c in ["amanatar:rank1_q17_streams:megayak_5f_lm", "amanatar:rank1_q17_streams:masaya_gpt2", "amanatar:rank1_q17_streams:gpt2_seed2026",
          "amanatar:rank1_q17_streams:lm7_5fold"]:
    print(f"   rank corr with {c.split(':')[-1]:16s} OOF {np.corrcoef(L(o), L(S.BO[c].values))[0, 1]:.4f}  test {np.corrcoef(L(t), L(S.BT[c].values))[0, 1]:.4f}")
if col not in S.BO.columns:
    S.BO[col] = o.astype(np.float32); S.BT[col] = t.astype(np.float32)

W_o, W_t = fr(S.BO["goodpjw2008:wide_lm_stack_nested"].values), L(S.BT["goodpjw2008:wide_lm_stack_nested"].values)
DD = os.path.join(S.ROOT, "banks_new/kout__dhananjayk2609__s6e11-fraud-part-3-final-blend-lb-0-953/oof/")
D_o, D_t = fr(np.load(DD + "18_wide_stack_oof.npy")), L(np.load(DD + "18_wide_stack_test.npy"))
C02_o = fr(np.load(os.path.join(S.SOOF, "C02_shiftall_C0.005.npy")))
C02_t = L(np.load(os.path.join(S.SOOF, "C02_shiftall_C0.005_test.npy")))
F01 = 0.5 * C02_o + 0.5 * W_o
ref = fa(F01)
print(f"F01 (saved) OOF fold-mean {ref.mean():.6f}")

base = [c for c in S.clean_members() if c != col]
print("own members in the pool:", [c for c in base if c.startswith("own:")])
r0 = S.run(f"C04_pool_{name}_ref", base, "lr", C=0.005, hyp="C02 pool + current own members (kNN-to-original)")
r1 = S.run(f"C04_pool_with_{name}", base + [col], "lr", C=0.005, hyp=f"C02 pool + own members + LM {name}")


def rep(lab, v):
    d = 1e5 * (fa(v) - ref)
    print(f"  {lab:44s} fold-mean {fa(v).mean():.6f}  vs F01 {d.mean():+.1f} pts ({int((d > 0).sum())}/5) {np.round(d, 1).tolist()}", flush=True)


rep("stack r0 alone", fr(r0["oof"]))
rep("stack r1 (with LM) alone", fr(r1["oof"]))
rep("r0 + wideLM 50/50", 0.5 * fr(r0["oof"]) + 0.5 * W_o)
rep("r1 + wideLM 50/50   [F11]", 0.5 * fr(r1["oof"]) + 0.5 * W_o)
rep("r1 + wideLM + 18_wide_stack 1/3 each   [F13]", (fr(r1["oof"]) + W_o + D_o) / 3)
rep("C02 + wideLM + 18_wide_stack 1/3 each", (C02_o + W_o + D_o) / 3)
d = 1e5 * (fa(r1["oof"]) - fa(r0["oof"]))
print(f"LM gain inside the stack: {d.mean():+.1f} pts ({int((d > 0).sum())}/5) {np.round(d, 1).tolist()}")
r1t = L(r1["test"])
out = {f"F11_H_{name}": L(0.5 * r1t + 0.5 * W_t), f"F13_H3_{name}": L((r1t + W_t + D_t) / 3)}
for k, v in out.items():
    pd.DataFrame({"id": S.ids_test, "is_fraud": (rankdata(v) - 0.5) / len(v)}).to_csv(os.path.join(S.SUB, f"{k}.csv"), index=False)
    print("wrote", f"{k}.csv", " test rank corr with F01:", round(np.corrcoef(v, L(0.5 * C02_t + 0.5 * W_t))[0, 1], 6))
