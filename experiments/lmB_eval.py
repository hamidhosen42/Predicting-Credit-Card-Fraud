"""lmB (distilgpt2 seed 7) inside F14N: (a) add as member, (b) replace lmA by mean(lmA, lmB), + cluster gate on (a)."""
import numpy as np, rx
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
y = rx.y; b = rx.base(); print(f"X base {rx.fa(b['oof']).mean():.6f}")
P = "oof/_parked/LM_lmB_"; Bo, Bt = np.load(P + "oof.npy"), np.load(P + "test.npy")
Ao, At = np.load("oof/LM_lmA_oof.npy"), np.load("oof/LM_lmA_test.npy")
print(f"X corr lmA-lmB oof {np.corrcoef(rx.L(Ao), rx.L(Bo))[0,1]:.4f} test {np.corrcoef(rx.L(At), rx.L(Bt))[0,1]:.4f}; avg AUC {roc_auc_score(y, rx.L(Ao)+rx.L(Bo)):.6f}")
d, o1, t1 = rx.add("LM_lmB", Bo, Bt); print(f"X (a) add lmB      {d.mean():+.2f} ({(d>0).sum()}/5) {np.round(d,2).tolist()}", flush=True)
rx.S.BO.drop(columns=["own:LM_lmB"], inplace=True); rx.S.BT.drop(columns=["own:LM_lmB"], inplace=True)
pool = [m for m in rx.POOL if m != "own:LM_lmA"]
d, o2, t2 = rx.add("LM_lmAB", rx.L(Ao) + rx.L(Bo), rx.L(At) + rx.L(Bt), pool=pool)
print(f"X (b) lmA->mean(A,B) {d.mean():+.2f} ({(d>0).sum()}/5) {np.round(d,2).tolist()} testcorr {np.corrcoef(t2, b['test'])[0,1]:.6f}", flush=True)
np.save("../research/lmAB_final_oof.npy", o2); np.save("../research/lmAB_final_test.npy", t2)
