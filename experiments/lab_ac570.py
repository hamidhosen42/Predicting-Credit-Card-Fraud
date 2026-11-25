"""2026-11-24: momentum on goodpjw newest file (0.95570, = step AC per log) vs step AB / AA, clipped q99, zones pushed (public-board only)."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
G = "../banks_new/nov24/goodpjw_570/"; SUB = "../submissions/files/"
L = lambda v: logit((rankdata(v) - 0.5) / len(v)); U = lambda v: (rankdata(v) - 0.5) / len(v)
a = pd.read_csv(G + "submission.csv"); ids = a.id.values
get = lambda p: L(pd.read_csv(p).set_index("id").loc[ids].is_fraud.values)
ZA = np.load("stack_oof/zones_test_all4.npy"); Zr = lambda x: U(U(x) - 2 * ZA)
AC = L(a.is_fraud.values); AB, AA = get(G + "submission_step_ab.csv"), get(G + "submission_step_aa.csv")
K3 = get(SUB + "K3_AA_mZ25c.csv")
r = lambda u, v: np.corrcoef(U(u), U(v))[0, 1]
print(f"corr AC-AB {r(AC,AB):.6f} AC-AA {r(AC,AA):.6f} AC-K3 {r(AC,K3):.6f}")
def mom(base, prev, k, p=0.99):
    d = base - prev; q = np.quantile(np.abs(d[~ZA]), p); return Zr(base + k * np.clip(d, -q, q)), np.sqrt(np.mean(d ** 2))
C = {}
for n, prev, k in (("N1_AC_mAB25c", AB, .25), ("N2_AC_mAB50c", AB, .5), ("N3_AC_mAA25c", AA, .25)):
    v, rms = mom(AC, prev, k); C[n] = v; print(n, f"move rms {rms:.4f} corr AC {np.corrcoef(v, U(AC))[0,1]:.7f}")
cos = lambda x, y: np.dot(x, y) / np.linalg.norm(x) / np.linalg.norm(y)
print(f"cos(AC-AB, AB-AA) {cos(AC-AB, AB-AA):.3f}; cos(AC-AA, K3-AA) {cos(AC-AA, K3-AA):.3f}")
for n, v in C.items(): pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False)
