"""2026-11-22: E1 trick on goodpjw board step T (0.95553). R2 = part of (our file - T) orthogonal to every scored step J..T."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
G = "../banks_new/nov22/goodpjw_553/"; SUB = "../submissions/files/"
L = lambda v: logit((rankdata(v) - 0.5) / len(v)); U = lambda v: (rankdata(v) - 0.5) / len(v)
t = pd.read_csv(G + "submission.csv"); ids = t.id.values
get = lambda p: L(pd.read_csv(p).set_index("id").loc[ids].is_fraud.values)
ZA = np.load("stack_oof/zones_test_all4.npy"); Zr = lambda x: U(U(x) - 2 * ZA)
T = L(t.is_fraud.values)
S = [get(G + f"submission_step_{s}.csv") for s in "jklmnopqrs"] + [T]
B = np.column_stack([S[i + 1] - S[i] for i in range(len(S) - 1)])
def orth(v, B):
    d = v - T; return d - B @ np.linalg.lstsq(B, d, rcond=None)[0], d
src = {n: get(SUB + n + ".csv") for n in ("PM8r8b", "PM9r1b", "PM9r4b", "F13Z_zones", "PMCV3Z_zones")}
R = {}
for n, v in src.items():
    r, d = orth(v, B); R[n] = r
    print(f"{n:13s} kept {np.linalg.norm(r) / np.linalg.norm(d):.3f}  rms {np.sqrt(np.mean(r ** 2)):.4f}")
R8 = R["PM8r8b"]
# second source orthogonal to the steps and to R8
B2 = np.column_stack([B, R8])
for n in ("PM9r1b", "F13Z_zones"):
    r, d = orth(src[n], B2); print(f"{n} orth to steps+R8: kept {np.linalg.norm(r) / np.linalg.norm(d):.3f}")
RF = orth(src["F13Z_zones"], B2)[0]
C = {"U1_T_R8_30": Zr(T + 0.30 * R8), "U2_T_R8_30_RF10": Zr(T + 0.30 * R8 + 0.10 * RF), "U3_T_R8_45": Zr(T + 0.45 * R8),
     "U4_T_R8_15": Zr(T + 0.15 * R8), "U5_T_R8_30_RF20": Zr(T + 0.30 * R8 + 0.20 * RF)}
for n, v in C.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False)
    print(n, "corr T %.6f" % np.corrcoef(v, U(T))[0, 1])
# round 2 (U1 0.95551 < T 0.95553: R8 used up by goodpjw's steps R/T)
C2 = {"V1_T_RF10": Zr(T + 0.10 * RF), "V2_T_RC15": Zr(T + 0.15 * orth(src["PMCV3Z_zones"], B2)[0])}
for n, v in C2.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False)
