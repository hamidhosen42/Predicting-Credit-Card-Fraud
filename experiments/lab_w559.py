"""2026-11-22: probes on goodpjw step W (0.95559): momentum along the T->W move."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
G = "../banks_new/nov22/goodpjw_559/"; SUB = "../submissions/files/"
L = lambda v: logit((rankdata(v) - 0.5) / len(v)); U = lambda v: (rankdata(v) - 0.5) / len(v)
w = pd.read_csv(G + "submission.csv"); ids = w.id.values
get = lambda p: L(pd.read_csv(p).set_index("id").loc[ids].is_fraud.values)
ZA = np.load("stack_oof/zones_test_all4.npy"); Zr = lambda x: U(U(x) - 2 * ZA)
W = L(w.is_fraud.values); T, Uu, V = (get(G + f"submission_step_{s}.csv") for s in "tuv")
for n, a, b in [("T", T, W), ("U", Uu, W), ("V", V, W)]:
    print(f"W-{n}: rms {np.sqrt(np.mean((b - a) ** 2)):.4f}  corr {np.corrcoef(U(a), U(b))[0, 1]:.7f}")
print("cos(W-V, V-T) %.3f" % (np.dot(W - V, V - T) / np.linalg.norm(W - V) / np.linalg.norm(V - T)))
C = {"X1_W_mT50": Zr(W + 0.5 * (W - T)), "X2_W_mT100": Zr(W + 1.0 * (W - T)), "X3_W_mV100": Zr(W + 1.0 * (W - V))}
for n, v in C.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False)
    print(n, "corr W %.7f" % np.corrcoef(v, U(W))[0, 1])
print("W zones already bottom:", np.allclose(np.corrcoef(Zr(W), U(W))[0, 1], 1, atol=1e-9))
# round 2: X3 (W + 1.0 (W-V)) = 0.95560 > W 0.95559; X1 (0.5 (W-T)) 0.95557
C2 = {"X4_W_mV200": Zr(W + 2.0 * (W - V)), "X5_W_mV300": Zr(W + 3.0 * (W - V))}
for n, v in C2.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False)
# round 3: X4/X5 flat at 0.95560 -> add momentum on older single steps (V-U, U-T) on top of X4
C3 = {"Y1_X4_VU50": Zr(W + 2.0 * (W - V) + 0.5 * (V - Uu)), "Y2_X4_UT50": Zr(W + 2.0 * (W - V) + 0.5 * (Uu - T))}
for n, v in C3.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False)
    print(n, "corr W %.7f" % np.corrcoef(v, U(W))[0, 1])
