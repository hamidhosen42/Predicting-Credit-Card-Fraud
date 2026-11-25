"""2026-11-24: plateau at 0.95568 (our K3, Areeb, Sriram). Areeb's move from AA points against ours (cos -0.66) yet scores the
same, so its part orthogonal to our move is a new direction. M1/M3: K3 + t x that orthogonal part; M2: K3/Areeb midpoint."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
L = lambda v: logit((rankdata(v) - 0.5) / len(v)); U = lambda v: (rankdata(v) - 0.5) / len(v)
S = "../submissions/files/"; N = "../banks_new/nov24/"
k = pd.read_csv(S + "K3_AA_mZ25c.csv"); ids = k.id.values
g = lambda p: L(pd.read_csv(p).set_index("id").loc[ids].is_fraud.values)
ZA = np.load("stack_oof/zones_test_all4.npy"); Zr = lambda x: U(U(x) - 2 * ZA)
K3, AA, AR = g(S + "K3_AA_mZ25c.csv"), g("../banks_new/nov23/goodpjw_567/submission.csv"), g(N + "areeb_568/submission.csv")
m, a = K3 - AA, AR - AA; o = a - m * np.dot(a, m) / np.dot(m, m)
print(f"orth part of Areeb move kept {np.linalg.norm(o) / np.linalg.norm(a):.3f}, rms {np.sqrt(np.mean(o ** 2)):.4f}")
C = {"M1_K3_ARo100": Zr(K3 + 1.0 * o), "M2_K3_AR_mid": Zr(0.5 * K3 + 0.5 * AR), "M3_K3_ARo50": Zr(K3 + 0.5 * o)}
for n, v in C.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(S + n + ".csv", index=False); print(n, "corr K3 %.7f" % np.corrcoef(v, U(K3))[0, 1])
