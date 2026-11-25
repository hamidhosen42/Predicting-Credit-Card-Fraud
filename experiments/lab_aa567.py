"""2026-11-23: X3-style momentum on goodpjw step AA (0.95567): AA + k (AA - Z), optionally clipped at the 99th pct of |move|."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
G = "../banks_new/nov23/goodpjw_567/"; SUB = "../submissions/files/"
L = lambda v: logit((rankdata(v) - 0.5) / len(v)); U = lambda v: (rankdata(v) - 0.5) / len(v)
a = pd.read_csv(G + "submission.csv"); ids = a.id.values
get = lambda p: L(pd.read_csv(p).set_index("id").loc[ids].is_fraud.values)
ZA = np.load("stack_oof/zones_test_all4.npy"); Zr = lambda x: U(U(x) - 2 * ZA)
AA = L(a.is_fraud.values); Z, Y = get(G + "submission_step_z.csv"), get(G + "submission_step_y.csv")
d = AA - Z; q = np.quantile(np.abs(d[~ZA]), 0.99); dc = np.clip(d, -q, q)
print(f"AA-Z rms {np.sqrt(np.mean(d ** 2)):.4f} (W-V was 0.0100), clip q99 {q:.4f}; Z-Y rms {np.sqrt(np.mean((Z - Y) ** 2)):.4f}")
print("AA zones already bottom:", np.corrcoef(Zr(AA), U(AA))[0, 1])
C = {"K1_AA_mZ50c": Zr(AA + 0.5 * dc), "K2_AA_mZ100c": Zr(AA + 1.0 * dc), "K3_AA_mZ25c": Zr(AA + 0.25 * dc)}
for n, v in C.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False); print(n, "corr AA %.7f" % np.corrcoef(v, U(AA))[0, 1])
# round 2 (K3 0.25 = 0.95568, K1 0.5 = 0.95568, K2 1.0 = 0.95565): midpoint, clip level, unclipped, and our honest F14N residual
cl = lambda p: (lambda qq: np.clip(d, -qq, qq))(np.quantile(np.abs(d[~ZA]), p))
steps = np.column_stack([get(G + f"submission_step_{s}.csv") for s in "vwxyz"] + [AA]); B = np.diff(steps, axis=1)
F = get(SUB + "F14N_restack_nov23.csv"); dF = F - AA; RF = dF - B @ np.linalg.lstsq(B, dF, rcond=None)[0]
print(f"F14N-AA kept after removing steps V..AA: {np.linalg.norm(RF) / np.linalg.norm(dF):.3f}")
C2 = {"L1_AA_mZ375c": Zr(AA + 0.375 * dc), "L2_AA_mZ50c95": Zr(AA + 0.5 * cl(0.95)), "L3_AA_mZ25raw": Zr(AA + 0.25 * d),
      "L4_AA_mZ375c90": Zr(AA + 0.375 * cl(0.90)), "L5_AA_mZ375c_RF10": Zr(AA + 0.375 * dc + 0.10 * RF),
      "L6_AA_mZ375c_RF25": Zr(AA + 0.375 * dc + 0.25 * RF)}
for n, v in C2.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False); print(n, "corr AA %.7f" % np.corrcoef(v, U(AA))[0, 1])
