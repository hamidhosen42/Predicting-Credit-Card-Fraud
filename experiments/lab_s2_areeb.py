"""2026-11-26: S2 (0.95724) + component of Areeb's move (vs AG) orthogonal to our AG-AE momentum and monya1 move. Public-only."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
SUB = "../submissions/files/"; ids = pd.read_csv("../data/sample_submission.csv").id.values
L = lambda v: logit((rankdata(v) - .5) / len(v)); U = lambda v: (rankdata(v) - .5) / len(v)
g = lambda p: L(pd.read_csv(p).set_index("id").loc[ids].is_fraud.values)
ZA = np.load("stack_oof/zones_test_all4.npy"); Zr = lambda x: U(U(x) - 2 * ZA)
AG = g("../banks_new/nov25/goodpjw_687/submission.csv"); AE = g("../banks_new/nov25/goodpjw_687/submission_step_ae.csv")
MO = g("../banks_new/nov25/monya1_s6e11-zero-fraud-zones-and-rank-extrapolation/submission.csv"); AR = g("../banks_new/nov26/areeb_687/submission.csv")
cl = lambda dd, p: (lambda qq: np.clip(dd, -qq, qq))(np.quantile(np.abs(dd[~ZA]), p))
base = AG + 1.0 * cl(AG - AE, 0.95) + 0.5 * cl(MO - AG, 0.99)          # = S2 before zone push
B = np.column_stack([AG - AE, MO - AG]); da = AR - AG; R = da - B @ np.linalg.lstsq(B, da, rcond=None)[0]
print(f"Areeb move kept after removing our + monya directions: {np.linalg.norm(R)/np.linalg.norm(da):.3f}")
for n, lam in (("T1_S2_ARo50", 0.5), ("T2_S2_ARo100", 1.0)):
    v = Zr(base + lam * cl(R, 0.99)); pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False)
    print(n, f"corr S2 {np.corrcoef(v, Zr(base))[0,1]:.7f}")
# U: long-trend AG-AC component orthogonal to (AG-AE, MO-AG, AR-AG), on top of T1
AC = g("../banks_new/nov25/goodpjw_687/submission_step_ac.csv"); t1 = base + 0.5 * cl(R, 0.99)
B3 = np.column_stack([AG - AE, MO - AG, AR - AG]); dl = AG - AC; RL = dl - B3 @ np.linalg.lstsq(B3, dl, rcond=None)[0]
print(f"AG-AC kept after removing used dirs: {np.linalg.norm(RL)/np.linalg.norm(dl):.3f}")
for n, lam in (("U1_T1_trendAC50", 0.5), ("U2_T1_trendAC100", 1.0)):
    v = Zr(t1 + lam * cl(RL, 0.99)); pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False)
    print(n, f"corr T1 {np.corrcoef(v, Zr(t1))[0,1]:.7f}")
# U1 (0.5) 0.95747, U2 (1.0) 0.95761 -> larger lambda; longer trend from AA
for n, lam in (("U3_T1_trendAC150", 1.5), ("U4_T1_trendAC200", 2.0)):
    v = Zr(t1 + lam * cl(RL, 0.99)); pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False); print(n, "ok")
AA = g("../banks_new/nov25/goodpjw_687/submission_step_aa.csv"); da2 = AG - AA; RA = da2 - B3 @ np.linalg.lstsq(B3, da2, rcond=None)[0]
print(f"AG-AA kept: {np.linalg.norm(RA)/np.linalg.norm(da2):.3f}; cos(RA, RL) {np.dot(RA, RL)/np.linalg.norm(RA)/np.linalg.norm(RL):.3f}")
v = Zr(t1 + 1.0 * cl(RA, 0.99)); pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + "V1_T1_trendAA100.csv", index=False); print("V1 ok")
# W: around U3 (1.5x AC-trend = 0.95764): lambda 1.25; + AA-trend residual orth to RL; clip q95
RA2 = RA - RL * (np.dot(RA, RL) / np.dot(RL, RL))
W = {"W1_T1_trendAC125": Zr(t1 + 1.25 * cl(RL, 0.99)), "W2_U3_plusAAorth50": Zr(t1 + 1.5 * cl(RL, 0.99) + 0.5 * cl(RA2, 0.99)),
     "W3_T1_trendAC150c95": Zr(t1 + 1.5 * cl(RL, 0.95))}
u3 = Zr(t1 + 1.5 * cl(RL, 0.99))
for n, v in W.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False); print(n, f"corr U3 {np.corrcoef(v, u3)[0,1]:.7f}")
