"""Nov 28: new public files (Areeb 0.95779, mzishran AG continuation, monya1 update) -> components orthogonal to Z4-AG, on top of Z4 (0.95769)."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
ids = pd.read_csv("../data/sample_submission.csv").id.values; SUB = "../submissions/files/"; N = "../banks_new/nov28/"
L = lambda v: logit((rankdata(v) - .5) / len(v)); U = lambda v: (rankdata(v) - .5) / len(v); g = lambda p: L(pd.read_csv(p).set_index("id").loc[ids].is_fraud.values)
ZA = np.load("stack_oof/zones_test_all4.npy"); Zr = lambda x: U(U(x) - 2 * ZA)
cl = lambda dd, p: (lambda qq: np.clip(dd, -qq, qq))(np.quantile(np.abs(dd[~ZA]), p))
AG = g("../banks_new/nov25/goodpjw_687/submission.csv"); Z4 = g(SUB + "Z4_Y1_mom.csv"); dz = Z4 - AG
o = lambda v: v - dz * (np.dot(v, dz) / np.dot(dz, dz))
A79 = g(N + "areebbb_s6e11-which-signals-rank-fraud-lb-0-95779/submission.csv"); A53 = g("../banks_new/nov27/areebbb_s6e11-which-signals-rank-fraud-lb-0-95753/submission.csv")
MZ = g(N + "mzishran_credit-card-fraud-stronger-step-ag-continuation/submission.csv"); MO2 = g(N + "monya1_s6e11-zero-fraud-zones-and-rank-extrapolation/submission.csv")
RA, RM, RS = o(A79 - AG), o(MZ - AG), o(A79 - A53)
cos = lambda a, b: np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)
print(f"cos(RA,RM) {cos(RA,RM):.3f} cos(RA, Areeb step) {cos(RA,RS):.3f}")
C = {"AA1_Z4_areeb79_50": Z4 + 0.5 * cl(RA, .99), "AA2_Z4_areeb79_100": Z4 + 1.0 * cl(RA, .99), "AA3_Z4_mzish_50": Z4 + 0.5 * cl(RM, .99),
     "AA4_Z4_areebstep_100": Z4 + 1.0 * cl(RS, .99), "AA5_Z4_areeb79_mzish_50": Z4 + 0.5 * cl(RA, .99) + 0.5 * cl(o(MZ - AG) - RA * (np.dot(RM, RA) / np.dot(RA, RA)), .99)}
for n, v in C.items():
    z = Zr(v); pd.DataFrame({"id": ids, "is_fraud": z}).to_csv(SUB + n + ".csv", index=False); print(n, f"corr Z4 {np.corrcoef(z, U(Z4))[0,1]:.7f}")
# AA1 .5 0.95782, AA2 1.0 0.95787, AA5 (+mzish .5) 0.95781 -> larger Areeb lambda
for n, lam in (("AA6_Z4_areeb79_150", 1.5), ("AA7_Z4_areeb79_200", 2.0), ("AA8_Z4_areeb79_300", 3.0)):
    z = Zr(Z4 + lam * cl(RA, .99)); pd.DataFrame({"id": ids, "is_fraud": z}).to_csv(SUB + n + ".csv", index=False); print(n, f"corr Z4 {np.corrcoef(z, U(Z4))[0,1]:.7f}")
# AB: monya1 Nov 28 update - component orthogonal to AA2-AG
AA2 = g(SUB + "AA2_Z4_areeb79_100.csv"); d2 = AA2 - AG; o2 = lambda v: v - d2 * (np.dot(v, d2) / np.dot(d2, d2))
RMO = o2(MO2 - AG); RMZ = o2(MZ - AG)
print(f"monya update new-part kept {np.linalg.norm(RMO)/np.linalg.norm(MO2-AG):.3f}; cos(RMO,RMZ) {cos(RMO,RMZ):.3f}")
for n, v in (("AB1_AA2_monya28_50", AA2 + 0.5 * cl(RMO, .99)), ("AB2_AA2_monya28_100", AA2 + 1.0 * cl(RMO, .99)), ("AB3_AA2_mzish_100", AA2 + 1.0 * cl(RMZ, .99))):
    z = Zr(v); pd.DataFrame({"id": ids, "is_fraud": z}).to_csv(SUB + n + ".csv", index=False); print(n, f"corr AA2 {np.corrcoef(z, U(AA2))[0,1]:.7f}")
# mzishran "beyond 1.60" file
import os
p = "../banks_new/nov28/mzishran_beyond160/submission.csv"
if os.path.exists(p):
    MB = g(p); RMB = o2(MB - AG); print(f"beyond160: corr AA2 {np.corrcoef(MB, AA2)[0,1]:.6f} kept {np.linalg.norm(RMB)/np.linalg.norm(MB-AG):.3f} cos(RMB,RMZ) {cos(RMB,RMZ):.3f}")
    for n, v in (("AB4_AA2_mzb160_50", AA2 + 0.5 * cl(RMB, .99)), ("AB5_AA2_mzb160_100", AA2 + 1.0 * cl(RMB, .99))):
        z = Zr(v); pd.DataFrame({"id": ids, "is_fraud": z}).to_csv(SUB + n + ".csv", index=False); print(n, f"corr AA2 {np.corrcoef(z, U(AA2))[0,1]:.7f}")
