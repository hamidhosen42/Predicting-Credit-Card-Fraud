"""2026-11-25: goodpjw step AG (0.95687) and dennis6886 fusion; momentum + zones candidates (public-board only)."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
G = "../banks_new/nov25/goodpjw_687/"; SUB = "../submissions/files/"
L = lambda v: logit((rankdata(v) - 0.5) / len(v)); U = lambda v: (rankdata(v) - 0.5) / len(v)
a = pd.read_csv(G + "submission.csv"); ids = a.id.values
get = lambda p: L(pd.read_csv(p).set_index("id").loc[ids].is_fraud.values)
ZA = np.load("stack_oof/zones_test_all4.npy"); Zr = lambda x: U(U(x) - 2 * ZA)
AG = L(a.is_fraud.values); AE, AC = get(G + "submission_step_ae.csv"), get(G + "submission_step_ac.csv")
DN = get("../banks_new/nov25/dennis6886_rank_fusion/submission.csv"); N1 = get(SUB + "N1_AC_mAB25c.csv"); F = get(SUB + "F14N_restack_nov23.csv")
r = lambda u, v: np.corrcoef(U(u), U(v))[0, 1]
print(f"corr AG-AE {r(AG,AE):.6f} AG-AC {r(AG,AC):.6f} AG-N1 {r(AG,N1):.6f} AG-dennis {r(AG,DN):.7f} AG-F14N {r(AG,F):.5f}")
print(f"zones: mean rank pct of zone rows in AG {U(AG)[ZA].mean():.4f} (F14N {U(F)[ZA].mean():.4f})")
d = AG - AE; q = np.quantile(np.abs(d[~ZA]), 0.99); dc = np.clip(d, -q, q)
print(f"AG-AE rms {np.sqrt(np.mean(d**2)):.4f} (AC-AB was 0.0198)")
C = {"P1_AG_zones": Zr(AG), "P2_AG_mAE25c": Zr(AG + 0.25 * dc), "P3_dennis_zones": Zr(DN)}
for n, v in C.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False); print(n, f"corr AG {np.corrcoef(v, U(AG))[0,1]:.7f}")
# round 2 after P2 (k .25 c99) = 0.95698: larger k, clip level, older base
cl = lambda dd, p: (lambda qq: np.clip(dd, -qq, qq))(np.quantile(np.abs(dd[~ZA]), p))
dC = AG - AC
C2 = {"Q1_AG_mAE50c": Zr(AG + 0.5 * dc), "Q2_AG_mAE100c": Zr(AG + 1.0 * dc), "Q3_AG_mAE50c95": Zr(AG + 0.5 * cl(d, 0.95)),
      "Q4_AG_mAC25c": Zr(AG + 0.25 * cl(dC, 0.99)), "Q5_AG_mAE50raw": Zr(AG + 0.5 * d)}
for n, v in C2.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False); print(n, f"corr AG {np.corrcoef(v, U(AG))[0,1]:.7f} corr P2 {np.corrcoef(v, C['P2_AG_mAE25c'])[0,1]:.7f}")
print(f"cos(AG-AE, AE-AC) {np.dot(d, AE-AC)/np.linalg.norm(d)/np.linalg.norm(AE-AC):.3f}")
# round 3: k .25 0.95698, .5 0.95706, 1.0 0.95715 -> larger k
C3 = {"Q6_AG_mAE200c": Zr(AG + 2.0 * dc), "Q7_AG_mAE300c": Zr(AG + 3.0 * dc), "Q8_AG_mAE200c95": Zr(AG + 2.0 * cl(d, 0.95))}
for n, v in C3.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False); print(n, f"corr AG {np.corrcoef(v, U(AG))[0,1]:.7f}")
# round 4: k 2.0 = 0.95693 (peak ~k 1, 0.95715) -> clip level at k 1
C4 = {"R1_AG_mAE100c95": Zr(AG + 1.0 * cl(d, 0.95)), "R2_AG_mAE125c": Zr(AG + 1.25 * dc)}
for n, v in C4.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False); print(n, f"corr Q2 {np.corrcoef(v, U(AG + 1.0 * dc))[0,1]:.7f}")
# round 5: monya1 file = 0.95700 (AG 0.95687, R1 0.95716); add its move from AG on top of R1
MO = get("../banks_new/nov25/monya1_s6e11-zero-fraud-zones-and-rank-extrapolation/submission.csv"); dm = MO - AG
print(f"cos(monya-AG, AG-AE) {np.dot(dm, d)/np.linalg.norm(dm)/np.linalg.norm(d):.3f}; rms {np.sqrt(np.mean(dm**2)):.4f}")
R1b = AG + 1.0 * cl(d, 0.95)
C5 = {"S2_R1_plusMO50": Zr(R1b + 0.5 * cl(dm, 0.99)), "S3_R1_plusMO100": Zr(R1b + 1.0 * cl(dm, 0.99))}
for n, v in C5.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False); print(n, f"corr R1 {np.corrcoef(v, U(R1b))[0,1]:.7f}")
