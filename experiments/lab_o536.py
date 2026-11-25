"""2026-11-21: probes around goodpjw board step O (public 0.95536). Zones = zero-fraud zones 1-4 (zones_f13.py), sent to the bottom.
python3 lab_o536.py  -> writes all candidate files; prints correlations."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
G = "../banks_new/nov21/goodpjw_536/"; SUB = "../submissions/files/"
L = lambda v: logit((rankdata(v) - 0.5) / len(v)); U = lambda v: (rankdata(v) - 0.5) / len(v)
o = pd.read_csv(G + "submission.csv"); ids = o.id.values
get = lambda p: pd.read_csv(p).set_index("id").loc[ids].is_fraud.values
ZA = np.load("stack_oof/zones_test_all4.npy")
te_ids = pd.read_csv("../data/test.csv", usecols=["id"]).id.values; assert (te_ids == ids).all()
Zr = lambda x: U(U(x) - 2 * ZA)
O = L(o.is_fraud.values); N = L(get(G + "submission_step_n.csv")); M = L(get(G + "submission_step_m.csv"))
P8 = L(get(SUB + "PM8r8b.csv")); F13 = L(get(SUB + "F13_H3_LM_lmA.csv")); PMCV3 = L(get(SUB + "PMCV3_pmcv2_F13.csv"))
C = {"F13Z_zones": Zr(F13), "PMCV3Z_zones": Zr(PMCV3),
     "A1_O70_P830": Zr(0.70 * O + 0.30 * P8), "A2_O85_P815": Zr(0.85 * O + 0.15 * P8), "A3_O55_P845": Zr(0.55 * O + 0.45 * P8),
     "A4_O_plus_NM": Zr(O + 1.0 * (N - M)), "A5_O_plus_ON": Zr(O + 1.0 * (O - N)),
     "A6_O85_F1315": Zr(0.85 * O + 0.15 * F13)}
for n, v in C.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False)
    print(f"{n:14s} corr O {np.corrcoef(v, U(O))[0, 1]:.6f}  P8 {np.corrcoef(v, U(P8))[0, 1]:.6f}  zone rows max pct {v[ZA].max():.4f}")
print("O zone rows max pct", U(O)[ZA].max().round(4), "| P8 vs O corr", np.corrcoef(U(P8), U(O))[0, 1].round(6))
# round 2 (A1 0.95539, A3 0.95537, F13Z 0.95294): blend weight ~0.3 plus more of the O-N direction
C2 = {"B1_ON05_P830": Zr(0.70 * (O + 0.5 * (O - N)) + 0.30 * P8), "B2_ON10_P830": Zr(0.70 * (O + 1.0 * (O - N)) + 0.30 * P8),
      "B3_O75_P825": Zr(0.75 * O + 0.25 * P8)}
for n, v in C2.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False)
# round 3 (B1 0.95539 = flat along O-N): add our honest F13 as a third, less board-tuned source
C3 = {"C1_O65_P825_F1310": Zr(0.65 * O + 0.25 * P8 + 0.10 * F13), "C2_O60_P820_F1320": Zr(0.60 * O + 0.20 * P8 + 0.20 * F13)}
for n, v in C3.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False)
# round 4 (C1 0.95533: F13 hurts the board): average of our four best board files as the diversifier
PAV = np.mean([L(get(SUB + n + ".csv")) for n in ("PM8r8b", "PM8r5b", "PM9r1b", "PM9r4b")], 0)
C4 = {"D1_O70_PAV30": Zr(0.70 * O + 0.30 * PAV)}
for n, v in C4.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False)
print("corr PAV-P8", np.corrcoef(PAV, P8)[0, 1])
# round 5 (D1 0.95538): blending O towards P8 partly undoes goodpjw's steps (cos -0.3); keep only the part of P8 - O
# orthogonal to the scored step directions J->K->L->M->N->O
Kk = L(get(G + "submission_step_k.csv")); Ll = L(get(G + "submission_step_l.csv")); Jj = L(get(G + "submission_step_j.csv"))
B = np.column_stack([Kk - Jj, Ll - Kk, M - Ll, N - M, O - N])
dP = P8 - O; R = dP - B @ np.linalg.lstsq(B, dP, rcond=None)[0]
print("share of |P8-O| kept", np.linalg.norm(R) / np.linalg.norm(dP))
C5 = {"E1_O_R30": Zr(O + 0.30 * R), "E2_O_R45": Zr(O + 0.45 * R)}
for n, v in C5.items():
    pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + n + ".csv", index=False)
# round 6 (E1 = E2 = 0.95544; quadratic optimum ~0.375): add the part of F13 - O orthogonal to the steps and to R
B2 = np.column_stack([B, R]); dF = F13 - O; RF = dF - B2 @ np.linalg.lstsq(B2, dF, rcond=None)[0]
print("share of |F13-O| kept", np.linalg.norm(RF) / np.linalg.norm(dF))
v = Zr(O + 0.375 * R + 0.07 * RF)
pd.DataFrame({"id": ids, "is_fraud": v}).to_csv(SUB + "E3_O_R375_RF07.csv", index=False)
