"""Nov 29: Areeb 0.95794 base + orth components (our AD2, dennis) + zones v2 + honest (F17Z) ordering inside zones. Public-only except zone-internal order."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
ids = pd.read_csv("../data/sample_submission.csv").id.values; SUB = "../submissions/files/"; N = "../banks_new/nov29/"
U = lambda v: (rankdata(v) - .5) / len(v); L = lambda v: logit(U(v)); g = lambda p: L(pd.read_csv(p).set_index("id").loc[ids].is_fraud.values)
Z2 = np.load("stack_oof/zones_test_v2.npy"); cl = lambda dd, p: (lambda qq: np.clip(dd, -qq, qq))(np.quantile(np.abs(dd[~Z2]), p))
F17 = U(g(SUB + "F17Z_F14N_zonesV2.csv"))
def Zh(x):   # zones v2 to bottom; inside zones order by honest F17Z
    r = U(x); r[Z2] = -2 + F17[Z2]; return U(r)
AG = g("../banks_new/nov25/goodpjw_687/submission.csv"); A94 = g(N + "areebbb_s6e11-which-signals-rank-fraud-lb-0-95794/submission.csv")
A79 = g("../banks_new/nov28/areebbb_s6e11-which-signals-rank-fraud-lb-0-95779/submission.csv"); AD2 = g(SUB + "AD2_AC1_monya28_50.csv")
DN = g(N + "dennis6886_s6e11-fraud-signal-rank-fusion-four-refinements/submission.csv"); RB = g(N + "rishabhbafnaiiitd_s6e11-beginner-to-sota-guide-lb-0-95794/submission.csv")
da = A94 - AG; o = lambda v: v - da * (np.dot(v, da) / np.dot(da, da))
cos = lambda a, b: np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)
RAD, RDN = o(AD2 - AG), o(DN - AG)
print(f"corr A94-AD2 {np.corrcoef(A94, AD2)[0,1]:.6f}; corr A94-rishabh {np.corrcoef(A94, RB)[0,1]:.7f}; AD2 orth kept {np.linalg.norm(RAD)/np.linalg.norm(AD2-AG):.3f}; dennis orth kept {np.linalg.norm(RDN)/np.linalg.norm(DN-AG):.3f}; cos(RAD,RDN) {cos(RAD,RDN):.3f}")
print(f"Areeb step 79->94 cos with A94-AG {cos(A94-A79, da):.3f}")
C = {"AE1_A94_zh": A94, "AE2_A94_AD2o50": A94 + 0.5 * cl(RAD, .99), "AE3_A94_AD2o100": A94 + 1.0 * cl(RAD, .99),
     "AE4_A94_AD2o50_DNo50": A94 + 0.5 * cl(RAD, .99) + 0.5 * cl(RDN - RAD * (np.dot(RDN, RAD) / np.dot(RAD, RAD)), .99),
     "AE5_A94_step50": A94 + 0.5 * cl(A94 - A79, .99)}
for n, v in C.items():
    z = Zh(v); pd.DataFrame({"id": ids, "is_fraud": z}).to_csv(SUB + n + ".csv", index=False); print(n, f"corr A94 {np.corrcoef(z, U(A94))[0,1]:.7f}")
# AF: probes around AE2 (0.95795); AF2 = same base with v1 zones only (public check of v2 zone additions)
ZA = np.load("stack_oof/zones_test_all4.npy")
def Zh1(x):
    r = U(x); r[ZA] = -2 + F17[ZA]; return U(r)
base2 = A94 + 0.5 * cl(RAD, .99); db = base2 - AG; ob = lambda v: v - db * (np.dot(v, db) / np.dot(db, db))
AE = g("../banks_new/nov25/goodpjw_687/submission_step_ae.csv"); MO2 = g("../banks_new/nov28/monya1_s6e11-zero-fraud-zones-and-rank-extrapolation/submission.csv")
F = {"AF1_AE2_astep50": Zh(base2 + 0.5 * cl(ob(A94 - A79), .99)), "AF2_AE2_v1zones": Zh1(base2), "AF3_AE2_mom25": Zh(base2 + 0.25 * cl(ob(AG - AE), .99)),
     "AF4_AE2_monya50": Zh(base2 + 0.5 * cl(ob(MO2 - AG), .99)), "AF5_AE2_scale90": Zh(base2 - 0.10 * cl(db, .99))}
for n, z in F.items():
    pd.DataFrame({"id": ids, "is_fraud": z}).to_csv(SUB + n + ".csv", index=False); print(n, f"corr AE2 {np.corrcoef(z, Zh(base2))[0,1]:.7f}")
