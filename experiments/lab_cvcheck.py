"""OOF CV (vs E01) of PM2 candidates, expressed in base directions that have OOF counterparts (push -> 0)."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import lab
U, L, y, f = lab.U, lab.L, lab.y, lab.f
F = lab.base_files(); base = F["FSL_v9_base"]
def fr(v):
    o = np.zeros(len(v))
    for k in range(5): o[f == k] = (rankdata(v[f == k]) - 0.5) / (f == k).sum()
    return logit(o)
F01o = 0.5 * fr(np.load("stack_oof/C02_shiftall_C0.005.npy")) + 0.5 * fr(lab.BO[lab.WIDE].values)
rb, _ = lab.replay(base); rbold, _ = lab.replay(F["gpw_v4_bold"]); rcare, _ = lab.replay(F["gpw_v4_careful"])
cvm_t = L(pd.read_csv("../submissions/files/X_FSL_v9_base_C0.001.csv").is_fraud.values); rcvm, _ = lab.replay(cvm_t)
E01o = 0.8 * rbold + 0.2 * F01o
G = "../banks/goodpjw2008__s6e11-compact-lm-seed7/"; Z = lab.Z
DO = {"bold": rbold - rb, "careful": rcare - rb, "F01": F01o - E01o,
      "L7F-LM": L(np.load(G + "lm7_oof_5fold.npy")) - L(np.load(G + "megalm_oof_sha181c.npy")),
      "G26-MS": L(Z["oof_gpt2_seed2026"]) - L(Z["oof_masaya_gpt2"]), "cvmove": rcvm - rb, "push": np.zeros(len(y))}
k1 = ["bold", "careful", "F01", "L7F-LM", "G26-MS", "cvmove", "push"]
a_pm1 = np.load("lab_pubmax_top.npy")[0]
a_pmcv1 = np.array([0.139, 0.041, -0.041, -0.006, 0.009, 0.043, 0.012])      # printed coefficients of PMCV1
k2 = ["PM1-E01", "PMCV1-E01", "bold", "careful", "F01", "L7F-LM", "G26-MS", "push"]
def to_k1(b):                                        # PM2 = E01 + a_pm1 + b0*a_pm1 + b1*a_pmcv1 + remaining terms
    v = (1 + b[0]) * a_pm1 + b[1] * a_pmcv1
    for j, k in enumerate(k2[2:]):
        v[k1.index(k)] += b[2 + j]
    return v
fa = lambda o: np.array([roc_auc_score(y[f == j], o[f == j]) for j in range(5)])
E = fa(E01o)
for nm, a in [("PM1", a_pm1), ("PMCV1", a_pmcv1)] + [(f"PM2 cand {i}", to_k1(b)) for i, b in enumerate(np.load("lab_pubmax2_top.npy")[:4])]:
    cv = 1e5 * (fa(E01o + np.column_stack([DO[k] for k in k1]) @ a) - E)
    print(f"{nm:12s} CV vs E01 {cv.mean():+.1f} ({int((cv > 0).sum())}/5)")
