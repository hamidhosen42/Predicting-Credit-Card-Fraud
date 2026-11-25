"""Submission wave 1 (2026-11-14): swap the honest part F01 -> F13 inside the hedge files, forecast public, check CV.
  E11   = 0.8 goodpjw v4 bold + 0.2 F13            (E01 with F13 in place of F01)
  PMCV3 = PMCV2 + c (F13 - F01), c = F01's effective weight inside PMCV2 (0.2 * (1 + 0.108) - 0.108)
CV columns are OOF AUC deltas (bold/careful replayed onto members, honest parts nested), same method as lab_cvcheck.py."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import lab
from pubmodel import scored_files, PubModel
U, L, y, f = lab.U, lab.L, lab.y, lab.f
SUB = "../submissions/files/"
rd = lambda n: L(pd.read_csv(SUB + n + ".csv").is_fraud.values)


def fr(v):
    o = np.zeros(len(v))
    for k in range(5):
        o[f == k] = (rankdata(v[f == k]) - 0.5) / (f == k).sum()
    return logit(o)


fa = lambda o: np.array([roc_auc_score(y[f == j], o[f == j]) for j in range(5)])
F = lab.base_files(); base = F["FSL_v9_base"]
files = scored_files() + [("PM3_pubmax", pd.read_csv(SUB + "PM3_pubmax.csv").is_fraud.values, .95404)]
pm = PubModel(files, ref_name="FSL_v9_base", noise_pts=1.0)

# ---- test side
F01t, F13t, F11t = rd("F01_H_C02_wideLM"), rd("F13_H3_LM_lmA"), rd("F11_H_LM_lmA")
E01t = L(0.8 * F["gpw_v4_bold"] + 0.2 * F01t)
E11t = L(0.8 * F["gpw_v4_bold"] + 0.2 * F13t)
c = 0.2 * (1 + 0.108) - 0.108
PMCV2t = rd("PMCV2_pubmax_cvsafe")
PMCV3t = PMCV2t + c * (F13t - F01t)

# ---- OOF side
DD = "../banks_new/kout__dhananjayk2609__s6e11-fraud-part-3-final-blend-lb-0-953/oof/"
W_o = fr(lab.BO[lab.WIDE].values); C02_o = fr(np.load("stack_oof/C02_shiftall_C0.005.npy"))
r1_o = fr(np.load("stack_oof/C04_pool_with_LM_lmA.npy")); D_o = fr(np.load(DD + "18_wide_stack_oof.npy"))
F01o, F13o, F11o = 0.5 * C02_o + 0.5 * W_o, (r1_o + W_o + D_o) / 3, 0.5 * r1_o + 0.5 * W_o
rb, _ = lab.replay(base); rbold, _ = lab.replay(F["gpw_v4_bold"]); rcare, _ = lab.replay(F["gpw_v4_careful"])
rcvm, _ = lab.replay(rd("X_FSL_v9_base_C0.001"))
E01o = 0.8 * rbold + 0.2 * F01o
E11o = 0.8 * rbold + 0.2 * F13o
G = "../banks/goodpjw2008__s6e11-compact-lm-seed7/"; Z = lab.Z
DO = {"bold": rbold - rb, "careful": rcare - rb, "F01": F01o - E01o,
      "L7F-LM": L(np.load(G + "lm7_oof_5fold.npy")) - L(np.load(G + "megalm_oof_sha181c.npy")),
      "G26-MS": L(Z["oof_gpt2_seed2026"]) - L(Z["oof_masaya_gpt2"]), "cvmove": rcvm - rb}
a2 = {"bold": 0.054, "careful": -0.041, "F01": -0.108, "L7F-LM": 0.012, "G26-MS": -0.016, "cvmove": 0.215}
PMCV2o = E01o + sum(a2[k] * DO[k] for k in a2)
PMCV3o = PMCV2o + c * (F13o - F01o)
E = fa(E01o)

out = {}
for nm, vt, vo in [("F13_H3_LM_lmA", F13t, F13o), ("F11_H_LM_lmA", F11t, F11o), ("F01_H_C02_wideLM", F01t, F01o),
                   ("E01 (bold+F01)", E01t, E01o), ("E11_bold_F13_0.2", E11t, E11o),
                   ("PMCV2 (public 0.95392)", PMCV2t, PMCV2o), ("PMCV3_pmcv2_F13", PMCV3t, PMCV3o)]:
    m, sd, _ = pm.predict(vt)
    cv = 1e5 * (fa(vo) - E)
    print(f"{nm:24s} public forecast {0.95370 + m:.5f} ± {1e5 * sd:.1f} | CV vs E01 {cv.mean():+6.1f} ({int((cv > 0).sum())}/5)", flush=True)
    out[nm] = vt
for nm in ("E11_bold_F13_0.2", "PMCV3_pmcv2_F13"):
    pd.DataFrame({"id": lab.ids, "is_fraud": U(out[nm])}).to_csv(SUB + nm + ".csv", index=False)
    print("wrote", nm)
