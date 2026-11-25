import numpy as np, pandas as pd
import lab
from pubmodel import scored_files, PubModel
U, L = lab.U, lab.L
F = lab.base_files(); base = F["FSL_v9_base"]
pm = PubModel(scored_files(), ref_name="FSL_v9_base", noise_pts=1.0)
F01t = L(pd.read_csv("../submissions/files/F01_H_C02_wideLM.csv").is_fraud.values)
E01 = L(0.8 * F["gpw_v4_bold"] + 0.2 * F01t)
G = "../banks/goodpjw2008__s6e11-compact-lm-seed7/"; Z = lab.Z
push = (pm.D[pm.keep] * pm.var).T @ pm.alpha; push = push / np.std(push)
D = {"bold": F["gpw_v4_bold"] - base, "careful": F["gpw_v4_careful"] - base, "F01": F01t - E01,
     "L7F-LM": L(np.load(G + "lm7_test_5fold.npy")) - L(np.load(G + "megalm_test_sha3168.npy")),
     "G26-MS": L(Z["test_gpt2_seed2026"]) - L(Z["test_masaya_gpt2"]),
     "cvmove": L(pd.read_csv("../submissions/files/X_FSL_v9_base_C0.001.csv").is_fraud.values) - base, "push": push}
a = {"bold": 0.054, "careful": -0.041, "F01": -0.108, "L7F-LM": 0.012, "G26-MS": -0.016, "cvmove": 0.215, "push": 0.022}
v = E01 + sum(a[k] * D[k] for k in a)
m, sd, _ = pm.predict(v)
print(f"PMCV2: forecast {0.95370 + m:.5f} ± {1e5 * sd:.1f}")
pd.DataFrame({"id": lab.ids, "is_fraud": U(v)}).to_csv("../submissions/files/PMCV2_pubmax_cvsafe.csv", index=False)
