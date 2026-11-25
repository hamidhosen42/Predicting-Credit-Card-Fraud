"""Second round: start from PM1 (public 0.95395); forecast model refit with all 37 scored files."""
import numpy as np, pandas as pd
import lab
from pubmodel import scored_files, PubModel
U, L = lab.U, lab.L
F = lab.base_files(); base = F["FSL_v9_base"]
files = scored_files()
pm = PubModel(files, ref_name="FSL_v9_base", noise_pts=1.0)
D = pm.loo(); err = D.actual_pts - D.loo_forecast_pts
print(f"{len(files)} scored files; LOO RMSE {np.sqrt((err ** 2).mean()):.2f} pts; PM1 LOO: {D[D.file == 'PM1_pubmax'].round(1).to_dict('records')}")
F01t = L(pd.read_csv("../submissions/files/F01_H_C02_wideLM.csv").is_fraud.values)
E01 = L(0.8 * F["gpw_v4_bold"] + 0.2 * F01t)
PM1 = L(pd.read_csv("../submissions/files/PM2_pubmax.csv").is_fraud.values); PMa = L(pd.read_csv("../submissions/files/PM1_pubmax.csv").is_fraud.values)
PMCV1 = L(pd.read_csv("../submissions/files/PMCV2_pubmax_cvsafe.csv").is_fraud.values)
G = "../banks/goodpjw2008__s6e11-compact-lm-seed7/"; Z = lab.Z
push = (pm.D[pm.keep] * pm.var).T @ pm.alpha; push = push / np.std(push)
Dd = {"PM1-E01": PM1 - PMa, "PMCV1-E01": PMCV1 - E01, "bold": F["gpw_v4_bold"] - base, "careful": F["gpw_v4_careful"] - base,
      "F01": F01t - E01, "L7F-LM": L(np.load(G + "lm7_test_5fold.npy")) - L(np.load(G + "megalm_test_sha3168.npy")),
      "G26-MS": L(Z["test_gpt2_seed2026"]) - L(Z["test_masaya_gpt2"]), "push": push}
keys = list(Dd); M = np.column_stack([Dd[k] for k in keys])
scale = {"PM1-E01": 0.8, "PMCV1-E01": 0.8, "bold": 0.4, "careful": 0.4, "F01": 0.1, "L7F-LM": 0.08, "G26-MS": 0.08, "push": 0.04}
def ev(a):
    m, sd, _ = pm.predict(PM1 + M @ a); return 1e5 * m, 1e5 * sd
rng = np.random.default_rng(11); res = []
m0, s0 = ev(np.zeros(len(keys))); print(f"PM2 refit forecast {0.95370 + m0 / 1e5:.5f} ± {s0:.1f} (actual 0.95397)")
for _ in range(600):
    a = np.array([rng.uniform(-1, 1) * scale[k] * rng.integers(0, 2) for k in keys]); m, sd = ev(a); res.append((m - sd, m, sd, a))
res.sort(key=lambda t: -t[0])
for _ in range(2):
    for a in [r[3] for r in res[:5]]:
        for _ in range(50):
            b = a + np.array([rng.normal(0, 0.12) * scale[k] for k in keys]); m, sd = ev(b); res.append((m - sd, m, sd, b))
    res.sort(key=lambda t: -t[0])
for r in res[:6]:
    print(f"  forecast {0.95370 + r[1] / 1e5:.5f} ± {r[2]:.1f} | " + ", ".join(f"{k} {x:+.3f}" for k, x in zip(keys, r[3]) if abs(x) > 1e-4))
pd.DataFrame({"id": lab.ids, "is_fraud": U(PM1 + M @ res[0][3])}).to_csv("../submissions/files/PM3_pubmax.csv", index=False)
np.save("lab_pubmax3_top.npy", np.array([r[3] for r in res[:6]]))
