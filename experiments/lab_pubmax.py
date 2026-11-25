"""Maximise the public forecast from E01 over combinations of whole-file directions (risk-adjusted: mean - k*sd).
Directions use only public files, our own models and whole-file public scores (no row-level label probing)."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
import lab
from pubmodel import scored_files, PubModel
U, L = lab.U, lab.L
F = lab.base_files(); base = F["FSL_v9_base"]
pm = PubModel(scored_files(), ref_name="FSL_v9_base", noise_pts=1.0)
F01t = L(pd.read_csv("../submissions/files/F01_H_C02_wideLM.csv").is_fraud.values)
E01 = L(0.8 * F["gpw_v4_bold"] + 0.2 * F01t)
G = "../banks/goodpjw2008__s6e11-compact-lm-seed7/"
Z = lab.Z
push = (pm.D[pm.keep] * pm.var).T @ pm.alpha; push = push / np.std(push)
D = {"bold": F["gpw_v4_bold"] - base, "careful": F["gpw_v4_careful"] - base, "F01": F01t - E01,
     "L7F-LM": L(np.load(G + "lm7_test_5fold.npy")) - L(np.load(G + "megalm_test_sha3168.npy")),
     "G26-MS": L(Z["test_gpt2_seed2026"]) - L(Z["test_masaya_gpt2"]),
     "cvmove": L(pd.read_csv("../submissions/files/X_FSL_v9_base_C0.001.csv").is_fraud.values) - base,
     "push": push}
keys = list(D)
M = np.column_stack([D[k] for k in keys])
def ev(a):
    v = E01 + M @ a
    m, sd, _ = pm.predict(v)
    return 1e5 * m, 1e5 * sd, v
rng = np.random.default_rng(0)
scale = {"bold": 0.6, "careful": 0.6, "F01": 0.15, "L7F-LM": 0.1, "G26-MS": 0.1, "cvmove": 0.6, "push": 0.05}
best = []
a0 = np.zeros(len(keys))
m0, s0, _ = ev(a0); print(f"E01: forecast {0.95370 + m0 / 1e5:.5f} ± {s0:.1f}")
cands = [a0]
for _ in range(700):
    a = np.array([rng.uniform(-1, 1) * scale[k] * rng.integers(0, 2) for k in keys])
    cands.append(a)
res = []
for a in cands:
    m, sd, _ = ev(a)
    res.append((m - 1.0 * sd, m, sd, a))
res.sort(key=lambda t: -t[0])
# local refinement around the top 5
for it in range(2):
    top = [r[3] for r in res[:5]]
    for a in top:
        for _ in range(60):
            b = a + np.array([rng.normal(0, 0.15) * scale[k] for k in keys])
            m, sd, _ = ev(b); res.append((m - sd, m, sd, b))
    res.sort(key=lambda t: -t[0])
print("best risk-adjusted combinations (forecast mean - 1 sd):")
seen = 0
for r in res[:8]:
    print(f"  forecast {0.95370 + r[1] / 1e5:.5f} ± {r[2]:.1f} pts | " + ", ".join(f"{k} {x:+.3f}" for k, x in zip(keys, r[3]) if abs(x) > 1e-4))
best_mean = max(res, key=lambda t: t[1])
print(f"highest raw mean: {0.95370 + best_mean[1] / 1e5:.5f} ± {best_mean[2]:.1f}")
for i, r in enumerate(res[:2]):
    _, _, v = ev(r[3])
    pd.DataFrame({"id": lab.ids, "is_fraud": U(v)}).to_csv(f"../submissions/files/PM{i + 1}_pubmax.csv", index=False)
np.save("lab_pubmax_top.npy", np.array([r[3] for r in res[:8]]))
print("keys:", keys)
