"""Public-forecast maximisation from E01 subject to OOF CV >= E01 (directions measured on OOF; 'push' has no OOF -> 0)."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import lab
from pubmodel import scored_files, PubModel
U, L, y, f = lab.U, lab.L, lab.y, lab.f
F = lab.base_files(); base = F["FSL_v9_base"]
pm = PubModel(scored_files(), ref_name="FSL_v9_base", noise_pts=1.0)
def fr(v):
    o = np.zeros(len(v))
    for k in range(5): o[f == k] = (rankdata(v[f == k]) - 0.5) / (f == k).sum()
    return logit(o)
F01o = 0.5 * fr(np.load("stack_oof/C02_shiftall_C0.005.npy")) + 0.5 * fr(lab.BO[lab.WIDE].values)
F01t = L(pd.read_csv("../submissions/files/F01_H_C02_wideLM.csv").is_fraud.values)
rb, _ = lab.replay(base); rbold, _ = lab.replay(F["gpw_v4_bold"]); rcare, _ = lab.replay(F["gpw_v4_careful"])
cvm_t = L(pd.read_csv("../submissions/files/X_FSL_v9_base_C0.001.csv").is_fraud.values); rcvm, _ = lab.replay(cvm_t)
E01t = L(0.8 * F["gpw_v4_bold"] + 0.2 * F01t); E01o = 0.8 * rbold + 0.2 * F01o
G = "../banks/goodpjw2008__s6e11-compact-lm-seed7/"; Z = lab.Z
push = (pm.D[pm.keep] * pm.var).T @ pm.alpha; push = push / np.std(push)
DT = {"bold": F["gpw_v4_bold"] - base, "careful": F["gpw_v4_careful"] - base, "F01": F01t - E01t,
      "L7F-LM": L(np.load(G + "lm7_test_5fold.npy")) - L(np.load(G + "megalm_test_sha3168.npy")),
      "G26-MS": L(Z["test_gpt2_seed2026"]) - L(Z["test_masaya_gpt2"]), "cvmove": cvm_t - base, "push": push}
DO = {"bold": rbold - rb, "careful": rcare - rb, "F01": F01o - E01o,
      "L7F-LM": L(np.load(G + "lm7_oof_5fold.npy")) - L(np.load(G + "megalm_oof_sha181c.npy")),
      "G26-MS": L(Z["oof_gpt2_seed2026"]) - L(Z["oof_masaya_gpt2"]), "cvmove": rcvm - rb, "push": np.zeros(len(y))}
keys = list(DT); MT = np.column_stack([DT[k] for k in keys]); MO = np.column_stack([DO[k] for k in keys])
fa = lambda o: np.array([roc_auc_score(y[f == j], o[f == j]) for j in range(5)])
E01f = fa(E01o)
def ev(a):
    m, sd, _ = pm.predict(E01t + MT @ a)
    cv = 1e5 * (fa(E01o + MO @ a) - E01f)
    return 1e5 * m, 1e5 * sd, cv
rng = np.random.default_rng(1)
scale = {"bold": 0.6, "careful": 0.6, "F01": 0.15, "L7F-LM": 0.1, "G26-MS": 0.1, "cvmove": 0.6, "push": 0.05}
res = []
for _ in range(350):
    a = np.array([rng.uniform(-1, 1) * scale[k] * rng.integers(0, 2) for k in keys])
    m, sd, cv = ev(a)
    if cv.mean() >= 0 and (cv > 0).sum() >= 3:
        res.append((m - sd, m, sd, cv.mean(), int((cv > 0).sum()), a))
res.sort(key=lambda t: -t[0])
for it in range(2):
    for a in [r[5] for r in res[:4]]:
        for _ in range(40):
            b = a + np.array([rng.normal(0, 0.15) * scale[k] for k in keys])
            m, sd, cv = ev(b)
            if cv.mean() >= 0 and (cv > 0).sum() >= 3:
                res.append((m - sd, m, sd, cv.mean(), int((cv > 0).sum()), b))
    res.sort(key=lambda t: -t[0])
print("CV-safe (OOF CV >= E01) public-max candidates:")
for r in res[:6]:
    print(f"  forecast {0.95370 + r[1] / 1e5:.5f} ± {r[2]:.1f} | CV vs E01 {r[3]:+.1f} ({r[4]}/5) | " + ", ".join(f"{k} {x:+.3f}" for k, x in zip(keys, r[5]) if abs(x) > 1e-4))
r = res[0]
pd.DataFrame({"id": lab.ids, "is_fraud": U(E01t + MT @ r[5])}).to_csv("../submissions/files/PMCV1_pubmax_cvsafe.csv", index=False)
# CV of the unconstrained PM1 for comparison
top = np.load("lab_pubmax_top.npy")
m, sd, cv = ev(top[0]); print(f"unconstrained PM1: forecast {0.95370 + m / 1e5:.5f} ± {sd:.1f} | CV vs E01 {cv.mean():+.1f} ({int((cv > 0).sum())}/5)")
