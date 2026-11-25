"""Fixed bold mix (OOF-consistent shallow-tree test vector) and careful/bold + steps toward the honest blend F01."""
import os, json, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import lab
from pubmodel import scored_files, PubModel
U, L, y, f = lab.U, lab.L, lab.y, lab.f
ROOT = lab.ROOT
F = lab.base_files(); base = F["FSL_v9_base"]; v3 = F["LMladder_v3"]
pm = PubModel(scored_files(), ref_name="FSL_v9_base", noise_pts=1.0)
b_oof, _ = lab.replay(base)
Z = lab.Z
# OOF-consistent test version of megayak_shallow_tree: its OOF coefficients on megayak's members, applied to their test files
K = os.path.join(ROOT, "banks_new/kout__megayak__s6e11-per-value-digit-te-shallow-tree-stack/")
names = ["glm_boost", "glm_boost_xgb", "glm_boost_raw", "glm_boost_c", "lgb_te20", "xgb_te20", "lgb_raw", "glm_cnt"]
XO = np.column_stack([L(np.load(K + f"oof_{n}.npy")) for n in names] + [np.ones(len(y))])
XT = np.column_stack([L(np.load(K + f"test_{n}.npy")) for n in names] + [np.ones(len(base))])
b, *_ = np.linalg.lstsq(XO, L(Z["oof_megayak_shallow_tree"]), rcond=None)
st_fix = L(XT @ b)
st_orig = L(Z["test_megayak_shallow_tree"])
rec = json.load(open(os.path.join(ROOT, "research/notebooks/src_nov13/goodpjw2008_lm-ladder-public-and-cv-up/recipes.json")))
def fixed(r):
    w = rec[r]["s:megayak_shallow_tree"]
    return L(F[f"gpw_v4_{r}"] + 0)   , w
C = {}
for r in ["careful", "balanced", "bold"]:
    w = rec[r]["s:megayak_shallow_tree"]
    # rebuild the mix exactly with the swapped member vector (mix is linear before the final rank)
    bank = os.path.join(ROOT, "banks_new/goodpjw2008__s6e11-oof-bank")
    def mem(k):
        if k == "s:megayak_shallow_tree": return st_fix
        if k.startswith("s:"): return L(Z["test_" + k[2:]])
        if k.startswith("b:"): return L(np.load(os.path.join(bank, f"test_{k[2:]}.npy")))
        return lab.WT
    m = (1 - sum(rec[r].values())) * v3
    for k, x in rec[r].items():
        m = m + x * mem(k)
    C[f"gpw_{r}_fixed"] = L(m)
F01t = L(pd.read_csv("../submissions/files/F01_H_C02_wideLM.csv").is_fraud.values)
for r in ["careful", "bold"]:
    for src, t in [(f"gpw_{r}", F[f"gpw_v4_{r}"]), (f"gpw_{r}_fixed", C[f"gpw_{r}_fixed"])]:
        for lam in [0.1, 0.2, 0.3]:
            C[f"{src}+{lam}F01"] = L((1 - lam) * t + lam * F01t)
rows = []
for k, t in C.items():
    mean, sd, _ = pm.predict(t)
    o, _ = lab.replay(t)
    d = [roc_auc_score(y[f == j], o[f == j]) - roc_auc_score(y[f == j], b_oof[f == j]) for j in range(5)]
    rows.append(dict(candidate=k, replay_cv_pts=round(1e5 * np.mean(d), 1), folds_up=sum(x > 0 for x in d), pub_forecast=round(1e5 * mean, 1),
                     pub_sd=round(1e5 * sd, 1), corr_base=round(np.corrcoef(t, base)[0, 1], 6)))
    pd.DataFrame({"id": lab.ids, "is_fraud": U(t)}).to_csv(f"../submissions/files/Y_{k.replace('+', '_p')}.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
print("\nshallow-tree test: orig vs fixed corr %.5f" % np.corrcoef(st_orig, st_fix)[0, 1])
