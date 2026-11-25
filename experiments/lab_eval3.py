"""Honest-F01 recomputation: mix_oof = (1-lam) * replay(gpw mix) + lam * F01 nested OOF; public forecast unchanged."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import lab
from pubmodel import scored_files, PubModel
U, L, y, f = lab.U, lab.L, lab.y, lab.f
F = lab.base_files(); base = F["FSL_v9_base"]
pm = PubModel(scored_files(), ref_name="FSL_v9_base", noise_pts=1.0)
b_oof, _ = lab.replay(base)
def fr(v):
    o = np.zeros(len(v))
    for k in range(5): o[f == k] = (rankdata(v[f == k]) - 0.5) / (f == k).sum()
    return logit(o)
F01o = 0.5 * fr(np.load("stack_oof/C02_shiftall_C0.005.npy")) + 0.5 * fr(lab.BO[lab.WIDE].values)
F01t = L(pd.read_csv("../submissions/files/F01_H_C02_wideLM.csv").is_fraud.values)
rows = []
for src in ["FSL_v9_base", "gpw_v4_careful", "gpw_v4_balanced", "gpw_v4_bold"]:
    t0 = F[src]; o0, _ = lab.replay(t0)
    for lam in [0.0, 0.1, 0.2, 0.3, 0.4]:
        t = L((1 - lam) * t0 + lam * F01t); o = (1 - lam) * o0 + lam * F01o
        d = [roc_auc_score(y[f == j], o[f == j]) - roc_auc_score(y[f == j], b_oof[f == j]) for j in range(5)]
        m, sd, _ = pm.predict(t)
        rows.append(dict(start=src, lam_F01=lam, cv_pts=round(1e5 * np.mean(d), 1), folds_up=sum(x > 0 for x in d),
                         pub_forecast=round(1e5 * m, 1), pub_sd=round(1e5 * sd, 1), forecast_public=round(0.95370 + m, 5)))
        if lam > 0 and src != "FSL_v9_base":
            pd.DataFrame({"id": lab.ids, "is_fraud": U(t)}).to_csv(f"../submissions/files/Z_{src}_F01_{lam}.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
