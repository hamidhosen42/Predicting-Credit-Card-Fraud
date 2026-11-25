"""Score candidate files on two axes: CV change vs the base (replay or nested) and public forecast (PubModel)."""
import os, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import lab
from pubmodel import scored_files, PubModel

U, L, y, f = lab.U, lab.L, lab.y, lab.f
F = lab.base_files()
base = F["FSL_v9_base"]
pm = PubModel(scored_files(), ref_name="FSL_v9_base", noise_pts=1.0)
b_oof, _ = lab.replay(base)
F01_oof = np.load("stack_oof/C02_shiftall_C0.005.npy")
WO = L(lab.BO[lab.WIDE].values)


def fr(v):
    o = np.zeros(len(v))
    for k in range(5):
        o[f == k] = (rankdata(v[f == k]) - 0.5) / (f == k).sum()
    return logit(o)


F01o = 0.5 * fr(F01_oof) + 0.5 * fr(lab.BO[lab.WIDE].values)
F01t = L(pd.read_csv("../submissions/files/F01_H_C02_wideLM.csv").is_fraud.values)
cands = {}
for k in ["gpw_v4_careful", "gpw_v4_balanced", "gpw_v4_bold"]:
    cands[k] = (F[k], None)
for C in ["0.0001", "0.0003", "0.001", "0.003"]:
    cands[f"move_C{C}"] = (L(pd.read_csv(f"../submissions/files/X_FSL_v9_base_C{float(C):g}.csv").is_fraud.values), None)
for lam in [0.1, 0.2, 0.3]:                                   # base toward the honest blend F01 (OOF side: base replay + F01 nested)
    cands[f"base+{lam}*(F01-base)"] = (L((1 - lam) * base + lam * F01t), (1 - lam) * b_oof + lam * F01o)

rows = []
for k, (t, o) in cands.items():
    mean, sd, prior = pm.predict(t)
    if o is None:
        o, _ = lab.replay(t)
        kind = "replay"
    else:
        kind = "base replay + honest OOF"
    d = [roc_auc_score(y[f == j], o[f == j]) - roc_auc_score(y[f == j], b_oof[f == j]) for j in range(5)]
    rows.append(dict(candidate=k, cv_change_pts=1e5 * np.mean(d), folds_up=sum(x > 0 for x in d), cv_kind=kind,
                     pub_forecast_pts=1e5 * mean, pub_sd_pts=1e5 * sd, prior_sd_pts=1e5 * prior,
                     rank_corr_base=np.corrcoef(t, base)[0, 1]))
R = pd.DataFrame(rows)
nested = {"move_C0.0001": 9.0, "move_C0.0003": 10.8, "move_C0.001": 12.6, "move_C0.003": 11.8}
R["nested_cv_pts"] = R.candidate.map(nested)
pd.set_option("display.width", 220)
print(R.round({"cv_change_pts": 1, "pub_forecast_pts": 1, "pub_sd_pts": 1, "prior_sd_pts": 1, "rank_corr_base": 6}).to_string(index=False))
R.to_csv("lab_eval.csv", index=False)
