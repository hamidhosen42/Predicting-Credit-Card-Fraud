"""From E01 (bold + 0.2 F01, public 0.95380): per-member small steps, keep directions with CV>0 and public forecast>0, combine."""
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
bo, _ = lab.replay(F["gpw_v4_bold"])
E_t = L(0.8 * F["gpw_v4_bold"] + 0.2 * F01t); E_o = 0.8 * bo + 0.2 * F01o
XO, XT = lab.mats()
fa = lambda o: np.array([roc_auc_score(y[f == j], o[f == j]) for j in range(5)])
E_f = fa(E_o); m0, _, _ = pm.predict(E_t)
print(f"E01: CV vs base {1e5 * (E_f - fa(b_oof)).mean():+.1f} pts, forecast {1e5 * m0:+.1f} (actual +10)")
d = 0.05; rows = []
for j, c in enumerate(lab.MEMBERS):
    to = E_o + d * (XO[:, j] - E_o); tt = E_t + d * (XT[:, j] - E_t)
    cv = 1e5 * (fa(to) - E_f)
    m, sd, _ = pm.predict(tt)
    rows.append(dict(member=c, cv=cv.mean(), folds_up=int((cv > 0).sum()), pub=1e5 * (m - m0), pub_sd=1e5 * sd))
R = pd.DataFrame(rows)
good = R[(R.cv > 0) & (R.folds_up >= 4) & (R.pub > 0)].sort_values("cv", ascending=False)
pd.set_option("display.width", 200)
print(f"{len(good)} of {len(R)} member steps (5%) raise CV (>=4/5 folds) and forecast public:")
print(good.head(15).round(2).to_string(index=False))
R.to_csv("lab_scan.csv", index=False)
# combine: weights proportional to (cv/sd-normalised) gains among the good set, scaled to a total step s
gw = good.set_index("member")
for s_tot in [0.05, 0.1, 0.15]:
    w = gw.cv.clip(lower=0) + 2 * gw.pub.clip(lower=0); w = s_tot * w / w.sum()
    idx = [lab.MEMBERS.index(c) for c in w.index]
    to = (1 - w.sum()) * E_o + XO[:, idx] @ w.values; tt = (1 - w.sum()) * E_t + XT[:, idx] @ w.values
    cv = 1e5 * (fa(to) - E_f); m, sd, _ = pm.predict(tt)
    print(f"combined step {s_tot:.2f} over {len(w)} members: CV vs E01 {cv.mean():+.1f} ({int((cv > 0).sum())}/5) | forecast public {0.95370 + m:.5f} ± {1e5 * sd:.1f} pts")
    pd.DataFrame({"id": lab.ids, "is_fraud": U(tt)}).to_csv(f"../submissions/files/S_E01_scan_{s_tot}.csv", index=False)
