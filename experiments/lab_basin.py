"""2026-11-20: simple whole-file steps around the public 0.95520 file (Malyshev FSL v29 = goodpjw K blend).
J = goodpjw step J 0.95508, K = goodpjw board K 0.95519, M = Malyshev 0.95520, O = our PM8r8b 0.95510 (other basin).
Forecast model is unreliable here (LOO RMSE 43 pts with zone files), so only a few interpretable probes of whole files."""
import numpy as np, pandas as pd
from scipy.special import logit, expit
from scipy.stats import rankdata
N = "../banks_new/nov20/"
r = lambda p: pd.read_csv(p)
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
U = lambda v: (rankdata(v) - 0.5) / len(v)
m = r(N + "malyshevdanil_fraud-signal-lab-gpt-2-and-glm-fusion/submission.csv"); ids = m.id.values
get = lambda p: L(r(p).set_index("id").loc[ids].is_fraud.values)
M = L(m.is_fraud.values)
K = get(N + "goodpjw2008_s6e11-board-model-realmlp-lb-0-95519/submission.csv")
J = get(N + "goodpjw2008_s6e11-board-model-realmlp-lb-0-95519/submission_step_j.csv")
O = get("../submissions/files/PM8r8b.csv")
c = {"PMB1_M_plus_KJ": M + 0.5 * (K - J),           # continue goodpjw's J->K step
     "PMB2_M_ext": M + 1.0 * (M - K),               # continue Malyshev's K->M step
     "PMB3_M85_O15": L(0.85 * M + 0.15 * O),        # diversify with our basin
     "PMB4_M70_O30": L(0.70 * M + 0.30 * O)}
for n, v in c.items():
    pd.DataFrame({"id": ids, "is_fraud": U(v)}).to_csv(f"../submissions/files/{n}.csv", index=False)
    print(f"{n}: corr M {np.corrcoef(U(v), U(M))[0, 1]:.6f}  K {np.corrcoef(U(v), U(K))[0, 1]:.6f}  O {np.corrcoef(U(v), U(O))[0, 1]:.6f}")
# round 2 (after PMB3 0.95522, PMB4 0.95523: quadratic fit puts the O weight optimum near 0.35-0.4)
c2 = {"PMB5_MKJ65_O35": L(0.65 * (M + 0.5 * (K - J)) + 0.35 * O),
      "PMB6_M60_O40": L(0.60 * M + 0.40 * O)}
for n, v in c2.items():
    pd.DataFrame({"id": ids, "is_fraud": U(v)}).to_csv(f"../submissions/files/{n}.csv", index=False)
    print(n, "written")
# round 3 (PMB5 0.95526): full J->K step
v = L(0.65 * (M + 1.0 * (K - J)) + 0.35 * O)
pd.DataFrame({"id": ids, "is_fraud": U(v)}).to_csv("../submissions/files/PMB7_MKJx1_O35.csv", index=False)
print("PMB7 written; corr PMB5", np.corrcoef(U(v), U(L(0.65 * (M + 0.5 * (K - J)) + 0.35 * O)))[0, 1])
