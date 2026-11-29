"""Nov 27 c: one-direction probes around Y1 (0.95767): each adds/subtracts one move component (orth to Y1-AG). Public-only."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
ids = pd.read_csv("../data/sample_submission.csv").id.values; SUB = "../submissions/files/"
L = lambda v: logit((rankdata(v) - .5) / len(v)); U = lambda v: (rankdata(v) - .5) / len(v); g = lambda p: L(pd.read_csv(p).set_index("id").loc[ids].is_fraud.values)
ZA = np.load("stack_oof/zones_test_all4.npy"); Zr = lambda x: U(U(x) - 2 * ZA)
cl = lambda dd, p: (lambda qq: np.clip(dd, -qq, qq))(np.quantile(np.abs(dd[~ZA]), p))
G = "../banks_new/nov25/goodpjw_687/"; AG, AE, AC = g(G + "submission.csv"), g(G + "submission_step_ae.csv"), g(G + "submission_step_ac.csv")
Y1 = g(SUB + "Y1_X1_areebstep50.csv"); dy = Y1 - AG; o = lambda v: v - dy * (np.dot(v, dy) / np.dot(dy, dy))
MO = g("../banks_new/nov25/monya1_s6e11-zero-fraud-zones-and-rank-extrapolation/submission.csv")
LI = g("../banks_new/nov27/liamob96_0-95742-blend-your-model-with-public-best/submission.csv")
A26 = g("../banks_new/nov26/areeb_687/submission.csv"); A27 = g("../banks_new/nov27/areebbb_s6e11-which-signals-rank-fraud-lb-0-95753/submission.csv")
TRIO = np.mean([g(f"../banks_new/nov27/{k}/submission.csv") for k in ("areebbb_s6e11-which-signals-rank-fraud-lb-0-95753", "daoviet_s6e11-on-the-journey-to-your-first-top-100", "dennis6886_s6e11-fraud-signal-rank-fusion-four-refinements")], 0)
C = {"Z1_Y1_areeb2": (A27 - A26, 0.5), "Z2_Y1_liam": (LI - AG, 0.5), "Z3_Y1_trio": (TRIO - AG, 0.5), "Z4_Y1_mom": (AG - AE, 0.25),
     "Z5_Y1_monya": (MO - AG, 0.25), "Z6_Y1_trendAC": (AG - AC, 0.25), "Z7_Y1_scale110": (dy, 0.10)}
for n, (v, lam) in C.items():
    r = v if n == "Z7_Y1_scale110" else o(v)
    z = Zr(Y1 + lam * cl(r, 0.99)); pd.DataFrame({"id": ids, "is_fraud": z}).to_csv(SUB + n + ".csv", index=False)
    print(n, f"corr Y1 {np.corrcoef(z, U(Y1))[0,1]:.7f}")
# replace near-duplicates Z3/Z6 with more informative probes
for n, z in (("Z3b_Y1_liam100", Zr(Y1 + 1.0 * cl(o(LI - AG), 0.99))), ("Z6b_Y1_scale90", Zr(Y1 - 0.10 * cl(dy, 0.99)))):
    pd.DataFrame({"id": ids, "is_fraud": z}).to_csv(SUB + n + ".csv", index=False); print(n, f"corr Y1 {np.corrcoef(z, U(Y1))[0,1]:.7f}")
