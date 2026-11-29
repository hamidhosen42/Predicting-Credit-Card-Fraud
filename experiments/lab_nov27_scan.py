"""Nov 27: compare new public files with U3 (0.95764); residual directions not in our span."""
import glob, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
ids = pd.read_csv("../data/sample_submission.csv").id.values
L = lambda v: logit((rankdata(v) - .5) / len(v)); g = lambda p: L(pd.read_csv(p).set_index("id").loc[ids].is_fraud.values)
AG = g("../banks_new/nov25/goodpjw_687/submission.csv"); U3 = g("../submissions/files/U3_T1_trendAC150.csv")
AE = g("../banks_new/nov25/goodpjw_687/submission_step_ae.csv"); AC = g("../banks_new/nov25/goodpjw_687/submission_step_ac.csv")
MO = g("../banks_new/nov25/monya1_s6e11-zero-fraud-zones-and-rank-extrapolation/submission.csv"); AR = g("../banks_new/nov26/areeb_687/submission.csv")
B = np.column_stack([AG - AE, MO - AG, AR - AG, AG - AC]); Q, _ = np.linalg.qr(B)
cos = lambda a, b: np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)
for p in sorted(glob.glob("../banks_new/nov27/*/submission.csv")):
    v = g(p); da = v - AG; R = da - Q @ (Q.T @ da)
    print(f"{p.split('/')[-2][:45]:45s} corrAG {np.corrcoef(v,AG)[0,1]:.6f} corrU3 {np.corrcoef(v,U3)[0,1]:.6f} move {np.sqrt(np.mean(da**2)):.4f} new {np.linalg.norm(R)/np.linalg.norm(da):.3f} cos(move,U3-AG) {cos(da, U3-AG):.3f}")
# candidates on top of U3: components of new files' moves orthogonal to our span (+ U3-AG itself)
ZA = np.load("stack_oof/zones_test_all4.npy"); U = lambda v: (rankdata(v) - .5) / len(v); Zr = lambda x: U(U(x) - 2 * ZA)
cl = lambda dd, p: (lambda qq: np.clip(dd, -qq, qq))(np.quantile(np.abs(dd[~ZA]), p))
Q2, _ = np.linalg.qr(np.column_stack([B, U3 - AG]))
orth = lambda v: (lambda da: da - Q2 @ (Q2.T @ da))(v - AG)
LI = g("../banks_new/nov27/liamob96_0-95742-blend-your-model-with-public-best/submission.csv")
TRIO = np.mean([g(f"../banks_new/nov27/{k}/submission.csv") for k in ("areebbb_s6e11-which-signals-rank-fraud-lb-0-95753", "daoviet_s6e11-on-the-journey-to-your-first-top-100", "dennis6886_s6e11-fraud-signal-rank-fusion-four-refinements")], 0)
RLI, RT = orth(LI), orth(TRIO); SUB = "../submissions/files/"
print(f"liam orth rms {np.sqrt(np.mean(RLI**2)):.4f}; trio orth rms {np.sqrt(np.mean(RT**2)):.4f}; cos {cos(RLI, RT):.3f}")
for n, v in (("X1_U3_liam50", U3 + 0.5 * cl(RLI, 0.99)), ("X2_U3_liam100", U3 + 1.0 * cl(RLI, 0.99)), ("X3_U3_trio50", U3 + 0.5 * cl(RT, 0.99)), ("X4_U3_trio100", U3 + 1.0 * cl(RT, 0.99))):
    z = Zr(v); pd.DataFrame({"id": ids, "is_fraud": z}).to_csv(SUB + n + ".csv", index=False); print(n, f"corr U3 {np.corrcoef(z, U(U3))[0,1]:.7f}")
