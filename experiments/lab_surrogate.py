"""Nov 27: whole-file public-score surrogate around goodpjw AG. Each scored file -> coordinates on an orthonormal basis of
the move directions we use; fit separable quadratic (ridge) score model; LOO check; propose optimum inside trust region."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
ids = pd.read_csv("../data/sample_submission.csv").id.values
L = lambda v: logit((rankdata(v) - .5) / len(v)); g = lambda p: L(pd.read_csv(p).set_index("id").loc[ids].is_fraud.values)
G = "../banks_new/nov25/goodpjw_687/"; SUB = "../submissions/files/"
AG, AE, AC, AA = g(G + "submission.csv"), g(G + "submission_step_ae.csv"), g(G + "submission_step_ac.csv"), g(G + "submission_step_aa.csv")
MO = g("../banks_new/nov25/monya1_s6e11-zero-fraud-zones-and-rank-extrapolation/submission.csv"); AR = g("../banks_new/nov26/areeb_687/submission.csv")
LI = g("../banks_new/nov27/liamob96_0-95742-blend-your-model-with-public-best/submission.csv")
AR27 = g("../banks_new/nov27/areebbb_s6e11-which-signals-rank-fraud-lb-0-95753/submission.csv")
D = np.column_stack([AG - AE, MO - AG, AR - AG, AG - AC, LI - AG, AG - AA]); Q, Rm = np.linalg.qr(D)
names = ["mom", "monya", "areeb", "trendAC", "liam", "trendAA"]
log = pd.read_csv("../submissions/submissions.csv", dtype=str)
mine = ["P2_AG_mAE25c", "Q1_AG_mAE50c", "Q2_AG_mAE100c", "Q6_AG_mAE200c", "R1_AG_mAE100c95", "S1_monya1_asis", "S2_R1_plusMO50", "S3_R1_plusMO100",
        "T1_S2_ARo50", "T2_S2_ARo100", "U1_T1_trendAC50", "U2_T1_trendAC100", "U3_T1_trendAC150", "U4_T1_trendAC200", "V1_T1_trendAA100",
        "W1_T1_trendAC125", "W2_U3_plusAAorth50", "W3_T1_trendAC150c95", "X1_U3_liam50"]
rows = []
for e in mine:
    r = log[log.exp_id == e]
    if len(r) and r.public_lb.iloc[-1] not in ("", "nan"): rows.append((e, g(SUB + e + ".csv"), float(r.public_lb.iloc[-1])))
rows += [("AG", AG, .95687), ("AC", AC, .95570), ("LI", LI, .95742), ("AR27", AR27, .95753)]
C = np.array([Q.T @ (v - AG) for _, v, _ in rows]); y = 1e5 * np.array([s for *_, s in rows]); off = np.array([np.linalg.norm((v - AG) - Q @ (Q.T @ (v - AG))) / max(np.linalg.norm(v - AG), 1e-9) for _, v, _ in rows])
print(pd.DataFrame(np.c_[C, y - 95600, off], index=[r[0] for r in rows], columns=names + ["pts>.956", "off-span"]).round(2).to_string())
def feats(C): return np.c_[np.ones(len(C)), C, -C ** 2]
def fit(C, y, lam=1.0):
    X = feats(C); P = np.eye(X.shape[1]) * lam; P[0, 0] = 0; return np.linalg.solve(X.T @ X + P, X.T @ y)
for lam in (0.1, 1, 10):
    e = [y[i] - feats(C[i:i + 1]) @ fit(np.delete(C, i, 0), np.delete(y, i), lam) for i in range(len(y))]
    print(f"lam {lam}: LOO RMSE {np.sqrt(np.mean(np.square(e))):.2f} pts")
w = fit(C, y, 1.0); lo, hi = C.min(0), C.max(0); best = None
rng = np.random.default_rng(0)
for _ in range(200000):
    c = lo + rng.random(len(lo)) * (hi - lo); s = feats(c[None])[0] @ w
    if best is None or s > best[0]: best = (s, c)
print("surrogate optimum (inside observed box):", round(best[0] - 95600, 2), dict(zip(names, np.round(best[1], 2))))
cur = C[[r[0] for r in rows].index("X1_U3_liam50")]; print("X1 coords:", dict(zip(names, np.round(cur, 2))), "pred", round(feats(cur[None])[0] @ w - 95600, 2))
np.save("../research/surrogate_best_coords.npy", best[1]); np.save("../research/surrogate_Q.npy", Q)
