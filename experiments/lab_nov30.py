"""Nov 30: new public files vs AE2 (0.95795); orth components; ahmednourallah parked-row mask."""
import glob, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
ids = pd.read_csv("../data/sample_submission.csv").id.values; SUB = "../submissions/files/"; N = "../banks_new/nov30/"
U = lambda v: (rankdata(v) - .5) / len(v); L = lambda v: logit(U(v)); g = lambda p: L(pd.read_csv(p).set_index("id").loc[ids].is_fraud.values)
Z2 = np.load("stack_oof/zones_test_v2.npy"); cl = lambda dd, p: (lambda qq: np.clip(dd, -qq, qq))(np.quantile(np.abs(dd[~Z2]), p))
F17 = U(g(SUB + "F17Z_F14N_zonesV2.csv"))
AG = g("../banks_new/nov25/goodpjw_687/submission.csv"); AE2 = g(SUB + "AE2_A94_AD2o50.csv"); de = AE2 - AG
o = lambda v: v - de * (np.dot(v, de) / np.dot(de, de)); cos = lambda a, b: np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)
F = {}
for p in sorted(glob.glob(N + "*/submission.csv")):
    k = p.split("/")[-2][:30]; v = g(p); F[k] = v; R = o(v - AG)
    print(f"{k:30s} corrAE2 {np.corrcoef(v, AE2)[0,1]:.6f} new {np.linalg.norm(R)/np.linalg.norm(v-AG):.3f} rmsnew {np.sqrt(np.mean(R**2)):.4f}")
ah = [k for k in F if k.startswith("ahmed")][0]; ra = U(F[ah])
park = ra < ra[~Z2].min() - 1e-12 if False else None
srt = np.sort(ra); gaps = np.diff(srt); cut = srt[np.argmax(gaps[:40000])]  # largest gap in bottom block
park = ra <= cut; print(f"ahmed parked rows {park.sum()} (v2 zones {Z2.sum()}, overlap {(park & Z2).sum()}, extra {(park & ~Z2).sum()})")
np.save("../research/ahmed_parked_test.npy", park)
A94 = g("../banks_new/nov29/areebbb_s6e11-which-signals-rank-fraud-lb-0-95794/submission.csv"); F14 = g(SUB + "F14N_restack_nov23.csv")
for k, v in F.items():
    print(f"{k:30s} corr AG {np.corrcoef(v,AG)[0,1]:.5f} A94 {np.corrcoef(v,A94)[0,1]:.5f} F14N {np.corrcoef(v,F14)[0,1]:.5f} | outside-park corrAE2 {np.corrcoef(v[~park],AE2[~park])[0,1]:.6f}")
# candidates (public-only): new Areeb 0.95801 base + our AE2 extra (orth) ; ahmed extra parked rows
def Zh(x, mask=Z2):
    r = U(x); r[mask] = -2 + F17[mask]; return U(r)
A01 = F[[k for k in F if k.startswith("areebbb")][0]]; d1 = A01 - AG
oA = lambda v: v - d1 * (np.dot(v, d1) / np.dot(d1, d1)); RX = oA(AE2 - AG)
print(f"AE2 extra kept vs Areeb801 dir: {np.linalg.norm(RX)/np.linalg.norm(AE2-AG):.3f}")
C = {"AG1_A801_zh": Zh(A01), "AG2_A801_AE2o50": Zh(A01 + 0.5 * cl(RX, .99)), "AG3_AE2_ahmedpark": Zh(AE2, Z2 | park), "AG4_AG2_ahmedpark": Zh(A01 + 0.5 * cl(RX, .99), Z2 | park)}
for n, z in C.items():
    pd.DataFrame({"id": ids, "is_fraud": z}).to_csv(SUB + n + ".csv", index=False); print(n, "spearman A801", round(np.corrcoef(z, U(A01))[0,1], 6))
# H: last-day probes around AG2 (0.95803)
AG2b = A01 + 0.5 * cl(RX, .99); db2 = AG2b - AG; ob = lambda v: v - db2 * (np.dot(v, db2) / np.dot(db2, db2))
AE = g("../banks_new/nov25/goodpjw_687/submission_step_ae.csv")
UP = g("../banks_new/nov30c/kalidenaiarys_s6e11-independent-fold-check-0-95801-lb/upper.csv")
H = {"H1_A801_AE2o100": Zh(A01 + 1.0 * cl(RX, .99)), "H2_AG2_mom25": Zh(AG2b + 0.25 * cl(ob(AG - AE), .99)),
     "H3_AG2_scale90": Zh(AG2b - 0.10 * cl(db2, .99)), "H4_AG2_kalupper50": Zh(AG2b + 0.5 * cl(ob(UP - A01), .99))}
for n, z in H.items():
    pd.DataFrame({"id": ids, "is_fraud": z}).to_csv(SUB + n + ".csv", index=False); print(n, f"spearman AG2 {np.corrcoef(z, Zh(AG2b))[0,1]:.7f}")
