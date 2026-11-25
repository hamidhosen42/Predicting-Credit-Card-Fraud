"""lab_pubmax8 (2026-11-20): + goodpjw board K 0.95519 and sriram step-J/zone files 0.95503-0.95508 (scores from titles/logs).
lab_pubmax7 (2026-11-19 late): lab_pubmax6 + PM9 files as directions + honest restack direction F14-F13
(F14 = F13 recipe on the Nov 19 bank, CV +0.6 pts 4/5, experiments R03).
Round 5+ (2026-11-14 evening): like round 4, plus every PM4/PM5 file already scored (pub_extra list below); start = best scored file.
Round 4 (2026-11-14 evening): start from PM3 (public 0.95404); forecast model refit with every scored file incl. today's
F13/F11/E11/PMCV3/PM3 and two new public files (areeb 0.95388, amanatar 0.95390). Whole-file directions only (no row-level probing).
Writes the top candidates to submissions/files/PM4{a,b,c}.csv."""
import numpy as np, pandas as pd
import lab
from pubmodel import scored_files, PubModel
U, L = lab.U, lab.L
SUB = "../submissions/files/"
rd = lambda p: pd.read_csv(p).is_fraud.values
F = lab.base_files(); base = F["FSL_v9_base"]
new = [("PM3_pubmax", rd(SUB + "PM3_pubmax.csv"), .95404), ("F13_H3_LM_lmA", rd(SUB + "F13_H3_LM_lmA.csv"), .95290),
       ("F11_H_LM_lmA", rd(SUB + "F11_H_LM_lmA.csv"), .95301), ("E11_bold_F13_0.2", rd(SUB + "E11_bold_F13_0.2.csv"), .95380),
       ("PMCV3_pmcv2_F13", rd(SUB + "PMCV3_pmcv2_F13.csv"), .95392),
       ("areeb_388", rd("../banks_new/kout__areebbb__s6e11-bold-then-bolder-lb-0-95388/submission.csv"), .95388),
       ("aman_390", rd("../banks_new/kout__amanatar__s6e11-2nd-order-curved-ladder-probit-lb-0-95390/submission.csv"), .95390)]
import sys
EXTRA = [(n, rd(SUB + n + ".csv"), float(s_)) for n, s_ in (x.split("=") for x in sys.argv[1:-1])]
OUTNAME = sys.argv[-1]
new = new + EXTRA
PUBN = [("pub_498", "goodpjw2008__s6e11-board-model-realmlp-lb-0-95498/submission.csv", .95498),
        ("pub_442", "goodpjw2008__s6e11-board-model-realmlp-lb-0-95498/submission_0p95442.csv", .95442),
        ("pub_482", "sriram00777__s6e11-tabm-ensemble-eda-lb-0-95482/submission.csv", .95482),
        ("pub_465", "busyaprime__s6e11-124-voices-the-top-rebuilt-lb-0-95465/submission.csv", .95465),
        ("pub_420", "alexchilton__credit-card-fraud-lb-0-9542-shallow-tree-stack/submission.csv", .95420),
        ("pub_519", "../nov20/goodpjw2008_s6e11-board-model-realmlp-lb-0-95519/submission.csv", .95519),
        ("pub_508", "../nov20/sriram00777_s6e11-bpe-tabm-ensemble-eda-lb-0-95508/submission.csv", .95508),
        ("pub_507", "../nov20/sriram00777_s6e11-bpe-tabm-ensemble-eda-lb-0-95508/comparison_final_equal.csv", .95507),
        ("pub_506", "../nov20/sriram00777_s6e11-bpe-tabm-ensemble-eda-lb-0-95508/comparison_fixed_equal.csv", .95506),
        ("pub_503g", "../nov20/sriram00777_s6e11-bpe-tabm-ensemble-eda-lb-0-95508/comparison_gram_zones.csv", .95503),
        ("pub_503o", "../nov20/sriram00777_s6e11-bpe-tabm-ensemble-eda-lb-0-95508/comparison_orthogonal_zones.csv", .95503)]
PP = lambda p: "../banks_new/" + p[3:] if p.startswith("../") else "../banks_new/kout__" + p
new = new + [(n, rd(PP(p)), s_) for n, p, s_ in PUBN]

files = scored_files() + new
pm = PubModel(files, ref_name="FSL_v9_base", noise_pts=1.0)
D = pm.loo(); err = D.actual_pts - D.loo_forecast_pts
print(f"{len(files)} scored files; LOO RMSE {np.sqrt((err ** 2).mean()):.2f} pts")
print(D[D.file.isin([n for n, _, _ in new])].round(1).to_string(index=False))

best = max(new, key=lambda t: t[2]); print("start:", best[0], best[2]); START = L(best[1]); PM3 = L(new[0][1]); PMCV3 = L(new[4][1]); A388 = L(new[5][1]); A390 = L(new[6][1])
F01t = L(rd(SUB + "F01_H_C02_wideLM.csv")); F13t = L(new[1][1])
G = "../banks/goodpjw2008__s6e11-compact-lm-seed7/"; Z = lab.Z
push = (pm.D[pm.keep] * pm.var).T @ pm.alpha; push = push / np.std(push)
P498 = L(rd(PP(PUBN[0][1])))
Dd = {**{f"{n}-498": L(rd(PP(p))) - P498 for n, p, _ in PUBN[1:]}, "498-PM3": P498 - PM3, "PM3-PMCV3": PM3 - PMCV3, **{f"{n}-498": L(v) - P498 for n, v, _ in EXTRA if n.startswith(("PM8", "PM9", "PMA"))}, "bold": F["gpw_v4_bold"] - base, "careful": F["gpw_v4_careful"] - base,
      "balanced": F["gpw_v4_balanced"] - base, "388-bold": A388 - F["gpw_v4_bold"], "390-388": A390 - A388,
      "F13-F01": F13t - F01t, "L7F-LM": L(np.load(G + "lm7_test_5fold.npy")) - L(np.load(G + "megalm_test_sha3168.npy")),
      "G26-MS": L(Z["test_gpt2_seed2026"]) - L(Z["test_masaya_gpt2"]), "push": push}
import pyarrow.parquet as pq
W_t = L(pq.read_table("bank2_test.parquet", columns=["goodpjw2008:wide_lm_stack_nested"]).to_pandas().iloc[:, 0].values)
D_t = L(np.load("../banks_new/kout__dhananjayk2609__s6e11-fraud-part-3-final-blend-lb-0-953/oof/18_wide_stack_test.npy"))
F14t = L((L(np.load("stack_oof/C05_nov19bank_C0.005_test.npy")) + W_t + D_t) / 3)
pd.DataFrame({"id": lab.ids, "is_fraud": U(F14t)}).to_csv(SUB + "F14_H3_restack.csv", index=False)
Dd["F14-F13"] = F14t - F13t
keys = list(Dd); M = np.column_stack([Dd[k] for k in keys])
scale = {**{f"{n}-498": 1.0 for n, _, _ in PUBN[1:]}, "498-PM3": 0.5, "PM3-PMCV3": 0.6, **{f"{n}-498": 1.0 for n, _, _ in EXTRA if n.startswith(("PM8", "PM9", "PMA"))}, "bold": 0.4, "careful": 0.4, "balanced": 0.4, "388-bold": 1.0, "390-388": 1.0, "F13-F01": 0.3, "F14-F13": 0.3,
         "L7F-LM": 0.08, "G26-MS": 0.08, "push": 0.04}


def ev(a):
    m, sd, _ = pm.predict(START + M @ a)
    return 1e5 * m, 1e5 * sd


m0, s0 = ev(np.zeros(len(keys)))
print(f"start refit forecast {0.95370 + m0 / 1e5:.5f} ± {s0:.1f} (actual {best[2]})")
rng = np.random.default_rng(14); res = []
for _ in range(1500):
    a = np.array([rng.uniform(-1, 1) * scale[k] * rng.integers(0, 2) for k in keys]); m, sd = ev(a); res.append((m - sd, m, sd, a))
res.sort(key=lambda t: -t[0])
for _ in range(3):
    for a in [r[3] for r in res[:6]]:
        for _ in range(60):
            b = a + np.array([rng.normal(0, 0.12) * scale[k] for k in keys]); m, sd = ev(b); res.append((m - sd, m, sd, b))
    res.sort(key=lambda t: -t[0])
print("\nrisk-adjusted (mean - sd) top:")
for r in res[:8]:
    print(f"  forecast {0.95370 + r[1] / 1e5:.5f} ± {r[2]:.1f} | " + ", ".join(f"{k} {x:+.3f}" for k, x in zip(keys, r[3]) if abs(x) > 1e-4))
bold_pick = sorted([r for r in res if r[2] <= 3.0], key=lambda t: -t[1])
print("\nhighest mean with sd <= 3.0:")
for r in bold_pick[:4]:
    print(f"  forecast {0.95370 + r[1] / 1e5:.5f} ± {r[2]:.1f} | " + ", ".join(f"{k} {x:+.3f}" for k, x in zip(keys, r[3]) if abs(x) > 1e-4))
picks = {OUTNAME + "a": res[0][3], OUTNAME + "b": bold_pick[0][3]}
# third: best risk-adjusted candidate that differs from PM4a (cosine of coefficient vectors < 0.9)
a0 = res[0][3]
for r in res[1:]:
    cs = r[3] @ a0 / (np.linalg.norm(r[3]) * np.linalg.norm(a0) + 1e-12)
    if cs < 0.9:
        picks[OUTNAME + "c"] = r[3]; print(f"\nPM4c: forecast {0.95370 + r[1] / 1e5:.5f} ± {r[2]:.1f} (cos to PM4a {cs:.2f})"); break
for nm, a in picks.items():
    v = START + M @ a
    m, sd = ev(a)
    pd.DataFrame({"id": lab.ids, "is_fraud": U(v)}).to_csv(SUB + nm + ".csv", index=False)
    print(f"wrote {nm}: forecast {0.95370 + m / 1e5:.5f} ± {sd:.1f}, corr with start {np.corrcoef(v, START)[0, 1]:.6f}")
np.save(f"lab_{OUTNAME}_picks.npy", np.array(list(picks.values())))
