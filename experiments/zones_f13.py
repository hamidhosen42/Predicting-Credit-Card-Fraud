"""2026-11-21: zero-fraud zones (goodpjw board notebook v8, from daoviet / Weni Mohamed) applied to our honest F13 OOF.
Zones are fixed rules found on all training rows, so this in-sample reading is optimistic; goodpjw's nested refit is +1 to +2."""
import os, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import stack2 as S
from common import load
y, f = S.y, S.f
tr, te = load()
def fr(v):
    o = np.zeros(len(v))
    for k in range(5): o[f == k] = (rankdata(v[f == k]) - 0.5) / (f == k).sum()
    return logit(o)
fa = lambda o: np.array([roc_auc_score(y[f == k], o[f == k]) for k in range(5)])
W_o = fr(S.BO["goodpjw2008:wide_lm_stack_nested"].values)
DD = os.path.join(S.ROOT, "banks_new/kout__dhananjayk2609__s6e11-fraud-part-3-final-blend-lb-0-953/oof/")
D_o = fr(np.load(DD + "18_wide_stack_oof.npy")); r1 = fr(np.load(os.path.join(S.SOOF, "C04_pool_with_LM_lmA.npy")))
F13 = (r1 + W_o + D_o) / 3
def zones(d):
    b = lambda c: d[c].astype(str).isin(["True", "1", "1.0"]).values
    v, m = d.velocity_score.values, d.merchant_risk_score.values
    clean = (d.cvv_retry_count.values == 0) & (d.prior_disputes.values == 0) & ~b("is_new_merchant") & ~b("is_foreign_transaction") \
        & ~b("used_vpn") & ~b("ip_country_mismatch") & ~b("billing_shipping_mismatch") & ~b("is_ai_generated_scam_attempt")
    z1 = m < 13.1; z2 = (v <= 4.1) & (m <= 20.0); z34 = clean & (((v <= 4.1) & (m <= 33.8)) | ((v <= 6.0) & (m <= 25.0)))
    return z1, z2, z34
Z = zones(tr); ZT = zones(te)
ref = fa(F13); print(f"F13 fold-mean {ref.mean():.6f}")
for nm, z in [("z1", Z[0]), ("z1|z2", Z[0] | Z[1]), ("all4", Z[0] | Z[1] | Z[2])]:
    print(f"{nm:6s} train rows {z.sum():6d} frauds {int(y[z].sum())}  test rows {(ZT[0] if nm=='z1' else (ZT[0]|ZT[1]) if nm=='z1|z2' else (ZT[0]|ZT[1]|ZT[2])).sum()}")
    v = F13 - 20 * z
    d = 1e5 * (fa(v) - ref); print(f"   F13 + {nm} to bottom: {d.mean():+.2f} pts ({(d > 0).sum()}/5) {np.round(d, 2).tolist()}")
# already present in F13? share of zone rows in F13's bottom
z = Z[0] | Z[1] | Z[2]
print("mean F13 rank-pct of all-zone rows per fold:", round(float(np.mean([(rankdata(F13[f == k])[z[f == k]] / (f == k).sum()).mean() for k in range(5)])), 4))
np.save("stack_oof/zones_test_all4.npy", ZT[0] | ZT[1] | ZT[2])
