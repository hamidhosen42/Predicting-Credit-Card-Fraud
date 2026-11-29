"""E36: expanded zero-fraud zones (monya1 v2 / mzishran extensions, rule-based, label-free on test) inside honest F14N."""
import numpy as np, pandas as pd, rx
from sklearn.metrics import roc_auc_score
y, f, S = rx.y, rx.f, rx.S
FL = ['cvv_retry_count', 'prior_disputes', 'is_new_merchant', 'is_foreign_transaction', 'used_vpn', 'ip_country_mismatch', 'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']
tr, te = pd.read_csv("../data/train.csv"), pd.read_csv("../data/test.csv")
og = pd.read_csv("../banks_new/milanfx__s6e11originaldata/credit_card_fraud_2026.csv")
for d in (tr, te, og):
    for c in FL: d[c] = d[c].astype(str).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}).fillna(d[c] if d[c].dtype != object else 0).astype(float)
def v1(d):
    r, v = d.merchant_risk_score.values, d.velocity_score.values; c = (d[FL] == 0).all(1).values
    return (r < 13.1) | ((v <= 4.1) & (r <= 20.0)) | (c & (((v <= 4.1) & (r <= 33.8)) | ((v <= 6.0) & (r <= 25.0))))
def v2(d):
    r, v = d.merchant_risk_score.values, d.velocity_score.values; c = (d[FL] == 0).all(1).values
    za = (r < 13.1) | ((v <= 4.1) & (r <= 21.5)) | ((v <= 5.8) & (r <= 20.1)) | ((v <= 10.0) & (r <= 13.6))
    zc = c & (((v <= 4.1) & (r <= 34.6)) | ((v <= 6.0) & (r <= 25.3)) | ((v <= 10.0) & (r <= 16.8)))
    return za | zc
z1t, z2t = v1(tr), v2(tr); print(f"X v1 matches our zones: {(z1t == rx.z).mean():.6f}")
for n, z in (("v1", z1t), ("v2", z2t)):
    print(f"X {n}: train rows {z.sum()} frauds {int(y[z].sum())} | per fold frauds {[int(y[z & (f==k)].sum()) for k in range(5)]} | test rows {v2(te).sum() if n=='v2' else v1(te).sum()} | original rows {(v2(og) if n=='v2' else v1(og)).sum()} frauds {int(og.is_fraud.values[v2(og) if n=='v2' else v1(og)].sum())}")
add = z2t & ~z1t; print(f"X added train rows {add.sum()}, frauds {int(y[add].sum())}; added test rows {(v2(te) & ~v1(te)).sum()}")
b = rx.base(); r = b["r"]
o2 = rx.fr((rx.fr(r["oof"]) + rx.W_o + rx.D_o) / 3 - 20 * z2t)
d = 1e5 * (rx.fa(o2) - b["folds"]); print(f"X F14N with v2 zones: {rx.fa(o2).mean():.6f} {d.mean():+.2f} ({(d>0).sum()}/5) {np.round(d,2).tolist()}")
noz = rx.fr((rx.fr(r["oof"]) + rx.W_o + rx.D_o) / 3); print(f"X where added rows sit (no push): neg-percentile median {np.median([(noz[y==0] < x).mean() for x in noz[add][:2000]]):.3f}")
np.save("stack_oof/zones_test_v2.npy", v2(te)); np.save("../research/E36_zones_v2_train.npy", z2t)
