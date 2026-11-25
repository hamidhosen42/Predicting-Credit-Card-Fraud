"""2026-11-22: nested search for new zero-fraud zones. For each held-out fold k: on the other 4 folds (rows outside zones 1-4),
find 2-column corner boxes (quantile grid, each column low or high tail; base = all rows or the 8-flags-clean rows) with no fraud
and >= MINN rows; take the union; on fold k count frauds inside and read the AUC change of F13Z (F13 + zones) with the new rows
sent to the bottom. Usage: python3 zone_search.py MINN [ORIG]  (ORIG=1 also requires no fraud in the original 20k)"""
import sys, os, itertools, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import stack2 as S
MINN = int(sys.argv[1]); ORIG = len(sys.argv) > 2 and sys.argv[2] == "1"
y, f = S.y, S.f
tr = pd.read_csv("../data/train.csv"); og = pd.read_csv("../banks_new/milanfx__s6e11originaldata/credit_card_fraud_2026.csv")
NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months", "customer_age",
       "account_balance_usd", "velocity_score", "time_of_day_hour", "merchant_risk_score"]
FLAGS = ["is_new_merchant", "is_foreign_transaction", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
def masks(d):
    b = lambda c: d[c].astype(str).isin(["True", "1", "1.0"]).values
    v, m = d.velocity_score.values, d.merchant_risk_score.values
    clean = (d.cvv_retry_count.values == 0) & (d.prior_disputes.values == 0) & ~np.any([b(c) for c in FLAGS], 0)
    z = (m < 13.1) | ((v <= 4.1) & (m <= 20.0)) | (clean & (((v <= 4.1) & (m <= 33.8)) | ((v <= 6.0) & (m <= 25.0))))
    return clean, z
clean, Z = masks(tr); oclean, oZ = masks(og); oy = og.is_fraud.astype(int).values
def fr(v):
    o = np.zeros(len(v))
    for k in range(5): o[f == k] = (rankdata(v[f == k]) - 0.5) / (f == k).sum()
    return logit(o)
W = fr(S.BO["goodpjw2008:wide_lm_stack_nested"].values)
DD = os.path.join(S.ROOT, "banks_new/kout__dhananjayk2609__s6e11-fraud-part-3-final-blend-lb-0-953/oof/")
F13 = (fr(np.load(os.path.join(S.SOOF, "C04_pool_with_LM_lmA.npy"))) + W + fr(np.load(DD + "18_wide_stack_oof.npy"))) / 3
F13Z = F13 - 20 * Z
QS = np.linspace(0.02, 0.6, 30)
def search(fit):
    """boxes (base, c1, dir1, t1, c2, dir2, t2) with 0 fraud and >= MINN fitting rows outside Z."""
    out = []
    for base in ("all", "clean"):
        bm = fit & ~Z & (clean if base == "clean" else True)
        for c1, c2 in itertools.combinations(NUM, 2):
            for d1, d2 in itertools.product((1, -1), repeat=2):
                a, b = d1 * tr[c1].values, d2 * tr[c2].values          # low tail of a and b
                ta, tb = np.quantile(a[bm], QS), np.quantile(b[bm], QS)
                ia, ib = np.searchsorted(ta, a, "left"), np.searchsorted(tb, b, "left")   # box j: a <= ta[j]
                ok = bm & (ia < len(QS)) & (ib < len(QS))
                H = np.zeros((len(QS), len(QS))); Hf = np.zeros_like(H)
                np.add.at(H, (ia[ok], ib[ok]), 1); np.add.at(Hf, (ia[ok], ib[ok]), y[ok])
                C, Cf = H.cumsum(0).cumsum(1), Hf.cumsum(0).cumsum(1)
                good = (Cf == 0) & (C >= MINN)
                for i, j in zip(*np.nonzero(good)):
                    if (i + 1 < len(QS) and good[i + 1, j]) or (j + 1 < len(QS) and good[i, j + 1]): continue   # keep maximal
                    out.append((base, c1, d1, ta[i], c2, d2, tb[j], int(C[i, j])))
    return out
def apply(boxes, d, cl):
    m = np.zeros(len(d), bool)
    for base, c1, d1, t1, c2, d2, t2, _ in boxes:
        m |= (d1 * d[c1].values <= t1) & (d2 * d[c2].values <= t2) & (cl if base == "clean" else True)
    return m
fa = lambda o, k: roc_auc_score(y[f == k], o[f == k])
tot = []
for k in range(5):
    bx = search(f != k)
    if ORIG:
        bx = [b for b in bx if oy[apply([b], og, oclean) & ~oZ].sum() == 0]
    m = apply(bx, tr, clean) & ~Z
    hk = (f == k)
    d = 1e5 * (fa(F13Z - 20 * m, k) - fa(F13Z, k))
    tot.append(d)
    print(f"fold {k}: {len(bx)} boxes, new rows on held-out fold {int((m & hk).sum())}, frauds there {int(y[m & hk].sum())}, AUC change {d:+.2f} pts", flush=True)
print(f"MINN {MINN} ORIG {ORIG}: mean {np.mean(tot):+.2f} pts ({sum(t > 0 for t in tot)}/5)")
