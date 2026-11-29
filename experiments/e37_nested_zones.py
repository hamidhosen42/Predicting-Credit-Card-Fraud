"""E37: nested greedy zero-fraud box search beyond zones v2. Boxes = merchant_risk <= a  AND  (feat <= b or feat >= b) [AND clean].
Chosen on 4 folds only (0 frauds there, size >= MIN), applied to the held-out fold -> unbiased fold frauds + OOF gain."""
import numpy as np, pandas as pd, rx, time
y, f = rx.y, rx.f; t0 = time.time()
FL = ['cvv_retry_count', 'prior_disputes', 'is_new_merchant', 'is_foreign_transaction', 'used_vpn', 'ip_country_mismatch', 'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']
tr, te = pd.read_csv("../data/train.csv"), pd.read_csv("../data/test.csv")
for d in (tr, te):
    for c in FL: d[c] = d[c].astype(str).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}).astype(float)
Z2tr = np.load("../research/E36_zones_v2_train.npy"); Z2te = np.load("stack_oof/zones_test_v2.npy")
NUM = ["velocity_score", "txn_count_last_24h", "distance_from_home_km", "amount_usd", "hours_since_last_txn", "card_age_months", "account_balance_usd", "customer_age", "cvv_retry_count", "prior_disputes", "time_of_day_hour"]
cl_tr, cl_te = (tr[FL] == 0).all(1).values, (te[FL] == 0).all(1).values
R = tr.merchant_risk_score.values; Rte = te.merchant_risk_score.values
qa = np.unique(np.quantile(R, np.linspace(0.02, 0.6, 30)))
def search(mask_rows, base_zone, n_boxes=3, MIN=300):
    """greedy boxes using only rows in mask_rows; returns list of (a, feat, dir, b, clean)."""
    boxes, cur = [], base_zone.copy()
    for _ in range(n_boxes):
        best = None
        for feat in NUM:
            x = tr[feat].values; qb = np.unique(np.quantile(x, np.linspace(0.02, 0.98, 30)))
            for dirn in ("le", "ge"):
                for cln in (False, True):
                    for a in qa:
                        m0 = mask_rows & ~cur & (R <= a) & (cl_tr if cln else True)
                        if m0.sum() < MIN: continue
                        for b in qb:
                            m = m0 & ((x <= b) if dirn == "le" else (x >= b))
                            n = m.sum()
                            if n >= MIN and (best is None or n > best[0]) and y[m].sum() == 0: best = (n, (a, feat, dirn, b, cln))
        if best is None: break
        boxes.append(best[1]); cur = cur | apply(tr, best[1], cl_tr)
    return boxes
def apply(d, box, cl):
    a, feat, dirn, b, cln = box; x = d[feat].values
    return (d.merchant_risk_score.values <= a) & ((x <= b) if dirn == "le" else (x >= b)) & (cl if cln else True)
b0 = rx.base(); r = b0["r"]; noz = (rx.fr(r["oof"]) + rx.W_o + rx.D_o) / 3
Znest = Z2tr.copy(); log = []
for k in range(5):
    boxes = search(f != k, Z2tr)
    add = np.zeros(len(y), bool)
    for bx in boxes: add |= apply(tr, bx, cl_tr)
    add &= ~Z2tr; fk = add & (f == k)
    log.append((k, len(boxes), int(add[f != k].sum()), int(fk.sum()), int(y[fk].sum())))
    Znest[fk] = True
    print(f"X fold {k}: boxes {boxes} | added rows train {add[f!=k].sum()} heldout {fk.sum()} heldout frauds {int(y[fk].sum())} | {(time.time()-t0)/60:.1f} min", flush=True)
o_v2 = rx.fr(noz - 20 * Z2tr); o_n = rx.fr(noz - 20 * Znest)
d = 1e5 * (rx.fa(o_n) - rx.fa(o_v2)); print(f"X NESTED gain over v2 zones: {d.mean():+.2f} ({(d>0).sum()}/5) {np.round(d,2).tolist()}")
full = search(np.ones(len(y), bool), Z2tr); print("X full-train boxes:", full)
Ztr3, Zte3 = Z2tr.copy(), Z2te.copy()
for bx in full: Ztr3 |= apply(tr, bx, cl_tr); Zte3 |= apply(te, bx, cl_te)
print(f"X v3 zones: train {Ztr3.sum()} (frauds {int(y[Ztr3].sum())}), test {Zte3.sum()} (+{(Zte3 & ~Z2te).sum()})")
np.save("../research/E37_zones_v3_train.npy", Ztr3); np.save("stack_oof/zones_test_v3.npy", Zte3)
