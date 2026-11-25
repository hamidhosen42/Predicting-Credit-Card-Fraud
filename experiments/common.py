"""Shared utilities: data loading, canonical folds, experiment logging."""
import os, json, time, csv
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OOF_DIR = os.path.join(ROOT, "experiments", "oof")
os.makedirs(OOF_DIR, exist_ok=True)
T = "is_fraud"
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
        "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
       "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score",
       "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
FEATS = NUM + CAT + BOOL
N_FOLDS = 5
FOLD_SEED = 42  # FROZEN canonical fold assignment — never change


def load():
    tr = pd.read_csv(os.path.join(DATA, "train.csv"))
    te = pd.read_csv(os.path.join(DATA, "test.csv"))
    for df in (tr, te):
        for c in BOOL:
            df[c] = df[c].astype(int)
        for c in CAT:
            df[c] = df[c].astype("category")
    for c in CAT:  # identical category codes in train and test
        cats = sorted(set(tr[c].cat.categories) | set(te[c].cat.categories))
        tr[c] = tr[c].cat.set_categories(cats); te[c] = te[c].cat.set_categories(cats)
    tr[T] = tr[T].astype(int)
    return tr, te


def folds(y):
    path = os.path.join(ROOT, "experiments", "folds.npy")
    if os.path.exists(path):
        f = np.load(path)
        assert len(f) == len(y)
        return f
    f = np.zeros(len(y), dtype=np.int8)
    for k, (_, va) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=FOLD_SEED).split(np.zeros(len(y)), y)):
        f[va] = k
    np.save(path, f)
    return f


def fold_aucs(y, oof, f):
    return [roc_auc_score(y[f == k], oof[f == k]) for k in range(N_FOLDS)]


def log(row: dict):
    path = os.path.join(ROOT, "experiments", "experiments.csv")
    cols = ["experiment_id", "parent_id", "hypothesis", "change", "dataset", "features", "preprocessing", "model",
            "hyperparameters", "seed", "folds", "validation", "cv_score", "cv_std", "public_lb", "private_proxy",
            "runtime", "memory", "leakage_risk", "overfit_risk", "result", "decision", "notes"]
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in cols})
