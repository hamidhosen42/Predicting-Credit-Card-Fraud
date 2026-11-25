"""Feature-engineering variants. build(name, tr, te, y, folds) -> Xtr, Xte, feats, cat_cols"""
import numpy as np, pandas as pd
from common import FEATS, CAT, NUM, BOOL


def build(name, tr, te, y, f):
    Xtr, Xte = tr[FEATS].copy(), te[FEATS].copy()
    cats = list(CAT)
    if name == "base":
        pass
    elif name == "num_as_cat":
        # Playground trick: low/moderate-cardinality numerics also as categoricals (synthetic-generator artifacts)
        for c in NUM:
            nc = c + "_cat"
            allv = pd.concat([Xtr[c], Xte[c]])
            vc = allv.value_counts()
            keep = vc[vc >= 30].index
            code = lambda s: pd.Categorical(s.where(s.isin(keep), -1), categories=sorted(set(keep) | {-1}))
            Xtr[nc], Xte[nc] = code(Xtr[c]), code(Xte[c])
            cats.append(nc)
    elif name == "count":
        # value-frequency encodings computed on train+test (unsupervised, no target)
        for c in NUM + CAT:
            allv = pd.concat([Xtr[c].astype(str), Xte[c].astype(str)])
            vc = allv.value_counts()
            Xtr[c + "_cnt"] = Xtr[c].astype(str).map(vc).values; Xte[c + "_cnt"] = Xte[c].astype(str).map(vc).values
    elif name == "domain":
        for X in (Xtr, Xte):
            X["amt_to_bal"] = X.amount_usd / (X.account_balance_usd + 1)
            X["n_flags"] = X[BOOL].sum(1)
            X["risk_x_vel"] = X.merchant_risk_score * X.velocity_score
            X["amt_cents"] = np.round(X.amount_usd * 100) % 100
            X["bal_cents"] = np.round(X.account_balance_usd * 100) % 100
            X["night"] = X.time_of_day_hour.isin([0, 1, 2, 3, 4, 5]).astype(int)
            X["log_amt"] = np.log1p(X.amount_usd)
    else:
        raise ValueError(name)
    return Xtr, Xte, list(Xtr.columns), cats
