"""Per-member OOF->test transfer diagnostic against a trusted reference set (goodpjw2008 oof-bank core members)."""
import os, sys, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, T
y = pd.read_csv(os.path.join(ROOT, "data", "train.csv"), usecols=[T])[T].values.astype(int)
BO = pd.read_parquet("bank2_oof.parquet"); BT = pd.read_parquet("bank2_test.parquet")
CAT = pd.read_csv("bank2_catalog.csv").set_index("member")
man = pd.read_csv(os.path.join(ROOT, "banks_new/goodpjw2008__s6e11-oof-bank/manifest.csv"))
ref = [f"goodpjw2008:oof_{n}" for n in man.name[man.core]]
ref = [r for r in ref if r in BO.columns]
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
RO = np.column_stack([L(BO[c].values) for c in ref] + [np.ones(len(BO))])
RT = np.column_stack([L(BT[c].values) for c in ref] + [np.ones(len(BT))])
rows = []
for c in BO.columns:
    keep = [i for i, r in enumerate(ref) if r != c] + [len(ref)]
    A, B = RO[:, keep], RT[:, keep]
    yo, yt = L(BO[c].values), L(BT[c].values)
    beta, *_ = np.linalg.lstsq(A, yo, rcond=None)
    bt, *_ = np.linalg.lstsq(B, yt, rcond=None)
    so = np.var(yo - A @ beta); st = np.var(yt - B @ beta); sb = np.var(yt - B @ bt)
    rows.append(dict(member=c, auc=roc_auc_score(y, BO[c].values), resid_oof=so, resid_test_oofbeta=st, resid_test_best=sb,
                     shift=(st - sb) / so, ratio=sb / so, coef_dist=np.abs(beta - bt)[:-1].sum(), flags=CAT["flags"].get(c, "")))
D = pd.DataFrame(rows).sort_values("shift", ascending=False)
D.to_csv("transfer_diag.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
print(f"reference: {len(ref)} core members")
print(D.head(45).round(4).to_string(index=False))
print("...\nshift quantiles:", D["shift"].quantile([.1, .25, .5, .75, .9, .95]).round(4).to_dict())
