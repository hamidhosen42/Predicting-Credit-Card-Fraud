"""Is the C02 stack over-weighting the LM family out of sample? Per fold: inner 5-fold CV of LR on [stack, LM] vs [stack]."""
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
y = pd.read_csv("../data/train.csv", usecols=["is_fraud"]).is_fraud.values.astype(int)
fold = np.load("folds.npy")
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
lms = ["amanatar:rank1_q17_streams:megayak_5f_lm", "amanatar:rank1_q17_streams:masaya_gpt2",
       "amanatar:rank1_q17_streams:gpt2_seed2026", "amanatar:rank1_q17_streams:lm7_5fold"]
others = ["goodpjw2008:wide_lm_stack_nested", "goodpjw2008:oof_gb_bag5"]
B = pq.read_table("bank2_oof.parquet", columns=lms + others).to_pandas()
S = np.load("stack_oof/C02_shiftall_C0.005.npy")
def inner(X, yb):
    p = np.zeros(len(yb))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, yb):
        p[te] = LogisticRegression(C=1.0, max_iter=1000).fit(X[tr], yb[tr]).decision_function(X[te])
    return p
rows = []
for k in range(5):
    b = fold == k; yb = y[b]
    s = L(S[b]); lmmean = np.mean([L(B[c].values[b]) for c in lms], 0)
    p0 = inner(s[:, None], yb)
    for nm, add in [("megayak", L(B[lms[0]].values[b])), ("LMmean4", lmmean), ("gb_bag5", L(B[others[1]].values[b])), ("wideLM", L(B[others[0]].values[b]))]:
        X = np.column_stack([s, add]); p1 = inner(X, yb)
        w = LogisticRegression(C=1.0, max_iter=1000).fit(X, yb).coef_[0]
        rows.append((k, nm, 1e5 * (roc_auc_score(yb, p1) - roc_auc_score(yb, p0)), w[1] / w[0]))
R = pd.DataFrame(rows, columns=["fold", "add", "gain_pts", "rel_weight"])
print(R.pivot(index="add", columns="fold", values="gain_pts").round(1).assign(mean=lambda d: d.mean(1).round(1)))
print(R.pivot(index="add", columns="fold", values="rel_weight").round(3).assign(mean=lambda d: d.mean(1).round(3)))
