"""Early read on the own LM from fold 0 only (light on memory: reads single bank columns).
Compares the LM with the public LMs on fold-0 rows and estimates its gain on top of the C02 stack / F01
with an inner 5-fold CV inside fold 0 (2-3 feature LR, so weights are stable)."""
import sys, numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

TAG = sys.argv[1] if len(sys.argv) > 1 else "lmA"
FOLD = int(sys.argv[2]) if len(sys.argv) > 2 else 0
y = pd.read_csv("../data/train.csv", usecols=["is_fraud"]).is_fraud.values.astype(int)
fold = np.load("folds.npy")
a, b = fold != FOLD, np.where(fold == FOLD)[0]
yb = y[b]
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
ll = np.load(f"lm/{TAG}/oof_{FOLD}.npy").astype(np.float64)
prior = y[a].mean()
lm = np.logaddexp.reduce(ll[:, :, 1], 1) - np.logaddexp.reduce(ll[:, :, 0], 1) + np.log(prior / (1 - prior))
print(f"own LM fold {FOLD}: AUC {roc_auc_score(yb, lm):.6f}  (orders 1/2/4/8: " + " ".join(
    f"{roc_auc_score(yb, np.logaddexp.reduce(ll[:, :k, 1], 1) - np.logaddexp.reduce(ll[:, :k, 0], 1)):.5f}" for k in (1, 2, 4, 8)) + ")")
cols = ["amanatar:rank1_q17_streams:megayak_5f_lm", "amanatar:rank1_q17_streams:masaya_gpt2",
        "amanatar:rank1_q17_streams:gpt2_seed2026", "amanatar:rank1_q17_streams:lm7_5fold",
        "goodpjw2008:wide_lm_stack_nested", "goodpjw2008:oof_gb_bag5"]
B = pq.read_table("bank2_oof.parquet", columns=cols).to_pandas()
for c in cols:
    v = B[c].values[b]
    print(f"  {c.split(':')[-1]:22s} fold AUC {roc_auc_score(yb, v):.6f}  rank corr with own LM {np.corrcoef(L(v), L(lm))[0, 1]:.4f}")
stack = L(np.load("stack_oof/C02_shiftall_C0.005.npy")[b])
wide = L(B["goodpjw2008:wide_lm_stack_nested"].values[b])
mega = L(B["amanatar:rank1_q17_streams:megayak_5f_lm"].values[b])
own = L(lm)
F01 = L(0.5 * stack + 0.5 * wide)


def inner(Xs, C=1.0):
    X = np.column_stack(Xs)
    p = np.zeros(len(yb))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, yb):
        p[te] = LogisticRegression(C=C, max_iter=1000).fit(X[tr], yb[tr]).decision_function(X[te])
    return p


def show(name, base, add):
    p0, p1 = inner(base), inner(base + add)
    w = LogisticRegression(C=1.0, max_iter=1000).fit(np.column_stack(base + add), yb).coef_[0]
    print(f"  {name:38s} {roc_auc_score(yb, p0):.6f} -> {roc_auc_score(yb, p1):.6f}  gain {1e5 * (roc_auc_score(yb, p1) - roc_auc_score(yb, p0)):+.1f} pts  weights {np.round(w, 3).tolist()}")
    return p1


print(f"fold {FOLD} reference: C02 stack {roc_auc_score(yb, stack):.6f}  F01 {roc_auc_score(yb, F01):.6f}  wideLM {roc_auc_score(yb, wide):.6f}")
print("inner 5-fold CV inside the fold (gain of adding the LM):")
show("C02 stack + own LM", [stack], [own])
show("C02 stack + megayak LM (already inside)", [stack], [mega])
p = show("F01 + own LM", [F01], [own])
show("C02 stack + wideLM  (= F01-like)", [stack], [wide])
show("C02 stack + wideLM + own LM", [stack, wide], [own])
