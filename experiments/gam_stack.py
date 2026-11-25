"""Does a member's value depend on the score range? Stack a small set of family representatives with and without
hinge terms max(0, x - knot) at upper quantiles (fraud lives in the top few percent), nested over the frozen folds.
Compared against the linear stack on the same inputs and against F01. Light: reads single bank columns."""
import os, sys, numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

EXP = os.path.dirname(os.path.abspath(__file__))
y = pd.read_csv(os.path.join(EXP, "../data/train.csv"), usecols=["is_fraud"]).is_fraud.values.astype(int)
fold = np.load(os.path.join(EXP, "folds.npy"))
L = lambda v: logit((rankdata(v) - 0.5) / len(v))


def fr(v):
    o = np.zeros(len(v))
    for k in range(5):
        o[fold == k] = (rankdata(v[fold == k]) - 0.5) / (fold == k).sum()
    return logit(o)


fa = lambda o: np.array([roc_auc_score(y[fold == k], o[fold == k]) for k in range(5)])
COLS = ["goodpjw2008:wide_lm_stack_nested", "amanatar:rank1_q17_streams:megayak_5f_lm", "amanatar:rank1_q17_streams:masaya_gpt2",
        "amanatar:rank1_q17_streams:gpt2_seed2026", "amanatar:rank1_q17_streams:lm7_5fold", "kout:oof_glm_boost_xgb",
        "amanatar:rank1_q17_streams:sameer_glm10f", "amanatar:rank1_q17_streams:yekenot_realmlp", "goodpjw2008:oof_ebm_i25_bag",
        "amanatar:rank1_q17_streams:tabpfn_slimypunk_tp1", "kout:dcnn_bag_oof", "amanatar:rank1_q17_streams:daoviet_gpdvae",
        "amanatar:rank1_q17_streams:megayak_shallow_tree", "amanatar:rank1_q17_streams:sadam_v6_gb_xgb"]
B = pq.read_table(os.path.join(EXP, "bank2_oof.parquet"), columns=COLS).to_pandas()
F = {"C02": L(np.load(os.path.join(EXP, "stack_oof/C02_shiftall_C0.005.npy")))}
for c in COLS:
    F[c.split(":")[-1]] = L(B[c].values)
for extra in sys.argv[1:]:
    F[extra] = L(np.load(os.path.join(EXP, "oof", f"{extra}_oof.npy")))
names = list(F)
QS = (0.90, 0.97, 0.99)


def design(keys, hinge):
    cols = []
    for k in keys:
        x = F[k]; cols.append(x)
        if hinge:
            for q in QS:
                cols.append(np.maximum(0, x - np.quantile(x, q)))
    return np.column_stack(cols)


def nested(X, C):
    o = np.zeros(len(y))
    for k in range(5):
        a, b = fold != k, fold == k
        sc = StandardScaler().fit(X[a])
        m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X[a]), y[a])
        o[b] = m.decision_function(sc.transform(X[b]))
    return o


F01 = 0.5 * fr(F["C02"]) + 0.5 * fr(F["wide_lm_stack_nested"])
ref = fa(F01)
print(f"F01 fold-mean {ref.mean():.6f}")
for label, keys in [("C02 + wideLM", ["C02", "wide_lm_stack_nested"]), ("all inputs", names)]:
    for hinge in (False, True):
        for C in (0.01, 0.1):
            v = nested(design(keys, hinge), C)
            d = 1e5 * (fa(v) - ref)
            print(f"  {label:14s} hinge={str(hinge):5s} C={C:<5} fold-mean {fa(v).mean():.6f}  vs F01 {d.mean():+.1f} pts ({int((d > 0).sum())}/5) {np.round(d, 1).tolist()}", flush=True)
