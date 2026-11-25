"""Light (no full bank load) gain check for an own member: python3 member_gain.py <name> [<name2> ...]
Reads experiments/oof/<name>_{oof,test}.npy. Reports AUC, correlation with the C02 stack (OOF and test), and the
nested gain (fit on 4 folds, score the 5th) of [C02, member] over C02 and of [C02, wideLM, member] over [C02, wideLM]."""
import sys, os, numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

EXP = os.path.dirname(os.path.abspath(__file__))
y = pd.read_csv(os.path.join(EXP, "../data/train.csv"), usecols=["is_fraud"]).is_fraud.values.astype(int)
fold = np.load(os.path.join(EXP, "folds.npy"))
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
S_o = L(np.load(os.path.join(EXP, "stack_oof/C02_shiftall_C0.005.npy")))
S_t = L(np.load(os.path.join(EXP, "stack_oof/C02_shiftall_C0.005_test.npy")))
W_o = L(pq.read_table(os.path.join(EXP, "bank2_oof.parquet"), columns=["goodpjw2008:wide_lm_stack_nested"]).to_pandas().iloc[:, 0].values)


def nested_gain(base, add):
    g = []
    for k in range(5):
        a, b = fold != k, fold == k
        X0, X1 = np.column_stack(base), np.column_stack(base + [add])
        p0 = LogisticRegression(C=1.0, max_iter=1000).fit(X0[a], y[a]).decision_function(X0[b])
        p1 = LogisticRegression(C=1.0, max_iter=1000).fit(X1[a], y[a]).decision_function(X1[b])
        g.append(1e5 * (roc_auc_score(y[b], p1) - roc_auc_score(y[b], p0)))
    w = LogisticRegression(C=1.0, max_iter=1000).fit(np.column_stack(base + [add]), y).coef_[0]
    return np.array(g), w


for name in sys.argv[1:]:
    o = np.load(os.path.join(EXP, "oof", f"{name}_oof.npy")); t = np.load(os.path.join(EXP, "oof", f"{name}_test.npy"))
    Lo, Lt = L(o), L(t)
    fa = [roc_auc_score(y[fold == k], o[fold == k]) for k in range(5)]
    print(f"[{name}] OOF AUC {roc_auc_score(y, o):.5f} folds {np.round(fa, 5).tolist()} | corr with C02: OOF {np.corrcoef(S_o, Lo)[0, 1]:.4f} test {np.corrcoef(S_t, Lt)[0, 1]:.4f}")
    for lab, base in [("C02 + member", [S_o]), ("C02 + wideLM + member", [S_o, W_o])]:
        g, w = nested_gain(base, Lo)
        print(f"   {lab:24s} nested gain {g.mean():+.1f} pts ({int((g > 0).sum())}/5) {np.round(g, 1).tolist()}  weights {np.round(w, 3).tolist()}")
