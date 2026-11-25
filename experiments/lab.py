"""Experiments on the base notebook (FSL v9 fork, public 0.95370): CV-guided moves from a test-only file.

Method
  1. Base file B (test only) -> replayed on OOF: least squares of L(B_test) on member test logit-ranks; same weights on OOF.
  2. A move is  mix = a * L(B) + sum_k w_k * L(m_k)  over clean members (no stacks except wideLM, no test/OOF mismatch).
     Weights come from a logistic regression on OOF with B_OOF scaled x100 (so its coefficient is effectively unpenalised)
     and an L2 penalty (C) on the member weights: small C = small move.
  3. Nested: weights fit on 4 folds, CV change vs B_OOF measured on the 5th. Test mix uses weights fit on all folds.
"""
import os, sys, json, time
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, T, folds

EXP = os.path.join(ROOT, "experiments")
y = pd.read_csv(os.path.join(ROOT, "data", "train.csv"), usecols=[T])[T].values.astype(int)
f = folds(y)
ids = pd.read_csv(os.path.join(ROOT, "data", "sample_submission.csv")).id.values
U = lambda v: (rankdata(v) - 0.5) / len(v)
L = lambda v: logit(U(v))

BO = pd.read_parquet(os.path.join(EXP, "bank2_oof.parquet"))
BT = pd.read_parquet(os.path.join(EXP, "bank2_test.parquet"))
CAT = pd.read_csv(os.path.join(EXP, "bank2_catalog.csv")).set_index("member")
FL = CAT["flags"].fillna("")
WIDE = "goodpjw2008:wide_lm_stack_nested"
MEMBERS = [c for c in BO.columns if c == WIDE or not any(k in FL.get(c, "") for k in ("stack", "test_oof_mismatch", "auc_out_of_range"))]
_XO = _XT = None


def mats():
    global _XO, _XT
    if _XO is None:
        _XO = np.column_stack([L(BO[c].values) for c in MEMBERS]).astype(np.float32)
        _XT = np.column_stack([L(BT[c].values) for c in MEMBERS]).astype(np.float32)
    return _XO, _XT


# ---------------------------------------------------------------- files
Z = np.load(os.path.join(ROOT, "banks_new/amanatar__s6e11-rank1-q17-meta-bundle/rank1_q17_streams.npz"), allow_pickle=False)
GOOD = os.path.join(ROOT, "banks/goodpjw2008__s6e11-compact-lm-seed7")
WT = L(BT[WIDE].values)


def base_files():
    """Test-side logit ranks of the reference files (all reconstructed from public inputs)."""
    AT = L(Z["test_anchor_095370"])
    v3 = AT + 0.06 * (L(np.load(os.path.join(GOOD, "lm7_test_5fold.npy"))) - L(np.load(os.path.join(GOOD, "megalm_test_sha3168.npy"))))
    v3 = L(v3)                                                    # LM ladder v3 output (ranked file)
    fsl9 = L(v3 + 0.05 * (v3 - WT))                               # Fraud Signal Lab v9 = our base notebook
    out = {"Q17_anchor": AT, "LMladder_v3": v3, "FSL_v9_base": fsl9}
    rec = json.load(open(os.path.join(ROOT, "research/notebooks/src_nov13/goodpjw2008_lm-ladder-public-and-cv-up/recipes.json")))
    bank = os.path.join(ROOT, "banks_new/goodpjw2008__s6e11-oof-bank")

    def member(k):
        if k.startswith("s:"):
            return L(Z["test_" + k[2:]])
        if k.startswith("b:"):
            return L(np.load(os.path.join(bank, f"test_{k[2:]}.npy")))
        return WT
    for r, w in rec.items():                                      # goodpjw v4 mixes start from v3 (before ranking? they use logit(U0))
        m = (1 - sum(w.values())) * v3
        for k, x in w.items():
            m = m + x * member(k)
        out[f"gpw_v4_{r}"] = L(m)
    return out


def replay(bt):
    XO, XT = mats()
    A1 = np.c_[XT, np.ones(len(XT))]
    b, *_ = np.linalg.lstsq(A1, bt, rcond=None)
    r2 = 1 - np.var(bt - A1 @ b) / np.var(bt)
    return np.c_[XO, np.ones(len(XO))] @ b, r2


def fit_move(bo, Xo, yy, C):
    m = LogisticRegression(C=C, solver="newton-cholesky", max_iter=200, tol=1e-8)
    m.fit(np.c_[bo[:, None] * 100.0, Xo], yy)
    a, w = m.coef_[0][0] * 100.0, m.coef_[0][1:]
    return a, w


def moves(name, bt, Cs=(1e-4, 3e-4, 1e-3, 3e-3), save=True, quiet=False):
    """CV-guided moves from test-only file bt (logit ranks). Returns rows of results; writes submission files."""
    XO, XT = mats()
    bo, r2 = replay(bt)
    base_auc = roc_auc_score(y, bo)
    if not quiet:
        print(f"[{name}] replay R2 {r2:.4f}, replayed OOF AUC {base_auc:.6f} (optimistic by ~20 pts, same for all moves)", flush=True)
    rows = []
    for C in Cs:
        t0 = time.time(); oof = np.zeros(len(y)); d = []
        for k in range(5):
            a_, b_ = f != k, f == k
            a, w = fit_move(bo[a_], XO[a_], y[a_], C)
            oof[b_] = a * bo[b_] + XO[b_] @ w
            d.append(roc_auc_score(y[b_], oof[b_]) - roc_auc_score(y[b_], bo[b_]))
        a, w = fit_move(bo, XO, y, C)
        mix_t = a * bt + XT @ w
        rel = w / a                                           # move per unit of base
        corr = np.corrcoef(L(mix_t), bt)[0, 1]
        row = dict(base=name, C=C, cv_change_pts=1e5 * np.mean(d), folds_up=int(sum(x > 0 for x in d)),
                   per_fold=np.round(1e5 * np.array(d), 1).tolist(), rank_corr_with_base=corr, move_l1=float(np.abs(rel).sum()),
                   top_moves=", ".join(f"{MEMBERS[j].split(':', 1)[1][:24]} {rel[j]:+.3f}" for j in np.argsort(-np.abs(rel))[:6]))
        rows.append(row)
        if save:
            tag = f"X_{name}_C{C:g}"
            pd.DataFrame({"id": ids, "is_fraud": U(mix_t)}).to_csv(os.path.join(ROOT, "submissions/files", tag + ".csv"), index=False)
        if not quiet:
            print(f"   C={C:g}: nested CV change {row['cv_change_pts']:+.1f} pts ({row['folds_up']}/5 folds) {row['per_fold']} | "
                  f"rank corr with base {corr:.6f} | ({time.time() - t0:.0f}s)\n      top: {row['top_moves']}", flush=True)
    return rows


if __name__ == "__main__":
    F = base_files()
    print(f"members available for moves: {len(MEMBERS)} (clean singles + wideLM)")
    for k, v in F.items():
        bo, r2 = replay(v)
        print(f"{k:22s} replay R2 {r2:.4f} replayed OOF {roc_auc_score(y, bo):.6f} | rank corr with base {np.corrcoef(v, F['FSL_v9_base'])[0, 1]:.6f}")
    print()
    res = moves("FSL_v9_base", F["FSL_v9_base"])
    pd.DataFrame(res).to_csv(os.path.join(EXP, "lab_moves_base.csv"), index=False)
