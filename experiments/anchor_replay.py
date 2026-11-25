"""Replay public ladder files on OOF: decompose a test-only file into bank members (least squares on test logit ranks),
apply the same weights to the members' OOF logit ranks, and score that on the training labels.

Usage: python3 anchor_replay.py
Reads bank2_* and the anchor files; prints R^2 (in-sample and on held-out test halves), replayed OOF AUC, and the noise
of the replayed-vs-stack gap on public-sized (60k) and private-sized (240k) random subsets.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, T, folds

y = pd.read_csv(os.path.join(ROOT, "data", "train.csv"), usecols=[T])[T].values.astype(int)
f = folds(y)
EXP = os.path.join(ROOT, "experiments")
BO = pd.read_parquet(os.path.join(EXP, "bank2_oof.parquet"))
BT = pd.read_parquet(os.path.join(EXP, "bank2_test.parquet"))
CAT = pd.read_csv(os.path.join(EXP, "bank2_catalog.csv")).set_index("member")
L = lambda v: logit((rankdata(v) - 0.5) / len(v))

z = np.load(os.path.join(ROOT, "banks_new/amanatar__s6e11-rank1-q17-meta-bundle/rank1_q17_streams.npz"), allow_pickle=False)
anchors = {"anchor_095370 (Q17)": z["test_anchor_095370"]}
pf = os.path.join(ROOT, "public_files")
for d in sorted(os.listdir(pf)):
    p = os.path.join(pf, d, "submission.csv")
    if os.path.exists(p):
        anchors[d.split("__")[1][:40]] = pd.read_csv(p).is_fraud.values
for nm, p in [("strike9_095330", "banks_new/moranzavdi__s6e11-strike9-lb-095330"), ("strike10_095340", "banks_new/amanatar__s6e11-strike10-podium-apex-095340")]:
    d = os.path.join(ROOT, p)
    if os.path.isdir(d):
        for fn in os.listdir(d):
            if fn.endswith(".csv"):
                s = pd.read_csv(os.path.join(d, fn))
                if len(s) == 299984 and "is_fraud" in s:
                    anchors[f"{nm}:{fn[:30]}"] = s.is_fraud.values

flags = CAT["flags"].fillna("")
members = [c for c in BO.columns if not any(k in flags.get(c, "") for k in ("stack", "test_oof_mismatch", "auc_out_of_range"))]
stacks = [c for c in BO.columns if "stack" in flags.get(c, "")]
print(f"members (clean singles): {len(members)}; stacks: {len(stacks)}")
XO = np.column_stack([L(BO[c].values) for c in members])
XT = np.column_stack([L(BT[c].values) for c in members])
XO1, XT1 = np.c_[XO, np.ones(len(XO))], np.c_[XT, np.ones(len(XT))]
wide = "goodpjw2008:wide_lm_stack_nested"
W_OOF = L(BO[wide].values) if wide in BO else None
rng = np.random.default_rng(0)
half = rng.random(len(XT)) < 0.5

for name, a in anchors.items():
    A = L(a)
    coef, *_ = np.linalg.lstsq(XT1, A, rcond=None)
    r2 = 1 - np.var(A - XT1 @ coef) / np.var(A)
    c1, *_ = np.linalg.lstsq(XT1[half], A[half], rcond=None)        # held-out R^2: fit on one test half, score the other
    r2h = 1 - np.var(A[~half] - XT1[~half] @ c1) / np.var(A[~half])
    rep = XO1 @ coef
    au = roc_auc_score(y, rep)
    fa = [roc_auc_score(y[f == k], rep[f == k]) for k in range(5)]
    line = f"{name:42s} R2={r2:.4f} heldout_R2={r2h:.4f} replay_OOF_AUC={au:.6f} folds={np.round(fa, 5).tolist()}"
    if W_OOF is not None:
        line += f" | vs wide_lm_stack {roc_auc_score(y, W_OOF):.6f}: {(au - roc_auc_score(y, W_OOF)) * 1e5:+.1f} pts"
    print(line, flush=True)
    top = pd.Series(coef[:-1], index=members).sort_values()
    print("    most negative:", ", ".join(f"{k.split(':', 1)[1][:28]} {v:+.3f}" for k, v in top.head(4).items()))
    print("    most positive:", ", ".join(f"{k.split(':', 1)[1][:28]} {v:+.3f}" for k, v in top.tail(5).items()))
