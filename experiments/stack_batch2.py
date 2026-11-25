"""Stack batch 2 (S101+) on the full 139-member bank."""
import os, sys
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stack_oof"), exist_ok=True)
import numpy as np, pandas as pd
from stack import run, BO, y
from sklearn.metrics import roc_auc_score
ALL = list(BO.columns)
auc = {c: roc_auc_score(y, BO[c]) for c in ALL}
STK_KEYS = ["stack", "nested", "sovereign", "12stream", "hybrid", "trigen", "synergy", "daoviet", "xiao"]
STACKED = [c for c in ALL if any(s in c.lower() for s in STK_KEYS)]
LM = [c for c in ALL if any(s in c.lower() for s in ["lm", "gpt", "masayakawamata"])]
RAW = [c for c in ALL if c not in STACKED]
print("STACKED:", STACKED); print("LM:", LM); print(len(RAW), "raw members", flush=True)
top = lambda cols, n: sorted(cols, key=lambda c: -auc[c])[:n]
which = sys.argv[1] if len(sys.argv) > 1 else "all"
J = [
 ("S101_best_single", top(ALL,1), "mean", {}, "reference: best single member"),
 ("S102_lr_raw_C05", RAW, "lr", dict(C=0.05), "LR stack, all non-stacked members"),
 ("S103_lr_raw_C01", RAW, "lr", dict(C=0.01), "stronger L2"),
 ("S104_lr_raw_pos", RAW, "lr", dict(C=0.05, pos=True), "non-negative weights (private-robust)"),
 ("S105_lr_all_C05", ALL, "lr", dict(C=0.05), "incl. stacked members"),
 ("S106_lr_all_pos", ALL, "lr", dict(C=0.05, pos=True), "incl. stacked, non-neg"),
 ("S107_hill_raw", RAW, "hill", {}, "Caruana greedy on raw"),
 ("S108_hill_all", ALL, "hill", {}, "Caruana greedy incl stacked"),
 ("S109_lr_raw_noLM", [c for c in RAW if c not in LM], "lr", dict(C=0.05), "ablation: remove LM members"),
 ("S110_mean_stacks3", ["goodpjw2008:wide_lm_stack_nested","amanatar:oof_sovereign_dediluted_0952572","amanatar:oof_newton_cholesky_12stream"], "mean", {}, "equal mean of 3 best stacks"),
 ("S111_lr_stacks", STACKED, "lr", dict(C=0.05), "LR over stacked members only"),
 ("S112_lr_top40raw_pos", top(RAW,40), "lr", dict(C=0.05, pos=True), "top-40 raw non-neg"),
]
for e, m, meth, kw, h in J:
    run(e, m, meth, hyp=h, **kw)
