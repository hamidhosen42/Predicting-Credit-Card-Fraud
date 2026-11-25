"""Stack batch 3 (S201+): raw-logit features (run with FEAT_MODE=rawlogit), regularization grid, LM emphasis."""
import os, sys
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stack_oof"), exist_ok=True)
import numpy as np, pandas as pd
from stack import run, BO, y, FEAT_MODE
from sklearn.metrics import roc_auc_score
ALL = list(BO.columns)
auc = {c: roc_auc_score(y, BO[c]) for c in ALL}
STK_KEYS = ["stack", "nested", "sovereign", "12stream", "hybrid", "trigen", "synergy", "daoviet", "xiao"]
STACKED = [c for c in ALL if any(s in c.lower() for s in STK_KEYS)]
LM = [c for c in ALL if any(s in c.lower() for s in ["lm", "gpt", "masayakawamata"])]
RAW = [c for c in ALL if c not in STACKED]
top = lambda cols, n: sorted(cols, key=lambda c: -auc[c])[:n]
tag = "R" if FEAT_MODE == "rawlogit" else "K"
J = [
 (f"S2{tag}01_lr_raw_C01", RAW, "lr", dict(C=0.01), f"{FEAT_MODE}: LR raw members C=0.01"),
 (f"S2{tag}02_lr_raw_C001", RAW, "lr", dict(C=0.001), f"{FEAT_MODE}: C=0.001"),
 (f"S2{tag}03_lr_all_C01", ALL, "lr", dict(C=0.01), f"{FEAT_MODE}: all members C=0.01"),
 (f"S2{tag}04_lr_all_C001", ALL, "lr", dict(C=0.001), f"{FEAT_MODE}: all members C=0.001"),
 (f"S2{tag}05_lr_top60_C01", top(ALL, 60), "lr", dict(C=0.01), f"{FEAT_MODE}: top-60 by OOF AUC"),
 (f"S2{tag}06_lr_gb_lm", [c for c in ALL if (c in LM) or ("gb_" in c) or ("glm" in c.lower())], "lr", dict(C=0.01), f"{FEAT_MODE}: GLM/GLM-boost + LM only (diverse core)"),
]
for e, m, meth, kw, h in J:
    run(e, m, meth, hyp=h, **kw)
