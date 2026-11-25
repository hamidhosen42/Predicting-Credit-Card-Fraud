"""Stack experiment batch 1 (S001–S030): member sets x stacker types."""
import os
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stack_oof"), exist_ok=True)
import numpy as np, pandas as pd
from stack import run, BO, y
from sklearn.metrics import roc_auc_score

ALL = list(BO.columns)
auc = {c: roc_auc_score(y, BO[c]) for c in ALL}
STACKED = [c for c in ALL if any(s in c.lower() for s in ["stack", "sovereign", "blend", "ens", "hybrid", "12stream"])]
LM = [c for c in ALL if any(s in c.lower() for s in ["lm", "gpt", "masayakawamata"])]
BASE = [c for c in ALL if c not in STACKED]
print("stacked-like members:", STACKED); print("LM members:", LM)
top = lambda cols, n: sorted(cols, key=lambda c: -auc[c])[:n]

R = []
R.append(run("S001_best_single", top(ALL, 1), "mean", hyp="reference: best single bank member"))
R.append(run("S002_mean_top10_base", top(BASE, 10), "mean", hyp="equal rank-logit mean of top-10 non-stacked"))
R.append(run("S003_lr_allbase_C05", BASE, "lr", C=0.05, hyp="LR stack on all non-stacked members"))
R.append(run("S004_lr_allbase_C005", BASE, "lr", C=0.005, hyp="stronger regularization"))
R.append(run("S005_lr_allbase_C05_pos", BASE, "lr", C=0.05, pos=True, hyp="non-negative weights: private-robust"))
R.append(run("S006_lr_all_C05", ALL, "lr", C=0.05, hyp="include stacked members (leak risk)"))
R.append(run("S007_lr_all_C05_pos", ALL, "lr", C=0.05, pos=True, hyp="include stacked, non-negative"))
R.append(run("S008_hill_base", BASE, "hill", hyp="Caruana greedy selection on non-stacked"))
R.append(run("S009_lr_base_noLM", [c for c in BASE if c not in LM], "lr", C=0.05, hyp="ablation: LM members' contribution"))
R.append(run("S010_lr_top30base", top(BASE, 30), "lr", C=0.05, pos=True, hyp="top-30 non-stacked, non-neg"))
R.append(run("S011_lr_base_C1", BASE, "lr", C=1.0, hyp="weak regularization"))
R.append(run("S012_hill_all", ALL, "hill", hyp="greedy incl stacked"))
