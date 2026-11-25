"""Batch A: nested LR stacks over the clean bank2 pool (223 public singles + own OOF)."""
import time
from stack2 import run, clean_members, BO, y
from sklearn.metrics import roc_auc_score
M = clean_members()
print(f"clean members: {len(M)}", flush=True)
for C in [0.01, 0.003, 0.03, 0.1]:
    run(f"A01_lr_clean_C{C}", M, "lr", C=C, hyp=f"LR stack over all clean singles (bank2), C={C}")
run("A05_nnlr_clean", M, "nnlr", lam=1e-6, hyp="non-negative LR over clean singles")
