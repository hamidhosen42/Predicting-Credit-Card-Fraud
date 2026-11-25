"""Batch D: localize the test-side divergence -- restrict members by source bank."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from stack2 import run, clean_members, BO, BT, CAT
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
W = (L(BO["goodpjw2008:wide_lm_stack_nested"].values), L(BT["goodpjw2008:wide_lm_stack_nested"].values))
src = CAT["source"]
def cons(r):
    co = np.corrcoef(L(r["oof"]), W[0])[0, 1]; ct = np.corrcoef(L(r["test"]), W[1])[0, 1]
    return f"vs wideLM: oof {co:.5f} test {ct:.5f} drop {co - ct:+.5f}"
M = clean_members()
owner = lambda c: c.split(":")[0]
EXTRA = ("sk20220623", "mathsonchain", "sometimessubodh", "dariushafshar", "xiao789", "own")
q17_only = ("tabpfn_slimypunk", "daoviet_gpdvae", "sadam_tabpfn_100k")
wide_like = [c for c in M if owner(c) not in EXTRA and not any(q in c for q in q17_only)]
variants = {
    "D01_widelike": wide_like,
    "D02_extra_only_plus_core": [c for c in M if owner(c) in EXTRA] + [c for c in M if c.startswith("goodpjw2008:oof_gb")],
    "D03_goodpjw_bank_only": [c for c in M if src.get(c, "").startswith("banks_new/goodpjw2008__s6e11-oof-bank")],
    "D04_kout_only": [c for c in M if c.startswith("kout:")],
}
for k, mem in variants.items():
    r = run(k, mem, "lr", C=0.005, hyp=f"source restriction diagnostic: {k}")
    print("    ", len(mem), "members |", cons(r), flush=True)
