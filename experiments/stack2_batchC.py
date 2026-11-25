"""Batch C: robust member selection by OOF->test transfer shift; report nested CV and OOF/test consistency vs references."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from stack2 import run, clean_members, BO, BT, y

L = lambda v: logit((rankdata(v) - 0.5) / len(v))
D = pd.read_csv("transfer_diag.csv").set_index("member")["shift"]
REF = {"wideLM": "goodpjw2008:wide_lm_stack_nested"}
refs = {k: (L(BO[c].values), L(BT[c].values)) for k, c in REF.items() if c in BO.columns}


def consistency(r):
    out = []
    for k, (ro, rt) in refs.items():
        co = np.corrcoef(L(r["oof"]), ro)[0, 1]; ct = np.corrcoef(L(r["test"]), rt)[0, 1]
        out.append(f"{k}: oof {co:.5f} test {ct:.5f} drop {co - ct:+.5f}")
    return " | ".join(out)


M = clean_members()
print(f"clean members: {len(M)}", flush=True)
rows = []
for thr in [None, 0.25, 0.15, 0.10]:
    keep = [c for c in M if c.startswith("own:") or thr is None or D.get(c, 0) <= thr]
    for C in [0.01, 0.005]:
        tag = f"C02_shift{thr if thr else 'all'}_C{C}"
        r = run(tag, keep, "lr", C=C, hyp=f"robust: drop members with OOF->test transfer shift > {thr}; C={C}")
        cs = consistency(r)
        print("    ", cs, flush=True)
        rows.append(dict(exp=tag, n=len(keep), cv=r["cv"], cons=cs))
pd.DataFrame(rows).to_csv("stack2_batchC_summary.csv", index=False)
