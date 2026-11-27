"""Scan downloaded public test files (nov20-26) for move directions (vs AG) not yet used in T1. Public-only."""
import glob, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
ids = pd.read_csv("../data/sample_submission.csv").id.values
L = lambda v: logit((rankdata(v) - .5) / len(v))
def g(p):
    d = pd.read_csv(p)
    if "is_fraud" not in d or len(d) != len(ids): return None
    d = d.set_index("id")
    return L(d.loc[ids].is_fraud.values) if set(ids) <= set(d.index) else None
AG = g("../banks_new/nov25/goodpjw_687/submission.csv"); AE = g("../banks_new/nov25/goodpjw_687/submission_step_ae.csv")
MO = g("../banks_new/nov25/monya1_s6e11-zero-fraud-zones-and-rank-extrapolation/submission.csv"); AR = g("../banks_new/nov26/areeb_687/submission.csv")
B = np.column_stack([AG - AE, MO - AG, AR - AG]); Q, _ = np.linalg.qr(B)
rows = []
for p in sorted(set(glob.glob("../banks_new/nov2[0-6]/**/*.csv", recursive=True))):
    if "goodpjw_687/submission_step" in p: continue
    v = g(p)
    if v is None: continue
    da = v - AG; R = da - Q @ (Q.T @ da)
    rows.append((p.replace("../banks_new/", ""), np.corrcoef(v, AG)[0, 1], np.sqrt(np.mean(da**2)), np.sqrt(np.mean(R**2))))
df = pd.DataFrame(rows, columns=["file", "corrAG", "move_rms", "new_rms"]).sort_values("corrAG", ascending=False)
pd.set_option("display.width", 200); print(df.head(25).to_string(index=False))
df.to_csv("../research/lab_scan_dirs.csv", index=False)
