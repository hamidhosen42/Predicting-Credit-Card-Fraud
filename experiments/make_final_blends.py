"""Write candidate blends (logit-rank averages) as submission files."""
import os, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from common import ROOT
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
ids = pd.read_csv(os.path.join(ROOT, "data", "sample_submission.csv")).id.values
BT = pd.read_parquet("bank2_test.parquet")
C02 = L(np.load("stack_oof/C02_shiftall_C0.005_test.npy"))
WIDE = L(BT["goodpjw2008:wide_lm_stack_nested"].values)
S10 = L(pd.read_csv(os.path.join(ROOT, "banks_new/amanatar__s6e11-strike10-podium-apex-095340/submission_095340.csv")).is_fraud.values)
LML = L(pd.read_csv(os.path.join(ROOT, "public_files/goodpjw2008__s6e11-lm-ladder-two-gpt-2-seeds-lb-0-95354/submission.csv")).is_fraud.values)
H = L(0.5 * C02 + 0.5 * WIDE)
out = {"F01_H_C02_wideLM": H, "F02_H50_S10_50": L(0.5 * H + 0.5 * S10), "F03_H50_LMladder50": L(0.5 * H + 0.5 * LML),
       "C02_shiftall_C0.005": C02}
for k, v in out.items():
    p = os.path.join(ROOT, "submissions", "files", f"{k}.csv")
    pd.DataFrame({"id": ids, "is_fraud": (rankdata(v) - 0.5) / len(v)}).to_csv(p, index=False)
    print(k, "corr with H %.5f  S10 %.5f  LMladder %.5f" % (np.corrcoef(v, H)[0, 1], np.corrcoef(v, S10)[0, 1], np.corrcoef(v, LML)[0, 1]))
