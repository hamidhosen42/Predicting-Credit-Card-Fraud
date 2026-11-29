"""Nov 27 b: Areeb's own version step (nov26 -> nov27, 0.95687 -> 0.95753) component missing from X1; liam 1.0x."""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
ids = pd.read_csv("../data/sample_submission.csv").id.values; SUB = "../submissions/files/"
L = lambda v: logit((rankdata(v) - .5) / len(v)); U = lambda v: (rankdata(v) - .5) / len(v); g = lambda p: L(pd.read_csv(p).set_index("id").loc[ids].is_fraud.values)
ZA = np.load("stack_oof/zones_test_all4.npy"); Zr = lambda x: U(U(x) - 2 * ZA)
cl = lambda dd, p: (lambda qq: np.clip(dd, -qq, qq))(np.quantile(np.abs(dd[~ZA]), p))
X1 = g(SUB + "X1_U3_liam50.csv"); AG = g("../banks_new/nov25/goodpjw_687/submission.csv")
A26 = g("../banks_new/nov26/areeb_687/submission.csv"); A27 = g("../banks_new/nov27/areebbb_s6e11-which-signals-rank-fraud-lb-0-95753/submission.csv")
da = A27 - A26; dx = X1 - AG
R = da - dx * (np.dot(da, dx) / np.dot(dx, dx))
print(f"Areeb step rms {np.sqrt(np.mean(da**2)):.4f}; cos with X1-AG {np.dot(da,dx)/np.linalg.norm(da)/np.linalg.norm(dx):.3f}; kept {np.linalg.norm(R)/np.linalg.norm(da):.3f}")
for n, lam in (("Y1_X1_areebstep50", 0.5), ("Y2_X1_areebstep100", 1.0)):
    z = Zr(X1 + lam * cl(R, 0.99)); pd.DataFrame({"id": ids, "is_fraud": z}).to_csv(SUB + n + ".csv", index=False); print(n, f"corr X1 {np.corrcoef(z, U(X1))[0,1]:.7f}")
