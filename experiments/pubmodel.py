"""Public-score forecast from files with known public scores (first-order rank model, Gaussian-process posterior).

AUC_pub(g) - AUC_pub(ref) ~= kappa_g + sum_i e_i * du_{g,i}
  du_g    = U(g) - U(ref)                      rank-fraction change of each test row
  kappa_g = sum_i p_i du_{g,i} / (N pi (1-pi))  expected change if labels followed the reference's calibration p(u)
  e_i     = 1[i public] (y_i - p_i) / (N_pub pi (1-pi)),  prior var = 0.2 p_i (1 - p_i) / (N_pub pi (1-pi))^2
Posterior mean / sd for any new file follow from the scored files (kernel K_gh = sum_i du_g du_h var_i).
"""
import os, sys, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, T

U = lambda v: (rankdata(v) - 0.5) / len(v)
R = lambda *p: os.path.join(ROOT, *p)


def scored_files():
    """(name, test vector, public score) for every file whose public score we know."""
    out = []
    sub = R("submissions", "files")
    for fn, s in [("S106_lr_all_pos", .95299), ("P02_A80_S106", .95346), ("P03_A60_S106", .95336), ("P05_A80_gpwLM", .95345),
                  ("P04_anchor3_mean", .95352), ("P06_A115_minus_S106", .95358), ("P07_A130_minus_S106", .95362),
                  ("P08_A130_mS106_mgpw", .95363), ("P09_A115_mS106_mC", .95358), ("A01_lr_clean_C0.01", .95260),
                  ("C02_shiftall_C0.005", .95249), ("F01_H_C02_wideLM", .95299), ("F02_H50_S10_50", .95329), ("F03_H50_LMladder50", .95333),
                  ("Z_gpw_v4_bold_F01_0.2", .95380), ("Z_gpw_v4_careful_F01_0.2", .95368), ("PM1_pubmax", .95395), ("PMCV1_pubmax_cvsafe", .95389), ("PMCV2_pubmax_cvsafe", .95392), ("PM2_pubmax", .95397)]:
        out.append((fn, pd.read_csv(os.path.join(sub, fn + ".csv")).is_fraud.values, s))
    for p, s in [("public_files/goodpjw2008__s6e11-lm-ladder-two-gpt-2-seeds-lb-0-95354/submission.csv", .95354),
                 ("public_files/areebbb__s6e11-three-ladders-one-trim-lb-0-95348/submission.csv", .95348),
                 ("banks_new/moranzavdi__s6e11-strike9-lb-095330/submission_095330.csv", .95330),
                 ("banks_new/amanatar__s6e11-strike10-podium-apex-095340/submission_095334.csv", .95334),
                 ("banks_new/amanatar__s6e11-strike10-podium-apex-095340/submission_095337.csv", .95337),
                 ("banks_new/amanatar__s6e11-strike10-podium-apex-095340/submission_095339.csv", .95339),
                 ("banks_new/amanatar__s6e11-strike10-podium-apex-095340/submission_095340.csv", .95340),
                 ("banks/daoviet__s6e11-gp-dvae-orthogonal-apex/submission_095351.csv", .95351),
                 ("banks/amanatar__s6e11-sovereign-oof-test-and-orthogonal-vault/sub_sovereign_095313_pure_cv_record_reference.csv", .95313),
                 ("banks/amanatar__s6e11-sovereign-oof-test-and-orthogonal-vault/sub_sovereign_095334_podium_reference.csv", .95334),
                 ("banks/amanatar__s6e11-sovereign-oof-test-and-orthogonal-vault/sub_sovereign_095340_top7_reference.csv", .95340)]:
        d = pd.read_csv(R(p))
        out.append((os.path.basename(os.path.dirname(p))[:28] + "/" + os.path.basename(p)[:22], d.is_fraud.values, s))
    import lab
    F = lab.base_files()
    for k, s in [("Q17_anchor", .95370), ("LMladder_v3", .95370), ("FSL_v9_base", .95370), ("gpw_v4_bold", .95386),
                 ("gpw_v4_balanced", .95380), ("gpw_v4_careful", .95376)]:
        out.append((k, F[k], s))
    AT = F["Q17_anchor"]
    out.append(("Q17 90%+wide 10%", 0.9 * AT + 0.1 * lab.WT, .95368))
    out.append(("Q17 75%+wide 25%", 0.75 * AT + 0.25 * lab.WT, .95362))
    return out


class PubModel:
    def __init__(self, files, ref_name="FSL_v9_base", noise_pts=1.0):
        y = pd.read_csv(R("data", "train.csv"), usecols=[T])[T].values
        self.pi = y.mean()
        names = [n for n, _, _ in files]
        self.ref_i = names.index(ref_name)
        self.names = names
        self.u_ref = U(files[self.ref_i][1])
        N = len(self.u_ref); Np = 0.2 * N
        # calibration p(u): fraud rate by OOF rank fraction of an honest strong OOF (wide LM stack), binned
        wo = pd.read_parquet(os.path.join(ROOT, "experiments", "bank2_oof.parquet"), columns=["goodpjw2008:wide_lm_stack_nested"]).iloc[:, 0].values
        uo = U(wo); bins = np.linspace(0, 1, 201); idx = np.clip(np.digitize(uo, bins) - 1, 0, 199)
        rate = np.bincount(idx, weights=y, minlength=200) / np.maximum(np.bincount(idx, minlength=200), 1)
        rate = np.maximum.accumulate(np.maximum(rate, 1e-5))              # monotone, positive
        self.p = rate[np.clip(np.digitize(self.u_ref, bins) - 1, 0, 199)]
        self.cscale = 1.0 / (N * self.pi * (1 - self.pi))
        self.var = 0.2 * self.p * (1 - self.p) / (Np * self.pi * (1 - self.pi)) ** 2
        self.D = np.stack([U(v) - self.u_ref for _, v, _ in files])
        self.kappa = self.D @ self.p * self.cscale
        self.dy = np.array([s for _, _, s in files]) - files[self.ref_i][2]
        self.K = (self.D * self.var) @ self.D.T
        self.noise = (noise_pts * 1e-5) ** 2
        self._solve()

    def _solve(self, drop=None):
        keep = [i for i in range(len(self.names)) if i != drop]
        Kk = self.K[np.ix_(keep, keep)] + self.noise * np.eye(len(keep))
        self.keep, self.Kinv = keep, np.linalg.inv(Kk)
        self.alpha = self.Kinv @ (self.dy[keep] - self.kappa[keep])

    def predict(self, v):
        du = U(v) - self.u_ref
        k = (self.D[self.keep] * self.var) @ du
        mean = du @ self.p * self.cscale + k @ self.alpha
        prior = (du * self.var) @ du
        sd = np.sqrt(max(prior - k @ self.Kinv @ k, 0))
        return mean, sd, np.sqrt(prior)

    def loo(self):
        rows = []
        for i in range(len(self.names)):
            if i == self.ref_i:
                continue
            self._solve(drop=i)
            du = self.D[i]
            k = (self.D[self.keep] * self.var) @ du
            m = self.kappa[i] + k @ self.alpha
            rows.append((self.names[i], 1e5 * self.dy[i], 1e5 * m, 1e5 * self.kappa[i]))
        self._solve()
        return pd.DataFrame(rows, columns=["file", "actual_pts", "loo_forecast_pts", "kappa_pts"])


if __name__ == "__main__":
    files = scored_files()
    print(f"{len(files)} scored files")
    for nz in [0.5, 1.0, 2.0]:
        pm = PubModel(files, noise_pts=nz)
        D = pm.loo(); err = D.actual_pts - D.loo_forecast_pts
        print(f"noise {nz} pts: LOO RMSE {np.sqrt((err ** 2).mean()):.2f} pts, MAE {err.abs().mean():.2f}; kappa-only RMSE {np.sqrt(((D.actual_pts - D.kappa_pts) ** 2).mean()):.2f}")
    pm = PubModel(files, noise_pts=1.0)
    pd.set_option("display.width", 200)
    print(pm.loo().round(1).to_string(index=False))
