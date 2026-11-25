"""Why did PW stack (+33 OOF) lose -59/-80 on public? Diagnose OOF->test transfer of its weights."""
import warnings, numpy as np, pandas as pd, rx
warnings.filterwarnings("ignore")
y, f, S = rx.y, rx.f, rx.S
Xo, Xt = S.X(rx.POOL); b = rx.base(); names = list(rx.POOL)
lro, lrt = b["r"]["oof"], b["r"]["test"]
for tag in ("E07c01", "E07"):
    so = np.load(f"../research/{tag}_pw_stack_oof.npy"); st = np.load(f"../research/{tag}_pw_stack_test.npy")
    w = np.linalg.lstsq(Xt, st, rcond=None)[0]  # recover full-data weights from test (exact linear)
    print(f"{tag}: sd oof {so.std():.3f} test {st.std():.3f} ratio {st.std()/so.std():.3f}")
    # contribution of each member to the score-variance mismatch
    c = pd.DataFrame({"m": names, "w": w,
        "corrLR_oof": [np.corrcoef(Xo[:, j], lro)[0, 1] for j in range(len(names))],
        "corrLR_test": [np.corrcoef(Xt[:, j], lrt)[0, 1] for j in range(len(names))]})
    c["gap"] = c.corrLR_test - c.corrLR_oof
    # residual of each member vs LR stack: sd on oof vs test (marginals equal, so this measures structure change)
    def rs(X, s):
        s = (s - s.mean()) / s.std(); return np.array([np.std(X[:, j] - np.polyfit(s, X[:, j], 1)[0] * s) for j in range(X.shape[1])])
    c["res_oof"], c["res_test"] = rs(Xo, lro), rs(Xt, lrt); c["res_ratio"] = c.res_test / c.res_oof
    c["wres_shift"] = np.abs(c.w) * (c.res_test - c.res_oof)
    c = c.sort_values("wres_shift", ascending=False); c.to_csv(f"../research/{tag}_transfer_diag.csv", index=False)
    print(c.head(15).round(4).to_string(index=False))
    print("res_ratio quantiles", np.round(np.quantile(c.res_ratio, [.1, .5, .9, .99]), 3))
