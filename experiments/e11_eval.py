import numpy as np, rx
rx.base()
for n in ("o_d1any", "o_dN1", "o_dF1", "o_ratio1", "o_ratio10", "o_lgb_origonly"):
    oo, tt = np.load(f"../research/E11_{n}_oof.npy"), np.load(f"../research/E11_{n}_test.npy")
    d, _, _ = rx.add("E11_" + n, oo, tt); print(f"X {n:16s} {d.mean():+.2f} ({(d>0).sum()}/5) {np.round(d,2).tolist()}", flush=True)
    rx.S.BO.drop(columns=["own:E11_" + n], inplace=True); rx.S.BT.drop(columns=["own:E11_" + n], inplace=True)
