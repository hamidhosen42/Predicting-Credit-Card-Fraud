"""Nov 24b new public OOFs (bizziberri digit-TE shallow trees x4, yekenot RealMLP latest) inside the F14N stack."""
import warnings, numpy as np, pandas as pd, rx
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
y, f, S = rx.y, rx.f, rx.S; R = "../banks_new/nov24b/"
tr_id = pd.read_csv("../data/train.csv", usecols=["id"]).id.values
def load(oo, tt, col):
    o = pd.read_csv(oo).set_index("id").loc[tr_id, col].values.astype(np.float64)
    t = pd.read_csv(tt).set_index("id").loc[S.ids_test, col if col != "is_fraud_t" else "is_fraud"].values.astype(np.float64)
    return o, t
bo = pd.read_csv(R + "bizziberri/oof.csv").set_index("id").loc[tr_id]
print("bizzi fold match:", (bo.fold.values == f).mean())
C = {f"bz_{c}": load(R + "bizziberri/oof.csv", R + "bizziberri/test.csv", c) for c in ("glm", "lgb3_s1", "lgb4", "xgb2")}
o, _ = load(R + "yekenot/oof_preds.csv", R + "yekenot/submission.csv", "is_fraud"); C["yk_realmlp_nov24"] = (o, pd.read_csv(R + "yekenot/submission.csv").set_index("id").loc[S.ids_test, "is_fraud"].values.astype(np.float64))
Xo, _ = S.X(rx.POOL); b = rx.base()
for n, (o, t) in C.items():
    lo = rx.L(o); mc = max(np.corrcoef(lo, Xo[:, j])[0, 1] for j in range(Xo.shape[1]))
    print(f"{n}: AUC {roc_auc_score(y, o):.5f} max corr to pool {mc:.4f}", flush=True)
    d, _, _ = rx.add(n, o, t); rx.rep("  +" + n, d)
    S.BO.drop(columns=["own:" + n], inplace=True); S.BT.drop(columns=["own:" + n], inplace=True)
