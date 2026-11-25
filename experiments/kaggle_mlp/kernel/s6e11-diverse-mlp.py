"""S6E11 diverse RealMLP members (2026-11-23). Hypothesis: nets that differ from the GBDT/GLM/LM stack (longer training,
raw inputs, no label smoothing) add to the stack, as megayak's 4-epoch RealMLP did (+3.4 pts with TabM inside our stack).
Folds = StratifiedKFold(5, shuffle=True, random_state=42). Per variant x seed: OOF + fold-mean test. Last-epoch model, nothing
chosen on the scored fold. Two GPUs: variants split over two worker processes."""
import gc, glob, io, os, subprocess, sys, time
from contextlib import redirect_stdout
VARIANTS = {"V1_raw_e4": dict(feats="raw", n_epochs=4), "V2_feat_e8": dict(feats="full", n_epochs=8),
            "V3_feat_e4_big_nols": dict(feats="full", n_epochs=4, hidden_sizes=[1024, 512, 256], ls_eps=0.0)}
SEEDS = [42, 43]
if len(sys.argv) == 1:      # launcher
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytabkit==1.8.0"], check=False)
    env0 = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}; env1 = {**os.environ, "CUDA_VISIBLE_DEVICES": "1"}
    p0 = subprocess.Popen([sys.executable, __file__, "V2_feat_e8"], env=env0)
    p1 = subprocess.Popen([sys.executable, __file__, "V1_raw_e4,V3_feat_e4_big_nols"], env=env1)
    print("workers", p0.wait(), p1.wait(), flush=True); sys.exit(0)
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, TargetEncoder
from pytabkit import RealMLP_TD_Classifier
D = os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0])
TR = pd.read_csv(f"{D}/train.csv"); TE = pd.read_csv(f"{D}/test.csv")
y = TR["is_fraud"].astype(int).values; TR = TR.drop(columns=["id", "is_fraud"]); TE = TE.drop(columns=["id"])
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(TR)), y))
def coded(a, b):
    codes, uniq = pd.factorize(a); look = {u: i for i, u in enumerate(uniq)}
    return codes.astype("int32"), b.map(look).fillna(-1).astype("int32")
def build(feats):
    tr, te = TR.copy(), TE.copy()
    cat = [c for c in tr.columns if tr[c].dtype == bool or not pd.api.types.is_numeric_dtype(tr[c])]
    num = [c for c in tr.columns if c not in cat]; new, te_src = [], []
    if feats == "full":
        dec = [c for c in num if (tr[c] % 1 != 0).any()]
        for c in num: tr[c + "_int"], te[c + "_int"] = coded(np.floor(tr[c]), np.floor(te[c])); new.append(c + "_int")
        for c in dec: tr[c + "_cents"], te[c + "_cents"] = coded((tr[c] * 100).round() % 100, (te[c] * 100).round() % 100); new.append(c + "_cents")
        for c, nb in [("merchant_risk_score", 7), ("hours_since_last_txn", 500), ("hours_since_last_txn", 1000)]:
            kb = KBinsDiscretizer(n_bins=nb, encode="ordinal", strategy="quantile", subsample=None); n = f"{c}_q{nb}"
            tr[n] = kb.fit_transform(tr[[c]]).ravel().astype("int32"); te[n] = kb.transform(te[[c]]).ravel().astype("int32"); new.append(n)
        for cols in [("merchant_category", "card_type", "txn_count_last_24h"), ("merchant_category", "customer_age")]:
            n = "x_" + "_".join(cols); j = lambda d: d[list(cols)].astype(str).agg("_".join, axis=1)
            tr[n], te[n] = coded(j(tr), j(te)); new.append(n); te_src.append(n)
        te_src.append("hours_since_last_txn")
    for n in new: tr[n] = tr[n].astype("category"); te[n] = te[n].astype("category")
    return tr, te, cat + new, te_src
BASE = dict(verbosity=0, val_metric_name="1-auc_ovr", n_ens=8, batch_size=288, use_early_stopping=False, lr=0.053, wd=0.018,
            sq_mom=0.988, lr_sched="flat_anneal", wd_sched="cos_log_15", first_layer_lr_factor=0.25, embedding_size=5,
            max_one_hot_cat_size=16, hidden_sizes=[512, 256, 128], act="silu", p_drop=0.05, p_drop_sched="pow5", plr_hidden_1=16,
            plr_hidden_2=8, plr_act_name="gelu", plr_lr_factor=0.1151, plr_sigma=0.75, ls_eps=0.01, ls_eps_sched="sqrt_cos",
            add_front_scale=False, bias_init_mode="neg-uniform-dynamic-2",
            tfms=["one_hot", "median_center", "robust_scale", "smooth_clip", "embedding", "l2_normalize"])
for vname in sys.argv[1].split(","):
    cfg = dict(VARIANTS[vname]); feats = cfg.pop("feats"); tr, te, CATS, TE_SRC = build(feats); TEN = [c + "_te" for c in TE_SRC]
    P = {**BASE, **cfg, "stop_epoch": cfg["n_epochs"]}
    for seed in SEEDS:
        oof, test = np.zeros(len(tr)), np.zeros(len(te)); t0 = time.time()
        for k, (a, b) in enumerate(FOLDS):
            Xa, Xb, Xt = tr.iloc[a].copy(), tr.iloc[b].copy(), te.copy()
            if TE_SRC:
                enc = TargetEncoder(cv=5, smooth="auto", shuffle=True, random_state=seed)
                Xa[TEN] = enc.fit_transform(Xa[TE_SRC], y[a]); Xb[TEN] = enc.transform(Xb[TE_SRC]); Xt[TEN] = enc.transform(Xt[TE_SRC])
            m = RealMLP_TD_Classifier(**{**P, "random_state": seed})
            with redirect_stdout(io.StringIO()): m.fit(Xa, y[a], Xb, y[b], cat_col_names=CATS)
            oof[b] = m.predict_proba(Xb)[:, 1]; test += m.predict_proba(Xt)[:, 1] / 5
            del m; gc.collect(); torch.cuda.empty_cache()
            print(f"{vname} seed {seed} fold {k}: AUC {roc_auc_score(y[b], oof[b]):.6f} | {(time.time() - t0) / 60:.1f} min", flush=True)
        print(f"{vname} seed {seed}: OOF AUC {roc_auc_score(y, oof):.6f}", flush=True)
        np.save(f"{vname}_s{seed}_oof.npy", oof.astype(np.float32)); np.save(f"{vname}_s{seed}_test.npy", test.astype(np.float32))
print("done", sys.argv[1], flush=True)
