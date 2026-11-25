"""Generic GBDT runner on canonical folds. Saves OOF + test preds and logs to experiments.csv.
Usage: py -3.10 experiments/run_gbdt.py <exp_id> <model:lgb|xgb|cat> <fe:base|...> <seeds comma> [parent] """
import sys, os, time, json
import numpy as np, pandas as pd
from common import load, folds, fold_aucs, log, FEATS, CAT, NUM, BOOL, T, OOF_DIR
from sklearn.metrics import roc_auc_score
import fe as FE

exp_id, model, fe_name, seeds = sys.argv[1], sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4].split(",")]
parent = sys.argv[5] if len(sys.argv) > 5 else ""
hyp = sys.argv[6] if len(sys.argv) > 6 else ""

tr, te = load()
y = tr[T].values
f = folds(y)
Xtr, Xte, feats, cats = FE.build(fe_name, tr, te, y, f)

PARAMS = {
    "lgb": dict(objective="binary", learning_rate=0.02, num_leaves=31, min_child_samples=200, feature_fraction=0.5,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, cat_smooth=50, max_cat_to_onehot=16,
                verbose=-1, n_jobs=12, metric="auc"),
    "xgb": dict(objective="binary:logistic", eval_metric="auc", learning_rate=0.02, max_depth=5, min_child_weight=5,
                subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, tree_method="hist", max_cat_to_onehot=16,
                nthread=12),
    "cat": dict(loss_function="Logloss", eval_metric="AUC", learning_rate=0.05, depth=6, l2_leaf_reg=5,
                iterations=5000, od_type="Iter", od_wait=300, thread_count=12, verbose=0),
}


def fit_predict(Xa, ya, Xb, yb, Xt, seed):
    if model == "lgb":
        import lightgbm as lgb
        p = dict(PARAMS["lgb"], seed=seed)
        da = lgb.Dataset(Xa, ya, categorical_feature=cats or "auto"); db = lgb.Dataset(Xb, yb, reference=da)
        m = lgb.train(p, da, 10000, valid_sets=[db], callbacks=[lgb.early_stopping(300, verbose=False)])
        return m.predict(Xb, num_iteration=m.best_iteration), m.predict(Xt, num_iteration=m.best_iteration), m.best_iteration
    if model == "xgb":
        import xgboost as xgb
        p = dict(PARAMS["xgb"], seed=seed)
        da = xgb.DMatrix(Xa, ya, enable_categorical=True); db = xgb.DMatrix(Xb, yb, enable_categorical=True)
        m = xgb.train(p, da, 10000, evals=[(db, "v")], early_stopping_rounds=300, verbose_eval=False)
        it = (0, m.best_iteration + 1)
        return m.predict(db, iteration_range=it), m.predict(xgb.DMatrix(Xt, enable_categorical=True), iteration_range=it), m.best_iteration
    if model == "cat":
        from catboost import CatBoostClassifier, Pool
        cidx = [Xa.columns.get_loc(c) for c in cats]
        conv = lambda X: X.assign(**{c: X[c].astype(str) for c in cats})
        Xa_, Xb_, Xt_ = conv(Xa), conv(Xb), conv(Xt)
        m = CatBoostClassifier(**PARAMS["cat"], random_seed=seed)
        m.fit(Pool(Xa_, ya, cat_features=cidx), eval_set=Pool(Xb_, yb, cat_features=cidx), use_best_model=True)
        return m.predict_proba(Xb_)[:, 1], m.predict_proba(Xt_)[:, 1], m.get_best_iteration()


t0 = time.time()
oofs, tes, seed_scores, all_fold = [], [], [], []
for s in seeds:
    oof = np.zeros(len(y)); tp = np.zeros(len(Xte)); its = []
    for k in range(5):
        a, b = f != k, f == k
        pb, pt, it = fit_predict(Xtr[a], y[a], Xtr[b], y[b], Xte, s)
        oof[b] = pb; tp += pt / 5; its.append(it)
    fa = fold_aucs(y, oof, f)
    sc = roc_auc_score(y, oof)
    print(f"[{exp_id}] seed={s} OOF AUC={sc:.5f} folds={np.round(fa,5).tolist()} iters={its}", flush=True)
    oofs.append(oof); tes.append(tp); seed_scores.append(sc); all_fold.append(fa)
oof_m, te_m = np.mean(oofs, 0), np.mean(tes, 0)
sc_m = roc_auc_score(y, oof_m)
fa_m = fold_aucs(y, oof_m, f)
np.save(os.path.join(OOF_DIR, f"{exp_id}_oof.npy"), oof_m); np.save(os.path.join(OOF_DIR, f"{exp_id}_test.npy"), te_m)
rt = time.time() - t0
print(f"[{exp_id}] SEED-AVG OOF AUC={sc_m:.5f} | per-seed mean={np.mean(seed_scores):.5f} sd={np.std(seed_scores):.5f} "
      f"min={np.min(seed_scores):.5f} max={np.max(seed_scores):.5f} | fold sd={np.std(fa_m):.5f} | {rt/60:.1f} min", flush=True)
log(dict(experiment_id=exp_id, parent_id=parent, hypothesis=hyp, change=f"model={model}, fe={fe_name}",
         dataset="train.csv (competition only)", features=f"{len(feats)} feats ({fe_name})", preprocessing=fe_name,
         model=model, hyperparameters=json.dumps(PARAMS[model]), seed=";".join(map(str, seeds)), folds="5 (frozen, seed 42)",
         validation="StratifiedKFold 5, frozen", cv_score=f"{sc_m:.5f}",
         cv_std=f"fold_sd={np.std(fa_m):.5f}; seed_sd={np.std(seed_scores):.5f}", public_lb="NOT SUBMITTED",
         private_proxy="", runtime=f"{rt/60:.1f} min", memory="", leakage_risk="low", overfit_risk="low",
         result=f"per-seed {np.round(seed_scores,5).tolist()}; folds {np.round(fa_m,5).tolist()}", decision="", notes=""))
