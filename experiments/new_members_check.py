"""Light check of newly downloaded public members (no full bank load):
AUC, per-fold AUC, correlation with the C02 stack (OOF vs test), and the nested 2-feature gain
of [C02 stack, member] over the stack alone (fit on 4 folds, score the 5th, per-fold AUC)."""
import os, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "banks_new")
tr = pd.read_csv(os.path.join(ROOT, "data/train.csv"), usecols=["id", "is_fraud"])
te_ids = pd.read_csv(os.path.join(ROOT, "data/sample_submission.csv"), usecols=["id"]).id.values
y = tr.is_fraud.values.astype(int); ids = tr.id.values
fold = np.load(os.path.join(ROOT, "experiments/folds.npy"))
L = lambda v: logit((rankdata(v) - 0.5) / len(v))
S_o = L(np.load(os.path.join(ROOT, "experiments/stack_oof/C02_shiftall_C0.005.npy")))
S_t = L(np.load(os.path.join(ROOT, "experiments/stack_oof/C02_shiftall_C0.005_test.npy")))


def by_id(df, col, want):
    s = df.set_index("id")[col]
    return s.reindex(want).values


def cands():
    d = os.path.join(NB, "kout__blamerx__s6e11-depth-2-xgb-encoding")
    yield "blamerx:depth2_xgb", by_id(pd.read_csv(d + "/oof.csv"), "pred", ids), by_id(pd.read_csv(d + "/submission.csv"), "is_fraud", te_ids)
    d = os.path.join(NB, "kout__denpugovkin__s6e11-scale-aware-digit-glm/scale-aware-glm-v22")
    o, t = pd.read_parquet(d + "/oof.parquet"), pd.read_parquet(d + "/test_preds.parquet")
    for c in ["prediction_parent", "prediction_scale_glm", "prediction_scale_blend"]:
        yield f"denpugovkin:{c}", by_id(o, c, ids), by_id(t, c, te_ids)
    d = os.path.join(NB, "kout__sameershaikh27__s6e11-fraud-lgbm-xgb-baseline-with-honest-cv")
    o = pd.read_csv(d + "/oof.csv")
    yield "sameershaikh27:lgbm_xgb_cat_blend", by_id(o, "blend", ids), by_id(pd.read_csv(d + "/submission.csv"), "is_fraud", te_ids)
    d = os.path.join(NB, "kout__kava1__s6e11-predicting-credit-card-fraud-catboost")
    for f in sorted(os.listdir(d)):
        if f.startswith("oof_") and f.endswith(".npy"):
            yield "kava1:" + f[4:-4], np.load(os.path.join(d, f), allow_pickle=False), np.load(os.path.join(d, "test_" + f[4:]), allow_pickle=False)
    d = os.path.join(NB, "kout__mikhailnaumov__credit-card-fraud-xgb")
    yield "mikhailnaumov:XGB2_12", np.load(d + "/XGB2_12_oof.npy", allow_pickle=False), np.load(d + "/XGB2_12_test.npy", allow_pickle=False)
    d = os.path.join(NB, "kout__dhananjayk2609__s6e11-fraud-part-3-final-blend-lb-0-953/oof")
    for nm in ["18_wide_stack", "18_wide_mix"]:
        yield "dhananjayk2609:" + nm, np.load(f"{d}/{nm}_oof.npy", allow_pickle=False), np.load(f"{d}/{nm}_test.npy", allow_pickle=False)


rows = []
for name, o, t in cands():
    o = np.asarray(o, float).ravel(); t = np.asarray(t, float).ravel()
    if len(o) != len(y) or len(t) != len(te_ids) or np.isnan(o).any() or np.isnan(t).any():
        print(f"skip {name}: shapes {o.shape} {t.shape} nan {np.isnan(o).sum()} {np.isnan(t).sum()}"); continue
    fa = np.array([roc_auc_score(y[fold == k], o[fold == k]) for k in range(5)])
    Lo, Lt = L(o), L(t)
    g = []
    for k in range(5):
        a, b = fold != k, fold == k
        X = np.column_stack([S_o, Lo])
        m = LogisticRegression(C=1.0, max_iter=1000).fit(X[a], y[a])
        g.append(1e5 * (roc_auc_score(y[b], m.decision_function(X[b])) - roc_auc_score(y[b], S_o[b])))
    w = LogisticRegression(C=1.0, max_iter=1000).fit(np.column_stack([S_o, Lo]), y).coef_[0]
    rows.append(dict(member=name, auc=roc_auc_score(y, o), fold_mean=fa.mean(), c_oof=np.corrcoef(S_o, Lo)[0, 1],
                     c_test=np.corrcoef(S_t, Lt)[0, 1], gain=np.mean(g), pos=int((np.array(g) > 0).sum()),
                     gains=np.round(g, 1).tolist(), rel_w=w[1] / w[0]))
R = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(R.round(5).to_string(index=False))
