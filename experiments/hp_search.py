"""Hyperparameter check for the final stack / blend, all honest (python3 hp_search.py A|B).
Every config is scored per outer fold with the nested protocol (fit on 4 folds, score the 5th).
"Tuned" estimate = cross-validated selection: for outer fold k pick the config that is best on the other 4 folds,
then read its AUC on fold k. This is what tuning would really buy; the best-in-hindsight number is optimistic.
  A : blend weights of F01 (C02 stack vs goodpjw wideLM vs dhananjayk2609 18_wide_stack), per-fold logit ranks
  B : stack hyperparameters on the C02 member set: LR C, member AUC filter, own members (+kNN-to-original), class weight,
      feature transform (logit rank vs plain rank)"""
import os, sys, time, numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

EXP = os.path.dirname(os.path.abspath(__file__))
y = pd.read_csv(os.path.join(EXP, "../data/train.csv"), usecols=["is_fraud"]).is_fraud.values.astype(int)
f = np.load(os.path.join(EXP, "folds.npy"))
fa = lambda v: np.array([roc_auc_score(y[f == k], v[f == k]) for k in range(5)])


def fr(v):
    o = np.zeros(len(v))
    for k in range(5):
        m = f == k
        o[m] = logit((rankdata(v[m]) - 0.5) / m.sum())
    return o


def report(name, per, ref, extra=""):
    d = 1e5 * (per - ref)
    print(f"  {name:46s} mean {per.mean():.6f}  vs base {d.mean():+5.1f} pts ({int((d > 0).sum())}/5) {np.round(d, 1).tolist()} {extra}", flush=True)


def cv_select(table, ref, label):
    """table: dict config -> per-fold AUC array. For each fold, pick the config best on the other folds."""
    keys = list(table)
    M = np.array([table[c] for c in keys])
    pick, out = [], np.zeros(5)
    for k in range(5):
        o = [j for j in range(5) if j != k]
        i = int(np.argmax(M[:, o].mean(1)))
        pick.append(keys[i]); out[k] = M[i, k]
    best = keys[int(np.argmax(M.mean(1)))]
    print(f"  best in hindsight: {best}  ({1e5 * (table[best] - ref).mean():+.1f} pts, optimistic)")
    report(f"TUNED ({label}, honest selection)", out, ref, f"picks {pick}")
    return out, pick


C02_o = fr(np.load(os.path.join(EXP, "stack_oof/C02_shiftall_C0.005.npy")))
W_o = fr(pq.read_table(os.path.join(EXP, "bank2_oof.parquet"), columns=["goodpjw2008:wide_lm_stack_nested"]).to_pandas().iloc[:, 0].values)
DD = os.path.join(EXP, "../banks_new/kout__dhananjayk2609__s6e11-fraud-part-3-final-blend-lb-0-953/oof/")
D_o = fr(np.load(DD + "18_wide_stack_oof.npy"))
F01 = fa(0.5 * C02_o + 0.5 * W_o)
print(f"F01 (base) per-fold mean {F01.mean():.6f}", flush=True)

if sys.argv[1] == "A":
    print("\n[A1] 2-way weight of wideLM in C02/wideLM blend (F01 = 0.50)")
    T = {}
    for w in np.round(np.arange(0.0, 1.0001, 0.05), 2):
        T[f"w={w:.2f}"] = fa((1 - w) * C02_o + w * W_o)
    for c in ("w=0.30", "w=0.40", "w=0.50", "w=0.60", "w=0.70"):
        report(c, T[c], F01)
    cv_select(T, F01, "wideLM weight")
    print("\n[A2] 3-way simplex C02 / wideLM / 18_wide_stack (step 0.05)")
    T = {}
    for a in np.round(np.arange(0, 1.0001, 0.05), 2):
        for b in np.round(np.arange(0, 1.0001 - a, 0.05), 2):
            c = round(1 - a - b, 2)
            T[f"C02={a:.2f},W={b:.2f},D={c:.2f}"] = fa(a * C02_o + b * W_o + c * D_o)
    report("1/3 each", fa((C02_o + W_o + D_o) / 3), F01)
    cv_select(T, F01, "3-way weights")
    print("\n[A3] blend space (50/50 C02/wideLM)")
    pr = lambda v: 1 / (1 + np.exp(-v))
    report("mean of per-fold ranks (not logit)", fa(pr(C02_o) + pr(W_o)), F01)
    report("logit-rank mean (F01)", F01, F01)

if sys.argv[1] == "B":
    import threadpoolctl
    threadpoolctl.threadpool_limits(int(os.environ.get("NT", 3)))
    w02 = pd.read_csv(os.path.join(EXP, "stack_oof/C02_shiftall_C0.005_weights.csv"), index_col=0).iloc[:, 0]
    mem = list(w02.index)
    pub = [c for c in mem if not c.startswith("own:")]
    t0 = time.time()
    BO = pq.read_table(os.path.join(EXP, "bank2_oof.parquet"), columns=pub).to_pandas()
    for c in mem:
        if c.startswith("own:"):
            BO[c] = np.load(os.path.join(EXP, "oof", c[4:] + "_oof.npy"))
    BO["own:E7_knnorig_kw50_cw1"] = np.load(os.path.join(EXP, "oof/E7_knnorig_kw50_cw1_oof.npy"))
    L = lambda v: logit((rankdata(v) - 0.5) / len(v))
    XL = {c: L(BO[c].values).astype(np.float32) for c in BO.columns}
    auc = {c: roc_auc_score(y, BO[c].values) for c in BO.columns}
    print(f"loaded {len(BO.columns)} members in {time.time() - t0:.0f}s", flush=True)

    def nested(cols, C=0.005, cw=None, tf="logit"):
        X = np.column_stack([XL[c] for c in cols]) if tf == "logit" else \
            np.column_stack([((rankdata(BO[c].values) - 0.5) / len(y)).astype(np.float32) for c in cols])
        oof = np.zeros(len(y))
        for k in range(5):
            a, b = f != k, f == k
            m = LogisticRegression(C=C, solver="newton-cholesky", max_iter=200, tol=1e-8, class_weight=cw).fit(X[a], y[a])
            oof[b] = m.decision_function(X[b])
        return oof

    res, oofs = {}, {}

    def go(name, cols, **kw):
        t = time.time()
        o = nested(cols, **kw); oofs[name] = o
        res[name] = fa(o)
        report(name + f" [{len(cols)}m, {time.time() - t:.0f}s]", res[name], fa(C02_o))
        return o

    print("\n[B1] LR C on the C02 member set (C02 = C 0.005)")
    for C in (0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.02, 0.05):
        go(f"C={C}", mem, C=C)
    cv_select({k: res[k] for k in res if k.startswith("C=")}, fa(C02_o), "C")
    print("\n[B2] member AUC filter (C 0.005)")
    for th in (0.93, 0.94, 0.945, 0.948):
        go(f"minAUC={th}", [c for c in mem if auc[c] >= th])
    print("\n[B3] own kNN-to-original member, class weight, feature transform (C 0.005)")
    go("+E7 kNN-to-original", mem + ["own:E7_knnorig_kw50_cw1"])
    go("class_weight=balanced", mem, cw="balanced")
    go("plain rank features", mem, tf="rank")
    print("\n[B4] all stack configs, honest selection, then the F01 recipe (50/50 with wideLM)")
    cv_select(res, fa(C02_o), "all stack configs")
    T = {k: fa(0.5 * fr(o) + 0.5 * W_o) for k, o in oofs.items()}
    cv_select(T, F01, "stack config inside F01")
    np.save(os.path.join(EXP, "stack_oof/hp_B_oofs.npy"), np.column_stack([oofs[k] for k in oofs]))
    pd.Series(list(oofs)).to_csv(os.path.join(EXP, "stack_oof/hp_B_oofs_names.csv"), index=False)
