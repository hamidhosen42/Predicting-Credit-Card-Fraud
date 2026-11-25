"""Do GPT-2 BPE tokens of the values carry label signal beyond decimal-digit keys?
Keys per numeric column from the LM token cache (" " + value tokenized by GPT-2 BPE): token at each position,
token prefixes (trie paths), number of tokens and the last token. Nested per-key target encoding (outer frozen folds,
inner 5 folds) as in run_te.py, then a GLM on the TE logits (+ booleans).
Usage: python3 bpe_te.py <exp_id> <dig|bpe|dig+bpe>  -> oof/<exp_id>_{oof,test}.npy"""
import os, sys, time, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from common import load, folds, CAT, NUM, BOOL, T, OOF_DIR

exp_id, variant = sys.argv[1], sys.argv[2]
tr, te = load()
y = tr[T].values; f = folds(y)
ntr, nte = len(tr), len(te)
SCALE = {"amount_usd": 100, "hours_since_last_txn": 100, "distance_from_home_km": 100, "account_balance_usd": 100,
         "velocity_score": 10, "merchant_risk_score": 100}
z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lm/cache_gpt2bpe.npz"))
toks = z["toks"][:ntr + nte]                                  # (rows, 24 columns, [col token, up to 5 value tokens])
COLS = [c for c in pd.read_csv("../data/train.csv", nrows=1).columns if c not in ("id", "is_fraud")]
both = pd.concat([tr, te], ignore_index=True)


def keys():
    K = {}
    for c in NUM + CAT:
        K["v_" + c] = both[c].astype(str).values
    if "dig" in variant:
        for c, s in SCALE.items():
            v = np.round(both[c].values * s).astype(np.int64)
            for j in range(len(str(v.max()))):
                K[f"d{j}_{c}"] = ((v // 10 ** j) % 10).astype(str)
            K[f"frac_{c}"] = (v % s).astype(str)
    if "bpe" in variant:
        for c in NUM:
            t = toks[:, COLS.index(c), 1:].astype(np.int64)    # value tokens, -1 = none
            n = (t >= 0).sum(1)
            if n.max() <= 1:
                continue
            K[f"bn_{c}"] = n.astype(str)
            K[f"blast_{c}"] = t[np.arange(len(t)), np.maximum(n - 1, 0)].astype(str)
            pre = np.zeros(len(t), np.int64)
            for p in range(t.shape[1]):
                if (t[:, p] >= 0).sum() < 1000:
                    break
                K[f"b{p}_{c}"] = t[:, p].astype(str)
                pre = pre * 2000 + (t[:, p] + 1)
                if p >= 1:
                    K[f"bp{p}_{c}"] = pre.astype(str)
    return pd.DataFrame(K)


KA = keys()
Ktr, Kte = KA.iloc[:ntr].reset_index(drop=True), KA.iloc[ntr:].reset_index(drop=True)
KCOLS = list(KA.columns)
print(f"{variant}: {len(KCOLS)} keys", flush=True)
M_SMOOTH = 20.0


def te_fit_apply(kfit, yfit, kapp):
    out = np.empty((len(kapp), len(KCOLS)), dtype=np.float32)
    p0 = yfit.mean()
    for i, c in enumerate(KCOLS):
        g = pd.DataFrame({"k": kfit[c].values, "y": yfit}).groupby("k")["y"].agg(["sum", "count"])
        rate = (g["sum"] + M_SMOOTH * p0) / (g["count"] + M_SMOOTH)
        r = pd.Series(kapp[c].values).map(rate).fillna(p0).values
        out[:, i] = np.log(r / (1 - r))
    return out


def te_nested(ka, ya, others):
    inner = np.empty((len(ka), len(KCOLS)), dtype=np.float32)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=123).split(ka, ya):
        inner[b] = te_fit_apply(ka.iloc[a], ya[a], ka.iloc[b])
    return inner, [te_fit_apply(ka, ya, o) for o in others]


t0 = time.time()
oof = np.zeros(ntr); tp = np.zeros(nte)
BTR, BTE = tr[BOOL].values.astype(np.float32), te[BOOL].values.astype(np.float32)
for k in range(5):
    a, b = f != k, f == k
    ta, (tb, tt) = te_nested(Ktr[a].reset_index(drop=True), y[a], [Ktr[b].reset_index(drop=True), Kte])
    Xa, Xb, Xt = np.c_[ta, BTR[a]], np.c_[tb, BTR[b]], np.c_[tt, BTE]
    sc = StandardScaler().fit(Xa)
    m = LogisticRegression(C=1.0, solver="newton-cholesky", max_iter=200).fit(sc.transform(Xa), y[a])
    oof[b] = m.decision_function(sc.transform(Xb)); tp += m.decision_function(sc.transform(Xt)) / 5
    print(f"  fold {k} auc={roc_auc_score(y[b], oof[b]):.5f} ({(time.time() - t0) / 60:.1f}m)", flush=True)
fa = [roc_auc_score(y[f == k], oof[f == k]) for k in range(5)]
print(f"[{exp_id}] GLM {variant}: OOF AUC {roc_auc_score(y, oof):.5f} folds {np.round(fa, 5).tolist()} | {(time.time() - t0) / 60:.1f} min", flush=True)
np.save(os.path.join(OOF_DIR, f"{exp_id}_oof.npy"), oof); np.save(os.path.join(OOF_DIR, f"{exp_id}_test.npy"), tp)
