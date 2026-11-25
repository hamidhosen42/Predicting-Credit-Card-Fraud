"""Data audit for playground-series-s6e11. Run: py -3.10 audit/data_audit.py  (from project root)"""
import numpy as np, pandas as pd, hashlib, json
from scipy.stats import ks_2samp

tr = pd.read_csv("data/train.csv")
te = pd.read_csv("data/test.csv")
ss = pd.read_csv("data/sample_submission.csv")
T = "is_fraud"
out = {}
pr = lambda *a: print(*a, flush=True)

pr("=== SHAPES ===", tr.shape, te.shape, ss.shape)
pr("train id range", tr.id.min(), tr.id.max(), "test id range", te.id.min(), te.id.max())
pr("ids contiguous:", (tr.id.diff().dropna() == 1).all(), (te.id.diff().dropna() == 1).all())
pr("sample_sub ids == test ids:", (ss.id.values == te.id.values).all(), "sample value unique:", ss[T].unique()[:3])

pr("\n=== DTYPES / MISSING / NUNIQUE ===")
feats = [c for c in tr.columns if c not in ("id", T)]
schema = []
for c in feats:
    schema.append(dict(col=c, dtype=str(tr[c].dtype), n_unique_tr=tr[c].nunique(), n_unique_te=te[c].nunique(),
                       miss_tr=int(tr[c].isna().sum()), miss_te=int(te[c].isna().sum()),
                       min=tr[c].min() if tr[c].dtype != object else None,
                       max=tr[c].max() if tr[c].dtype != object else None))
sch = pd.DataFrame(schema)
pr(sch.to_string())
sch.to_csv("audit/schema.csv", index=False)

pr("\n=== TARGET ===")
pr(tr[T].value_counts(dropna=False))
pr("target unique values:", np.sort(tr[T].dropna().unique())[:10])
pr("fraud rate:", tr[T].mean())

num = [c for c in feats if tr[c].dtype.kind in "fi" and tr[c].nunique() > 2]
cat = [c for c in feats if tr[c].dtype == object]
bol = [c for c in feats if tr[c].dtype == bool or tr[c].nunique() <= 2]
pr("numeric:", num); pr("categorical:", cat); pr("boolean:", bol)

pr("\n=== NUMERIC DESCRIBE (train) ===")
pr(tr[num].describe().T.to_string())

pr("\n=== DECIMAL PRECISION (fraction of values that are integers / #decimals) ===")
for c in num:
    s = tr[c].dropna().astype(str)
    dec = s.str.split(".").str[1].fillna("").str.len()
    pr(f"{c:28s} max_dec={dec.max()} mode_dec={dec.mode()[0]} frac_int={np.mean(tr[c].dropna()%1==0):.4f}")

pr("\n=== CATEGORICAL LEVELS + FRAUD RATE + TRAIN/TEST FREQ ===")
for c in cat + bol:
    g = tr.groupby(c, dropna=False)[T].agg(["mean", "size"])
    g["tr_freq"] = g["size"] / len(tr)
    g["te_freq"] = te[c].value_counts(normalize=True, dropna=False).reindex(g.index)
    unseen = set(te[c].dropna().unique()) - set(tr[c].dropna().unique())
    pr(f"--- {c} (unseen in test: {unseen})"); pr(g.round(4).to_string())

pr("\n=== NUMERIC: fraud-rate by decile + KS train vs test + PSI ===")
def psi(a, b, bins=10):
    q = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    pa = np.histogram(a, q)[0] / len(a) + 1e-6; pb = np.histogram(b, q)[0] / len(b) + 1e-6
    return float(np.sum((pa - pb) * np.log(pa / pb)))
shift = []
for c in num:
    ks = ks_2samp(tr[c].dropna(), te[c].dropna())
    shift.append(dict(col=c, ks_stat=ks.statistic, ks_p=ks.pvalue, psi=psi(tr[c].dropna().values, te[c].dropna().values)))
    try:
        d = pd.qcut(tr[c], 10, duplicates="drop")
        pr(c, tr.groupby(d, observed=True)[T].mean().round(4).values)
    except Exception as e:
        pr(c, "qcut fail", e)
sh = pd.DataFrame(shift); pr(sh.to_string()); sh.to_csv("audit/shift_numeric.csv", index=False)

pr("\n=== DUPLICATES ===")
def h(df): return pd.util.hash_pandas_object(df[feats], index=False)
htr, hte = h(tr), h(te)
pr("exact dup feature rows within train:", int(htr.duplicated().sum()))
pr("exact dup feature rows within test:", int(hte.duplicated().sum()))
pr("test rows whose features exactly appear in train:", int(hte.isin(set(htr)).sum()))
d = tr.assign(h=htr.values)
dd = d[d.h.duplicated(keep=False)]
if len(dd):
    pr("dup groups label-consistency: groups with conflicting labels:",
       int((dd.groupby("h")[T].nunique() > 1).sum()), "of", dd.h.nunique())

pr("\n=== CORRELATIONS (numeric+bool vs target, Spearman) ===")
X = tr[num + bol].astype(float)
pr(X.corrwith(tr[T], method="spearman").sort_values().round(4).to_string())

pr("\n=== ID vs target (ordering leakage check) ===")
pr(tr.groupby(pd.qcut(tr.id, 10), observed=True)[T].mean().round(5).values)

pr("\n=== ROWS with odd values (negatives / out-of-range) ===")
for c in num:
    pr(c, "neg:", int((tr[c] < 0).sum()), int((te[c] < 0).sum()))
pr("time_of_day_hour range", tr.time_of_day_hour.min(), tr.time_of_day_hour.max(), "day_of_week", sorted(tr.day_of_week.unique()))
