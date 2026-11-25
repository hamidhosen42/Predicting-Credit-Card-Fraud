"""Bank builder v2: collect every public OOF/test pair from banks/ and banks_new/, validate, dedupe, audit.

Outputs (experiments/):
  bank2_oof.parquet, bank2_test.parquet  float32 columns, one per kept member
  bank2_catalog.csv                      per-member AUC, fold AUCs, test/OOF consistency, flags, dedupe info

Safety: banks are untrusted data. npy/npz loaded with allow_pickle=False; parquet/csv read as data only; no code from
bank folders is imported or executed.

Consistency audit: for each member, Spearman correlation with a reference ensemble on OOF rows (c_oof) and on test rows
(c_test). A member whose test file is not the counterpart of its OOF (different model, wrong row order, single fold
model, leaky OOF) shows c_test far from c_oof. Such members are flagged and excluded from stacking by default.
"""
import os, re, glob, sys, json
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, T, folds

NTR, NTE = 699960, 299984
DIRS = [os.path.join(ROOT, "banks"), os.path.join(ROOT, "banks_new")]
OUT = os.path.join(ROOT, "experiments")
y = pd.read_csv(os.path.join(ROOT, "data", "train.csv"), usecols=[T])[T].values.astype(int)
f = folds(y)
test_ids = pd.read_csv(os.path.join(ROOT, "data", "test.csv"), usecols=["id"]).id.values
train_ids = pd.read_csv(os.path.join(ROOT, "data", "train.csv"), usecols=["id"]).id.values

oof, tst, src = {}, {}, {}


def add(name, o, t, origin):
    o, t = np.asarray(o, np.float64).ravel(), np.asarray(t, np.float64).ravel()
    if o.shape != (NTR,) or t.shape != (NTE,):
        return False
    if not (np.isfinite(o).all() and np.isfinite(t).all()) or np.std(o) == 0 or np.std(t) == 0:
        return False
    base, k = name, 2
    while name in oof:
        name = f"{base}#{k}"; k += 1
    oof[name], tst[name], src[name] = o.astype(np.float32), t.astype(np.float32), origin
    return True


def load_npy(p):
    try:
        a = np.load(p, allow_pickle=False)
    except Exception:
        return None
    if a.ndim == 2 and a.shape[1] == 1:
        a = a[:, 0]
    return a if a.ndim == 1 else None


def pair_npy(d, owner):
    files = sorted(glob.glob(os.path.join(d, "**", "*.npy"), recursive=True))
    shp = {}
    for p in files:
        try:
            a = np.load(p, allow_pickle=False, mmap_mode="r")
            shp[p] = a.shape
        except Exception:
            pass
    is_tr = lambda s: s in [(NTR,), (NTR, 1)]
    is_te = lambda s: s in [(NTE,), (NTE, 1)]
    tr = [p for p in shp if is_tr(shp[p])]
    te = [p for p in shp if is_te(shp[p])]
    used_te = set()
    for p in tr:
        n = os.path.basename(p)[:-4]
        if re.search(r"fold.?id|^folds|fold_ids|_f\d$|y_train|^y$|target", n, re.I):
            continue
        dn = os.path.dirname(p)
        cands = []
        for a, b in [("oof", "test"), ("OOF", "TEST"), ("oof", "tst"), ("oof", "sub"), ("oof", "full"), ("oof", "preds"), ("oof", "pred"),
                     ("oof_", "refit_"), ("nested", "test"), ("_oof", ""), ("oof_", ""), ("_oof", "_test"), ("oof", "te")]:
            if a in n:
                cands.append(n.replace(a, b, 1))
        if n == "oof":
            cands += ["test", "tst", "pred", "preds", "sub"]
        stem = re.sub(r"_?oof_?", "", n)
        for q in te:
            m = os.path.basename(q)[:-4]
            if re.sub(r"_?(test|tst|full|sub|pred|refit)_?", "", m) == stem and stem:
                cands.append(m)
        hit = None
        for c in cands:
            q = os.path.join(dn, c + ".npy")
            if q in shp and is_te(shp[q]):
                hit = q; break
        if hit is None:
            continue
        o, t = load_npy(p), load_npy(hit)
        if o is not None and t is not None and add(f"{owner}:{n}", o, t, os.path.relpath(p, ROOT) + " | " + os.path.basename(hit)):
            used_te.add(hit)


def pair_npz(d, owner):
    for p in glob.glob(os.path.join(d, "**", "*.npz"), recursive=True):
        try:
            z = np.load(p, allow_pickle=False)
            keys = z.files
        except Exception:
            continue
        if "oof" in keys and "fold_test" in keys:
            try:
                ft = z["fold_test"]
                if ft.ndim == 2 and ft.shape[1] == NTE:
                    t = np.mean([logit((rankdata(v) - 0.5) / len(v)) for v in ft], 0)
                    add(f"{owner}:{os.path.basename(p)[:-4]}", z["oof"], t, os.path.relpath(p, ROOT) + " | oof/fold_test")
            except Exception:
                pass
            continue
        for k in keys:
            if not k.lower().startswith("oof"):
                continue
            stem = k[3:].lstrip("_")
            for tk in ["test_" + stem, "tst_" + stem, "test" + stem, "TEST_" + stem]:
                if tk in keys:
                    try:
                        add(f"{owner}:{os.path.basename(p)[:-4]}:{stem}", z[k], z[tk], os.path.relpath(p, ROOT) + f" | {k}/{tk}")
                    except Exception:
                        pass
                    break


def pair_parquet(d, owner):
    for p in glob.glob(os.path.join(d, "**", "*.parquet"), recursive=True):
        b = os.path.basename(p)
        if "oof" not in b.lower():
            continue
        q = os.path.join(os.path.dirname(p), re.sub("oof", "test", b, flags=re.I))
        if not os.path.exists(q):
            continue
        try:
            A, B = pd.read_parquet(p), pd.read_parquet(q)
        except Exception:
            continue
        if len(A) != NTR or len(B) != NTE:
            continue
        for c in A.columns:
            if c in B.columns and c.lower() not in ("id", "is_fraud", "target", "fold", "y", "label"):
                if pd.api.types.is_numeric_dtype(A[c]) and pd.api.types.is_numeric_dtype(B[c]):
                    add(f"{owner}:{c}", A[c].values, B[c].values, os.path.relpath(p, ROOT) + f" | col {c}")


def pair_csv(d, owner):
    """oof*.csv (699960 rows) with test*.csv/sub*.csv (299984 rows); id-aligned if an id column exists."""
    cs = glob.glob(os.path.join(d, "**", "*.csv"), recursive=True)
    for p in cs:
        b = os.path.basename(p)
        if "oof" not in b.lower():
            continue
        for rep in ["test_preds", "test", "sub", "submission", "pred"]:
            q = os.path.join(os.path.dirname(p), re.sub("oof", rep, b, flags=re.I))
            if os.path.exists(q):
                break
        else:
            q = os.path.join(os.path.dirname(p), "submission.csv")   # e.g. oof_preds.csv + submission.csv
            if not os.path.exists(q):
                continue
        try:
            A, B = pd.read_csv(p), pd.read_csv(q)
        except Exception:
            continue
        if len(A) != NTR or len(B) != NTE:
            continue
        if "id" in A.columns:
            A = A.set_index("id").reindex(train_ids)
        if "id" in B.columns:
            B = B.set_index("id").reindex(test_ids)
        for c in A.columns:
            if c not in B.columns or c.lower() in ("id", "target", "fold", "y", "label"):
                continue
            if not (pd.api.types.is_numeric_dtype(A[c]) and pd.api.types.is_numeric_dtype(B[c])):
                continue
            if c.lower() == "is_fraud" and np.isin(A[c].dropna().unique()[:1000], [0, 1]).all():
                continue                                  # a label column, not a prediction
            add(f"{owner}:{b[:-4]}:{c}", A[c].values, B[c].values, os.path.relpath(p, ROOT) + f" | col {c}")


def pair_npz_matrix(d, owner):
    for p in glob.glob(os.path.join(d, "**", "*.npz"), recursive=True):
        try:
            z = np.load(p, allow_pickle=False)
        except Exception:
            continue
        if not {"oof", "test"} <= set(z.files):
            continue
        O, Tm = z["oof"], z["test"]
        if O.ndim != 2 or Tm.ndim != 2 or O.shape[1] != Tm.shape[1] or O.shape[0] != NTR or Tm.shape[0] != NTE:
            continue
        names_ = None
        for mf in glob.glob(os.path.join(os.path.dirname(p), "*.json")):
            try:
                m = json.load(open(mf))
                if isinstance(m, dict) and isinstance(m.get("names"), list) and len(m["names"]) == O.shape[1]:
                    names_ = m["names"]; break
            except Exception:
                pass
        names_ = names_ or [f"c{i}" for i in range(O.shape[1])]
        for i, n in enumerate(names_):
            add(f"{owner}:{n}", O[:, i], Tm[:, i], os.path.relpath(p, ROOT) + f" | col {i}")


def pair_foldfiles(d, owner):
    groups = {}
    for p in glob.glob(os.path.join(d, "**", "*_fold[0-9].npz"), recursive=True):
        m = re.match(r"(.+)_fold(\d)\.npz$", os.path.basename(p))
        groups.setdefault((os.path.dirname(p), m.group(1)), {})[int(m.group(2))] = p
    for (dn, name), fp in sorted(groups.items()):
        if sorted(fp) != [0, 1, 2, 3, 4]:
            continue
        o = np.full(NTR, np.nan); ts = []
        try:
            for k, p in fp.items():
                z = np.load(p, allow_pickle=False)
                o[z["valid_index"]] = z["valid"]; ts.append(z["test"].astype(np.float64))
        except Exception:
            continue
        if np.isnan(o).any():
            continue
        # fold models may sit on different scales: average test predictions as logit ranks
        t = np.mean([logit((rankdata(v) - 0.5) / len(v)) for v in ts], 0)
        add(f"{owner}:{name}", o, t, os.path.relpath(dn, ROOT) + f" | {name}_fold*.npz")


for base in DIRS:
    for d in sorted(glob.glob(os.path.join(base, "*"))):
        if not os.path.isdir(d):
            continue
        owner = os.path.basename(d).split("__")[0]
        n0 = len(oof)
        pair_npy(d, owner); pair_npz(d, owner); pair_npz_matrix(d, owner); pair_foldfiles(d, owner)
        pair_parquet(d, owner); pair_csv(d, owner)
        print(f"{os.path.relpath(d, ROOT):70s} +{len(oof) - n0} members", flush=True)
print("raw members:", len(oof))

names = list(oof)
L = lambda v: logit((rankdata(v) - 0.5) / len(v)).astype(np.float32)
LO = np.column_stack([L(oof[c]) for c in names])           # logit ranks
LT = np.column_stack([L(tst[c]) for c in names])


def zs(M):
    M = M - M.mean(0)
    return M / np.sqrt((M ** 2).mean(0))


ZO, ZT = zs(LO), zs(LT)
CO = (ZO.T @ ZO) / len(ZO)                                   # Pearson on logit ranks (close to Spearman)
CT = (ZT.T @ ZT) / len(ZT)
auc = np.array([roc_auc_score(y, LO[:, j]) for j in range(len(names))])
fa = np.array([[roc_auc_score(y[f == k], LO[f == k, j]) for k in range(5)] for j in range(len(names))])

# reference: mean of top single members that are not stacks (robust consensus)
STK = re.compile(r"stack|nested|sovereign|12stream|hybrid|trigen|synergy|anchor|blend_archive|apex|ensemble|fusion|pooled|golden", re.I)
single = np.array([not (STK.search(c) or re.search(r"public-stack|stack_reference", src[c])) for c in names])
ref_idx = [j for j in np.argsort(-auc) if single[j]][:25]
ref_o, ref_t = zs(LO[:, ref_idx].mean(1, keepdims=True))[:, 0], zs(LT[:, ref_idx].mean(1, keepdims=True))[:, 0]
c_oof = (ZO * ref_o[:, None]).mean(0)
c_test = (ZT * ref_t[:, None]).mean(0)
# structural consistency: how well the member's correlation profile with all others matches between OOF and test
prof = np.array([np.corrcoef(CO[j], CT[j])[0, 1] for j in range(len(names))])
maxdiff = np.abs(CO - CT).max(1)

cat = pd.DataFrame(dict(member=names, oof_auc=auc, fold_min=fa.min(1), fold_max=fa.max(1), fold_sd=fa.std(1),
                        c_oof_ref=c_oof, c_test_ref=c_test, d_ref=c_test - c_oof, corr_profile=prof,
                        max_abs_corr_shift=maxdiff, is_stack=~single, source=[src[c] for c in names]))

# dedupe: rank corr > 0.99995 on OOF AND test -> keep the higher-AUC one
# dedupe on OOF alone (same OOF = same model; test versions may differ: refit vs fold mean). Preference: curated newer
# banks first (goodpjw2008 oof-bank, Q17 bundle), then higher AUC.
pref = lambda c: (0 if src[c].startswith("banks_new/goodpjw2008") else 1 if src[c].startswith("banks_new") else 2)
order = sorted(range(len(names)), key=lambda j: (pref(names[j]), -auc[j]))
dup_of = {}
kept = []
for j in order:
    hit = next((k for k in kept if CO[j, k] > 0.99995), None)
    if hit is None:
        kept.append(j)
    else:
        dup_of[names[j]] = names[hit]
cat["duplicate_of"] = cat.member.map(dup_of).fillna("")

# flags
flag = []
for j, c in enumerate(names):
    fl = []
    if auc[j] > 0.9535 or auc[j] < 0.90:
        fl.append("auc_out_of_range")
    if abs(c_test[j] - c_oof[j]) > 0.015 or (c_test[j] - c_oof[j]) < -0.004:
        fl.append("test_oof_mismatch")
    if not single[j]:
        fl.append("stack")
    flag.append(";".join(fl))
cat["flags"] = flag
cat = cat.sort_values("oof_auc", ascending=False)
cat.to_csv(os.path.join(OUT, "bank2_catalog.csv"), index=False)

keep = [names[j] for j in kept]
pd.DataFrame({c: oof[c] for c in keep}).to_parquet(os.path.join(OUT, "bank2_oof.parquet"))
pd.DataFrame({c: tst[c] for c in keep}).to_parquet(os.path.join(OUT, "bank2_test.parquet"))
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_colwidth", 55)
print(f"kept {len(keep)} unique of {len(names)}; duplicates {len(dup_of)}")
print(cat[cat.duplicate_of == ""][["member", "oof_auc", "fold_sd", "c_oof_ref", "c_test_ref", "d_ref", "corr_profile", "max_abs_corr_shift", "flags"]]
      .round(5).to_string(index=False))
