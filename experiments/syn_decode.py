"""Decode synthetic rows from kaggle_lm/gen_k.py (cache token format) back to competition columns.
python3 syn_decode.py <syn_*.npz> <out.parquet>
A value whose token sequence matches a known value (train + test + original) maps to it; otherwise numeric columns are
parsed from the decoded text and categorical/bool columns reject the row."""
import os, sys, numpy as np, pandas as pd
from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ORIG = os.path.join(ROOT, "banks_new/milanfx__s6e11originaldata/credit_card_fraud_2026.csv")
tok = AutoTokenizer.from_pretrained("gpt2")
z = np.load(os.path.join(ROOT, "experiments/lm/cache_gpt2bpe.npz"))
vocab = z["vocab"]
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
tr, te, og = rd(os.path.join(ROOT, "data/train.csv")), rd(os.path.join(ROOT, "data/test.csv")), rd(ORIG)
cols = [c for c in tr.columns if c not in ("id", "is_fraud")]
allv = pd.concat([tr[cols], te[cols], og[cols]], ignore_index=True)
num = tr[cols].apply(lambda s: pd.to_numeric(s, errors="coerce").notna().all())
remap = {g: i for i, g in enumerate(vocab)}

s = np.load(sys.argv[1])
T, y, ok = s["toks"], s["y"], s["ok"]
out, bad = {}, ~ok.astype(bool)
for j, c in enumerate(cols):
    uniq = pd.unique(allv[c])
    known = {tuple(remap[g] for g in tok.encode(" " + (str(v).strip() or "None"))): v for v in uniq}
    seqs = [tuple(int(t) for t in r if t >= 0) for r in T[:, j, 1:]]
    vals = np.empty(len(seqs), object); miss = 0
    for i, q in enumerate(seqs):
        v = known.get(q)
        if v is None:
            miss += 1
            txt = tok.decode([int(vocab[t]) for t in q]).strip()
            if num[c]:
                try:
                    float(txt); v = txt
                except ValueError:
                    bad[i] = True
            else:
                bad[i] = True
        vals[i] = v
    out[c] = vals
    print(f"{c:32s} known {1 - miss / len(seqs):.4f}  numeric {bool(num[c])}")
df = pd.DataFrame(out)
for c in cols:
    if num[c]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
df["is_fraud"] = y.astype(float)
df = df[~bad].reset_index(drop=True)
print(f"kept {len(df)}/{len(y)} rows ({len(df) / len(y):.4f}); fraud rate {df.is_fraud.mean():.4f}")
df.to_parquet(sys.argv[2])
