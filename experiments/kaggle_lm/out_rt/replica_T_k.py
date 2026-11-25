"""Idea #3/#4 (2026-11-19): score every train+test row with the REPLICA LM only (distilgpt2 trained on the 20k original
rows, never on competition labels -> train-row scores are honest without folds).
  * whole-row log-likelihood under label 0/1 at several softmax temperatures (generator sampled at T ~0.7)
  * per-field log-likelihood ratio (label 1 minus label 0), averaged over K random field orders, at T 1.0 and 0.7
Usage: python replica_T_k.py <shard> <nshards> <input_dir> <out_dir> [nrows_limit]"""
import sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

SHARD, NSH, INP, OUT = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
LIMIT = int(sys.argv[5]) if len(sys.argv) > 5 else 0
OUT.mkdir(parents=True, exist_ok=True)
CUDA = torch.cuda.is_available()
dev = torch.device("cuda" if CUDA else "cpu")
LMAX, K, SEED, BS = 6, 6, 42, 384
TEMPS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
FT = [1.0, 0.7]                                            # temperatures for the per-field LLR
NL, NH, D = 6, 12, 768


def log(*a):
    s = time.strftime("%m-%d %H:%M:%S ") + f"[shard {SHARD}] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(OUT / f"run_{SHARD}.log", "a") as fh:
        fh.write(s + "\n")


z = np.load(INP / "cache_gpt2bpe.npz")
toks, y = z["toks"], z["y"].astype(np.int64)
ntr, nte, V = int(z["ntr"]), int(z["nte"]), len(z["vocab"])
END, PAD, LAB, COL0 = V, V + 1, V + 2, V + 4
NC = toks.shape[1]
NTOK = COL0 + NC
TMAX = int((toks >= 0).sum((1, 2)).max()) + 1
lens = (toks >= 0).sum((1, 2)) + 1
tt = torch.from_numpy(toks).to(dev)
labid = torch.tensor([LAB, LAB + 1], dtype=torch.long, device=dev)


def assemble(idx, perm, T):
    B = idx.shape[0]
    seg = tt[idx].long().gather(1, perm[:, :, None].expand(-1, -1, LMAX)).reshape(B, -1)
    col = perm[:, :, None].expand(-1, -1, LMAX).reshape(B, -1)
    valid = seg >= 0
    pos = torch.where(valid, valid.cumsum(1), torch.full_like(seg, T + 1))
    buf = torch.full((B, T + 2), PAD, dtype=torch.long, device=dev)
    buf.scatter_(1, pos, seg.clamp_min(0))
    cb = torch.full((B, T + 2), NC, dtype=torch.long, device=dev)       # column of each token, NC = END / pad
    cb.scatter_(1, pos, col)
    buf, cb = buf[:, :T + 1], cb[:, :T + 1]
    buf[:, 0] = labid[0]
    cur, nxt = buf[:, :-1], buf[:, 1:]
    tgt = torch.where(nxt < V, nxt, torch.full_like(nxt, END))
    tgt = torch.where(cur == PAD, torch.full_like(tgt, -100), tgt)
    tgt[:, 0] = -100
    return cur.contiguous(), tgt, cb[:, 1:]


class Block(nn.Module):
    def __init__(s, d, nh, p):
        super().__init__()
        s.ln_1, s.ln_2 = nn.LayerNorm(d, eps=1e-5), nn.LayerNorm(d, eps=1e-5)
        s.qkv, s.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.fc, s.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        s.nh, s.p, s.drop = nh, p, nn.Dropout(p)

    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.qkv(s.ln_1(x)).split(D, 2)
        sh = lambda t: t.view(B, T, s.nh, D // s.nh).transpose(1, 2)
        a = F.scaled_dot_product_attention(sh(q), sh(k), sh(v), dropout_p=0.0, is_causal=True)
        x = x + s.drop(s.proj(a.transpose(1, 2).reshape(B, T, D)))
        return x + s.drop(s.out(F.gelu(s.fc(s.ln_2(x)), approximate="tanh")))


class LM(nn.Module):
    def __init__(s, ntok, nout, T, nl, nh=12, d=768, p=0.1):
        super().__init__()
        s.wte, s.wpe = nn.Embedding(ntok, d), nn.Embedding(T, d)
        s.h = nn.ModuleList(Block(d, nh, p) for _ in range(nl))
        s.ln_f, s.drop, s.nout = nn.LayerNorm(d, eps=1e-5), nn.Dropout(p), nout

    def forward(s, x):
        with torch.autocast("cuda", dtype=torch.float16, enabled=CUDA):
            h = s.drop(s.wte(x) + s.wpe.weight[:x.shape[1]])
            for b in s.h:
                h = b(h)
            h = s.ln_f(h)
        return h.float() @ s.wte.weight[:s.nout].float().T


@torch.no_grad()
def score(m, rows):
    torch.manual_seed(SEED + 1000 * SHARD)
    srt = np.argsort(lens[rows], kind="stable")
    ls = lens[rows][srt]
    rows_t = torch.as_tensor(rows[srt], device=dev)
    n_all = len(rows)
    ll = torch.zeros((n_all, K, 2, len(TEMPS)), dtype=torch.float32, device=dev)
    fld = torch.zeros((n_all, len(FT), NC + 1), dtype=torch.float32, device=dev)
    t0 = time.time()
    for k in range(K):
        for s in range(0, n_all, BS):
            idx = rows_t[s:s + BS]
            n = idx.numel()
            inp, tgt, tcol = assemble(idx, torch.rand(n, NC, device=dev).argsort(1), int(ls[min(s + n, n_all) - 1]))
            both = torch.cat([inp, inp]); both[n:, 0] = labid[1]
            lg = m(both)                                               # (2n, L, nout)
            t2 = tgt.repeat(2, 1)
            mask = (t2 >= 0)
            g_idx = t2.clamp_min(0)[..., None]
            for j, T in enumerate(TEMPS):
                lp = torch.log_softmax(lg / T, -1).gather(-1, g_idx)[..., 0] * mask    # (2n, L) token log-probs
                ll[s:s + n, k, 0, j] = lp[:n].sum(1); ll[s:s + n, k, 1, j] = lp[n:].sum(1)
                if T in FT:
                    d = lp[n:] - lp[:n]                                # per-token LLR (label 1 - label 0)
                    acc = torch.zeros((n, NC + 1), device=dev).scatter_add_(1, tcol, d)
                    fld[s:s + n, FT.index(T)] += acc / K
                del lp
        log(f"order {k + 1}/{K} done, {(k + 1) * n_all / (time.time() - t0):.0f} rows/s")
    o1, o2 = np.empty(ll.shape, np.float32), np.empty(fld.shape, np.float32)
    o1[srt] = ll.cpu().numpy(); o2[srt] = fld.cpu().numpy()
    if not np.isfinite(o1).all() or (o1 == 0).mean() > 0.01 or not np.isfinite(o2).all():
        raise RuntimeError("non-finite or zero log-likelihoods")
    return o1, o2


if __name__ == "__main__":
    m = LM(NTOK, V + 1, TMAX, nl=NL, nh=NH, d=D)
    m.load_state_dict(torch.load(INP / "replica_distilgpt2_e20_s42.pt", map_location="cpu", weights_only=True))
    m = m.to(dev).eval()
    allr = np.arange(ntr + nte)
    rows = np.array_split(allr, NSH)[SHARD]
    if LIMIT:
        rows = rows[:LIMIT]
    log(f"device {torch.cuda.get_device_name(0) if CUDA else 'cpu'} rows {len(rows)} T {TMAX} V {V}")
    ll, fld = score(m, rows)
    np.save(OUT / f"ll_{SHARD}.npy", ll); np.save(OUT / f"fld_{SHARD}.npy", fld); np.save(OUT / f"rows_{SHARD}.npy", rows)
    tr = rows < ntr
    if tr.sum() and len(np.unique(y[rows[tr]])) == 2:
        for j, T in enumerate(TEMPS):
            sc = np.logaddexp.reduce(ll[tr, :, 1, j].astype(np.float64), 1) - np.logaddexp.reduce(ll[tr, :, 0, j].astype(np.float64), 1)
            log(f"T {T}: train-row AUC {roc_auc_score(y[rows[tr]], sc):.6f}")
        log(f"field-sum T1 AUC {roc_auc_score(y[rows[tr]], fld[tr, 0].sum(1)):.6f}")
    log("DONE")
