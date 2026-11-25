"""Synthetic rows from the REPLICA LM (distilgpt2 trained on the 20k original rows), sampled the way the competition data
was made: label first, then the fields (random order) token by token at softmax temperature TEMP.
Output uses the cache format: toks (N, NC, LMAX) int16 in canonical column order, [COL token, value tokens..., -1 pad].
Usage: python gen_k.py <input_dir> <out_dir> <tag> <n_rows> <temp> <p_fraud> <seed>"""
import sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

INP, OUT, TAG = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
N, TEMP, PF, SEED = int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7])
OUT.mkdir(parents=True, exist_ok=True)
CUDA = torch.cuda.is_available()
dev = torch.device("cuda" if CUDA else "cpu")
LMAX, NL, NH, D = 6, 6, 12, 768
BS = 2048 if CUDA else 64


def log(*a):
    s = time.strftime("%m-%d %H:%M:%S ") + f"[{TAG}] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(OUT / f"gen_{TAG}.log", "a") as fh:
        fh.write(s + "\n")


z = np.load(INP / "cache_gpt2bpe.npz")
toks = z["toks"]
V = len(z["vocab"])
END, PAD, LAB, COL0 = V, V + 1, V + 2, V + 4
NC = toks.shape[1]
NTOK = COL0 + NC
TMAX = int((toks >= 0).sum((1, 2)).max()) + 1
# per column: which value tokens ever occur in that column (train + test + original rows)
colmask = np.zeros((NC, V + 1), bool)
for j in range(NC):
    v = toks[:, j, 1:]
    colmask[j, np.unique(v[v >= 0])] = True
colmask[:, END] = True
colmask_t = torch.from_numpy(colmask).to(dev)


class Block(nn.Module):
    def __init__(s, d, nh):
        super().__init__()
        s.ln_1, s.ln_2 = nn.LayerNorm(d, eps=1e-5), nn.LayerNorm(d, eps=1e-5)
        s.qkv, s.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.fc, s.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        s.nh = nh

    def step(s, x, K, Vc, pos):                       # x (B, 1, D); K, Vc (B, nh, TMAX, hd) caches
        B, _, Dm = x.shape
        q, k, v = s.qkv(s.ln_1(x)).split(Dm, 2)
        sh = lambda t: t.view(B, 1, s.nh, Dm // s.nh).transpose(1, 2)
        K[:, :, pos:pos + 1] = sh(k); Vc[:, :, pos:pos + 1] = sh(v)
        a = F.scaled_dot_product_attention(sh(q), K[:, :, :pos + 1], Vc[:, :, :pos + 1])
        x = x + s.proj(a.transpose(1, 2).reshape(B, 1, Dm))
        return x + s.out(F.gelu(s.fc(s.ln_2(x)), approximate="tanh"))


class LM(nn.Module):
    def __init__(s, ntok, nout, T, nl, nh=12, d=768):
        super().__init__()
        s.wte, s.wpe = nn.Embedding(ntok, d), nn.Embedding(T, d)
        s.h = nn.ModuleList(Block(d, nh) for _ in range(nl))
        s.ln_f, s.nout = nn.LayerNorm(d, eps=1e-5), nout

    def step(s, tok, pos, cache):
        with torch.autocast("cuda", dtype=torch.float16, enabled=CUDA):
            h = s.wte(tok)[:, None] + s.wpe.weight[pos]
            for b, (K, Vc) in zip(s.h, cache):
                h = b.step(h, K, Vc, pos)
            h = s.ln_f(h)
        return h[:, 0].float() @ s.wte.weight[:s.nout].float().T


@torch.no_grad()
def gen_batch(m, B, g):
    hd = D // NH
    dt = torch.float16 if CUDA else torch.float32
    cache = [(torch.zeros(B, NH, TMAX, hd, dtype=dt, device=dev), torch.zeros(B, NH, TMAX, hd, dtype=dt, device=dev))
             for _ in range(NL)]
    lab = (torch.rand(B, generator=g, device=dev) < PF).long()
    perm = torch.rand(B, NC, generator=g, device=dev).argsort(1)
    out = torch.full((B, NC, LMAX), -1, dtype=torch.long, device=dev)
    out[:, :, 0] = COL0 + torch.arange(NC, device=dev)
    ar = torch.arange(B, device=dev)
    ci = torch.zeros(B, dtype=torch.long, device=dev)            # index into perm of the current column
    nv = torch.zeros(B, dtype=torch.long, device=dev)            # value tokens emitted for the current column
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    m.step(LAB + lab, 0, cache)                                  # label token (its prediction is not used)
    inp = COL0 + perm[:, 0]
    for pos in range(1, TMAX):
        lg = m.step(inp, pos, cache) / TEMP
        col = perm[ar, ci]
        allow = colmask_t[col].clone()
        allow[nv == 0, END] = False                              # a value has at least one token
        force_end = nv >= LMAX - 1
        allow[force_end] = False; allow[force_end, END] = True
        lg = lg.masked_fill(~allow, float("-inf"))
        tok = torch.multinomial(torch.softmax(lg, -1), 1, generator=g)[:, 0]
        is_end = (tok == END) & ~done
        is_val = (tok != END) & ~done
        out[ar[is_val], col[is_val], 1 + nv[is_val]] = tok[is_val]
        nv = torch.where(is_val, nv + 1, nv)
        last = is_end & (ci == NC - 1)
        adv = is_end & ~last
        ci = torch.where(adv, ci + 1, ci); nv = torch.where(adv, torch.zeros_like(nv), nv)
        done = done | last
        nxt = torch.where(is_val, tok, COL0 + perm[ar, ci.clamp(max=NC - 1)])
        inp = torch.where(done, torch.full_like(nxt, PAD), nxt)
        if bool(done.all()):
            break
    return out.to(torch.int16).cpu().numpy(), lab.to(torch.int8).cpu().numpy(), done.cpu().numpy()


if __name__ == "__main__":
    m = LM(NTOK, V + 1, TMAX, nl=NL, nh=NH, d=D)
    sd = torch.load(INP / "replica_distilgpt2_e20_s42.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(sd)
    m = m.to(dev).eval()
    g = torch.Generator(device=dev); g.manual_seed(SEED)
    log(f"device {torch.cuda.get_device_name(0) if CUDA else 'cpu'} N {N} T {TEMP} p_fraud {PF} TMAX {TMAX}")
    T_, L_, D_ = [], [], []
    t0, n = time.time(), 0
    while n < N:
        b = min(BS, N - n)
        o, l, d = gen_batch(m, b, g)
        T_.append(o); L_.append(l); D_.append(d); n += b
        if len(T_) % 20 == 0:
            log(f"{n}/{N} rows, {n / (time.time() - t0):.0f} rows/s, complete {np.concatenate(D_).mean():.4f}")
    toks_g, lab_g, ok = np.concatenate(T_), np.concatenate(L_), np.concatenate(D_)
    np.savez_compressed(OUT / f"syn_{TAG}.npz", toks=toks_g, y=lab_g, ok=ok)
    log(f"done {N} rows in {(time.time() - t0) / 60:.1f} min; complete {ok.mean():.4f}; fraud {lab_g.mean():.4f}")
