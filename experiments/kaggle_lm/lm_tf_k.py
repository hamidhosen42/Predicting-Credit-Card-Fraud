"""CUDA port of experiments/lm_tf.py for Kaggle (one fold per process). Same recipe and config as the Mac run lmA:
distilgpt2, 4 epochs, batch 128, lr 1.5e-4, K 8/4, seed 42, starting from the Mac-trained replica checkpoint.
fp16 autocast + GradScaler (T4 has no fast bf16). Usage: python lm_tf_k.py <fold> <input_dir> <out_dir>"""
import os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

FOLD, INP, OUT = int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
DT = torch.float16
LMAX, EPOCHS, BATCH, LR, K_OOF, K_TEST, SEED, SCORE_BS = 6, 4, 128, 1.5e-4, 8, 4, 42, 512
NL, NH, D = 6, 12, 768                                   # distilgpt2


def log(*a):
    s = time.strftime("%m-%d %H:%M:%S ") + f"[fold {FOLD}] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(OUT / f"run_{FOLD}.log", "a") as fh:
        fh.write(s + "\n")


def load_data():
    z = np.load(INP / "cache_gpt2bpe.npz")
    g = dict(toks=z["toks"], y=z["y"].astype(np.int64), vocab=z["vocab"], ntr=int(z["ntr"]), nte=int(z["nte"]))
    g["V"] = len(g["vocab"])
    g["END"], g["PAD"], g["LAB"], g["COL0"] = g["V"], g["V"] + 1, g["V"] + 2, g["V"] + 4
    g["NC"] = g["toks"].shape[1]
    g["NTOK"] = g["COL0"] + g["NC"]
    g["T"] = int((g["toks"] >= 0).sum((1, 2)).max()) + 1
    return g


class Rows:
    def __init__(self, g):
        self.g = g
        self.t = torch.from_numpy(g["toks"]).to(dev)
        self.lens = (g["toks"] >= 0).sum((1, 2)) + 1
        self.labid = torch.tensor([g["LAB"], g["LAB"] + 1], dtype=torch.long, device=dev)

    def perm(self, n):
        return torch.rand(n, self.g["NC"], device=dev).argsort(1)

    def batches(self, rows, bs, rs, group=64):
        o = rs.permutation(rows)[:len(rows) // bs * bs]
        for c in range(0, len(o), bs * group):
            s = o[c:c + bs * group]
            o[c:c + bs * group] = s[np.argsort(self.lens[s], kind="stable")]
        b = o.reshape(-1, bs)[rs.permutation(len(o) // bs)]
        return b, self.lens[b].max(1)

    def assemble(self, idx, lab, perm, T):
        g = self.g
        B = idx.shape[0]
        seg = self.t[idx].long().gather(1, perm[:, :, None].expand(-1, -1, LMAX)).reshape(B, -1)
        valid = seg >= 0
        pos = torch.where(valid, valid.cumsum(1), torch.full_like(seg, T + 1))
        buf = torch.full((B, T + 2), g["PAD"], dtype=torch.long, device=dev)
        buf.scatter_(1, pos, seg.clamp_min(0))
        buf = buf[:, :T + 1]
        buf[:, 0] = self.labid[lab]
        cur, nxt = buf[:, :-1], buf[:, 1:]
        tgt = torch.where(nxt < g["V"], nxt, torch.full_like(nxt, g["END"]))
        tgt = torch.where(cur == g["PAD"], torch.full_like(tgt, -100), tgt)
        tgt[:, 0] = -100
        return cur.contiguous(), tgt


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
        a = F.scaled_dot_product_attention(sh(q), sh(k), sh(v), dropout_p=s.p if s.training else 0.0, is_causal=True)
        x = x + s.drop(s.proj(a.transpose(1, 2).reshape(B, T, D)))
        return x + s.drop(s.out(F.gelu(s.fc(s.ln_2(x)), approximate="tanh")))


class LM(nn.Module):
    def __init__(s, ntok, nout, T, nl, nh=12, d=768, p=0.1):
        super().__init__()
        s.wte, s.wpe = nn.Embedding(ntok, d), nn.Embedding(T, d)
        s.h = nn.ModuleList(Block(d, nh, p) for _ in range(nl))
        s.ln_f, s.drop, s.nout = nn.LayerNorm(d, eps=1e-5), nn.Dropout(p), nout

    def forward(s, x):
        with torch.autocast("cuda", dtype=DT):
            h = s.drop(s.wte(x) + s.wpe.weight[:x.shape[1]])
            for b in s.h:
                h = b(h)
            h = s.ln_f(h)
        return h.float() @ s.wte.weight[:s.nout].float().T


def train(m, R, ydev, rows):
    per = len(rows) // BATCH
    total = per * EPOCHS
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    seed = SEED + FOLD
    m.train()
    t0, seen = time.time(), 0
    run = torch.zeros((), device=dev)
    for ep in range(EPOCHS):
        torch.manual_seed(seed * 1000 + ep)
        bt, tb = R.batches(rows, BATCH, np.random.RandomState((seed * 1000 + ep) % 2**31))
        bt_d = torch.as_tensor(bt, device=dev)
        run.zero_()
        for s in range(per):
            step = ep * per + s
            for grp in opt.param_groups:
                grp["lr"] = LR * min(1.0, (step + 1) / 200) * max(0.0, 1 - step / total)
            idx = bt_d[s]
            inp, tgt = R.assemble(idx, ydev[idx], R.perm(BATCH), int(tb[s]))
            lg = m(inp)
            loss = F.cross_entropy(lg.view(-1, lg.shape[-1]), tgt.reshape(-1), ignore_index=-100)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            run += loss.detach(); seen += BATCH
            if (s + 1) % 1000 == 0:
                lv = run.item() / 1000
                log(f"ep {ep + 1}/{EPOCHS} step {s + 1}/{per} loss {lv:.4f} {seen / (time.time() - t0):.0f} rows/s")
                if not np.isfinite(lv) or lv < 0.02:
                    raise RuntimeError(f"abnormal loss {lv}")
                run.zero_()
        log(f"epoch {ep + 1}/{EPOCHS} done, {(time.time() - t0) / 60:.1f} min")


@torch.no_grad()
def score(m, R, rows, K, seed, bs=SCORE_BS):
    m.eval()
    torch.manual_seed(seed)
    srt = np.argsort(R.lens[rows], kind="stable")
    ls = R.lens[rows][srt]
    rows_t = torch.as_tensor(rows[srt], device=dev)
    out = torch.zeros((len(rows), K, 2), dtype=torch.float32, device=dev)
    for k in range(K):
        for s in range(0, len(rows), bs):
            idx = rows_t[s:s + bs]
            n = idx.numel()
            inp, tgt = R.assemble(idx, torch.zeros(n, dtype=torch.long, device=dev), R.perm(n), int(ls[min(s + n, len(rows)) - 1]))
            both = torch.cat([inp, inp]); both[n:, 0] = R.labid[1]
            lg = m(both)
            nll = F.cross_entropy(lg.view(-1, lg.shape[-1]), tgt.repeat(2, 1).reshape(-1), ignore_index=-100,
                                  reduction="none").view(2 * n, -1).sum(1)
            out[s:s + n, k, 0] = -nll[:n]; out[s:s + n, k, 1] = -nll[n:]
    res = np.empty((len(rows), K, 2), np.float32)
    res[srt] = out.cpu().numpy()
    if not np.isfinite(res).all() or (res == 0).mean() > 0.01:
        raise RuntimeError("scoring produced non-finite or zero log-likelihoods")
    m.train()
    return res


def bayes(ll, prior):
    t = np.logaddexp.reduce(ll[:, :, 1].astype(np.float64), axis=1)
    f = np.logaddexp.reduce(ll[:, :, 0].astype(np.float64), axis=1)
    return t - f + np.log(prior / (1 - prior))


if __name__ == "__main__":
    torch.manual_seed(SEED)
    g = load_data()
    log(f"GPU {torch.cuda.get_device_name(0)} T {g['T']} V {g['V']}")
    R = Rows(g)
    y = g["y"]
    ydev = torch.as_tensor(np.maximum(y, 0), device=dev)
    ntr, nte = g["ntr"], g["nte"]
    fold = np.load(INP / "folds.npy")
    m = LM(g["NTOK"], g["V"] + 1, g["T"], nl=NL, nh=NH, d=D)
    m.load_state_dict(torch.load(INP / "replica_distilgpt2_e20_s42.pt", map_location="cpu", weights_only=True))
    m = m.to(dev)
    a = np.where(fold != FOLD)[0]
    b = np.where(fold == FOLD)[0]
    t1 = time.time()
    train(m, R, ydev, a)
    t2 = time.time()
    prior = y[a].mean()
    ll = score(m, R, b, K_OOF, SEED + 100 + FOLD)
    np.save(OUT / f"oof_{FOLD}.npy", ll)
    z = bayes(ll, prior)
    log(f"AUC {roc_auc_score(y[b], z):.6f} (one order {roc_auc_score(y[b], ll[:, 0, 1] - ll[:, 0, 0]):.6f})")
    lt = score(m, R, np.arange(ntr, ntr + nte), K_TEST, SEED + 200 + FOLD)
    np.save(OUT / f"test_{FOLD}.npy", lt)
    log(f"train {(t2 - t1) / 60:.1f} min, score {(time.time() - t2) / 60:.1f} min. DONE")
