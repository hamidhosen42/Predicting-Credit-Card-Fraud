"""Target-first compact language-model member, own implementation for Apple MPS.

Recipe: Chris Deotte (S6E10 1st place, "TFMs and LLMs with tabular data"); GReaT (Borisov et al. 2023). Compact row format
as described in megayak's public S6E11 LM write-up (one learned token per column, softmax over the value tokens the data
uses plus END). This file is written from scratch; no code from downloaded banks is imported or executed.

  * a row is written label first: [LABEL] then the 24 fields in a fresh random order, each field = <col token> + value tokens
  * loss on value tokens and on END (the target after a value's last token); column tokens are inputs only
  * replica: the pretrained GPT-2 is first trained on the 20k original rows (the generator's own source), then per fold
  * a held-out row is scored under both labels for K random orders;
    log-odds = logsumexp_k ll(row | True) - logsumexp_k ll(row | False) + prior log-odds of the training fold
Folds: experiments/folds.npy (StratifiedKFold(5, shuffle=True, random_state=42)).

Usage: python3 lm_tf.py check | bench | run [--folds 0,1,2,3,4] | collect
Env:   MODEL (distilgpt2|gpt2) EPOCHS BATCH LR REP_EPOCHS REP_BATCH K_OOF K_TEST SEED TAG DTYPE (bf16|fp16|fp32)
"""
import argparse, os, sys, time, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
TAG = os.environ.get("TAG", "lmA")
MODEL = os.environ.get("MODEL", "distilgpt2")
OUT = EXP / "lm" / TAG
CK = OUT / "ckpt"
for d in (OUT, CK):
    d.mkdir(parents=True, exist_ok=True)
CACHE = EXP / "lm" / "cache_gpt2bpe.npz"          # gpt2 and distilgpt2 share the BPE tokenizer
ORIG = ROOT / "banks_new/milanfx__s6e11originaldata/credit_card_fraud_2026.csv"
dev = torch.device("mps")
DT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[os.environ.get("DTYPE", "bf16")]
LMAX = 6                                           # column token + up to 5 value tokens
EPOCHS = int(os.environ.get("EPOCHS", 4))
BATCH = int(os.environ.get("BATCH", 64))
LR = float(os.environ.get("LR", 1e-4))
REP_EPOCHS = int(os.environ.get("REP_EPOCHS", 20))
REP_BATCH = int(os.environ.get("REP_BATCH", 32))
K_OOF = int(os.environ.get("K_OOF", 8))
K_TEST = int(os.environ.get("K_TEST", 4))
SEED = int(os.environ.get("SEED", 42))
SCORE_BS = int(os.environ.get("SCORE_BS", 512))
FIXED_T = int(os.environ.get("FIXED_T", 0))       # pad every batch to this length (0 = per-batch max)


def log(*a):
    s = time.strftime("%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(OUT / "run.log", "a") as fh:
        fh.write(s + "\n")


# ---------------------------------------------------------------- data
def build_cache():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
    tr, te, og = rd(ROOT / "data/train.csv"), rd(ROOT / "data/test.csv"), rd(ORIG)
    cols = [c for c in tr.columns if c not in ("id", "is_fraud")]
    allv = pd.concat([tr[cols], te[cols], og[cols]], ignore_index=True)
    used, per = set(), []
    lab = [tok.encode(" False")[0], tok.encode(" True")[0]]
    for c in cols:
        codes, uniq = pd.factorize(allv[c], sort=False)
        ids = [tok.encode(" " + (str(v).strip() or "None")) for v in uniq]
        assert codes.min() >= 0 and max(map(len, ids)) <= LMAX - 1, (c, max(map(len, ids)))
        used.update(i for x in ids for i in x)
        per.append((codes, ids))
    vocab = np.array(sorted(used))
    remap = {g: i for i, g in enumerate(vocab)}
    V = len(vocab)
    COL0 = V + 4                                   # V = END, V+1 = PAD, V+2 = label False, V+3 = label True
    toks = np.full((len(allv), len(cols), LMAX), -1, np.int16)
    for j, (codes, ids) in enumerate(per):
        t = np.full((len(ids), LMAX), -1, np.int16)
        t[:, 0] = COL0 + j
        for i, x in enumerate(ids):
            t[i, 1:1 + len(x)] = [remap[g] for g in x]
        toks[:, j, :] = t[codes]
    y = np.r_[tr.is_fraud.astype(float).values, np.full(len(te), -1.0), og.is_fraud.astype(float).values].astype(np.int8)
    colids = np.full((len(cols), 8), -1, np.int64)
    for j, c in enumerate(cols):
        x = tok.encode(" " + c)[:8]
        colids[j, :len(x)] = x
    np.savez(CACHE, toks=toks, y=y, vocab=vocab, colids=colids, ntr=len(tr), nte=len(te), lab=np.array(lab),
             comma=np.array(tok.encode(",")))


def load_data():
    if not CACHE.exists():
        build_cache()
    z = np.load(CACHE)
    g = dict(toks=z["toks"], y=z["y"].astype(np.int64), vocab=z["vocab"], colids=z["colids"], ntr=int(z["ntr"]),
             nte=int(z["nte"]), lab=z["lab"], comma=z["comma"])
    g["V"] = len(g["vocab"])
    g["END"], g["PAD"], g["LAB"], g["COL0"] = g["V"], g["V"] + 1, g["V"] + 2, g["V"] + 4
    g["NC"] = g["toks"].shape[1]
    g["NTOK"] = g["COL0"] + g["NC"]
    g["T"] = int((g["toks"] >= 0).sum((1, 2)).max()) + 1
    return g


class Rows:
    """Rows on the GPU; builds inputs/targets on device."""

    def __init__(self, g):
        self.g = g
        self.t = torch.from_numpy(g["toks"]).to(dev)
        self.lens = (g["toks"] >= 0).sum((1, 2)) + 1
        self.labid = torch.tensor([g["LAB"], g["LAB"] + 1], dtype=torch.long, device=dev)

    def perm(self, n):
        return torch.rand(n, self.g["NC"], device=dev).argsort(1)

    def batches(self, rows, bs, rs, group=64):
        o = rs.permutation(rows)[:len(rows) // bs * bs]
        for c in range(0, len(o), bs * group):                      # similar lengths per batch: less padding
            s = o[c:c + bs * group]
            o[c:c + bs * group] = s[np.argsort(self.lens[s], kind="stable")]
        b = o.reshape(-1, bs)[rs.permutation(len(o) // bs)]
        return b, self.lens[b].max(1)

    def assemble(self, idx, lab, perm, T):
        g = self.g
        B = idx.shape[0]
        seg = self.t[idx].long().gather(1, perm[:, :, None].expand(-1, -1, LMAX)).reshape(B, -1)
        valid = seg >= 0
        pos = torch.where(valid, valid.cumsum(1), torch.full_like(seg, T + 1))   # slot 0 = label, T+1 = dump
        buf = torch.full((B, T + 2), g["PAD"], dtype=torch.long, device=dev)
        buf.scatter_(1, pos, seg.clamp_min(0))
        buf = buf[:, :T + 1]
        buf[:, 0] = self.labid[lab]
        cur, nxt = buf[:, :-1], buf[:, 1:]
        tgt = torch.where(nxt < g["V"], nxt, torch.full_like(nxt, g["END"]))   # a column token or pad ends a value
        tgt = torch.where(cur == g["PAD"], torch.full_like(tgt, -100), tgt)
        tgt[:, 0] = -100                                                          # label -> first column token
        return cur.contiguous(), tgt


# ---------------------------------------------------------------- model (GPT-2 maths)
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
        with torch.autocast("mps", dtype=DT or torch.float32, enabled=DT is not None):
            h = s.drop(s.wte(x) + s.wpe.weight[:x.shape[1]])
            for b in s.h:
                h = b(h)
            h = s.ln_f(h)
        return h.float() @ s.wte.weight[:s.nout].float().T        # logits in fp32 (they reach ~100)


def copy_blocks(m, sd):
    P = "transformer."
    with torch.no_grad():
        for i, b in enumerate(m.h):
            q = f"{P}h.{i}."
            for name in ("ln_1", "ln_2"):
                getattr(b, name).weight.copy_(sd[q + name + ".weight"]); getattr(b, name).bias.copy_(sd[q + name + ".bias"])
            for name, key in (("qkv", "attn.c_attn"), ("proj", "attn.c_proj"), ("fc", "mlp.c_fc"), ("out", "mlp.c_proj")):
                getattr(b, name).weight.copy_(sd[q + key + ".weight"].T); getattr(b, name).bias.copy_(sd[q + key + ".bias"])
        m.ln_f.weight.copy_(sd[P + "ln_f.weight"]); m.ln_f.bias.copy_(sd[P + "ln_f.bias"])


def hf_state():
    from transformers import GPT2LMHeadModel
    hf = GPT2LMHeadModel.from_pretrained(MODEL)
    return hf.state_dict(), hf.config


def from_pretrained(g):
    sd, cfg = hf_state()
    m = LM(g["NTOK"], g["V"] + 1, g["T"], nl=cfg.n_layer, nh=cfg.n_head, d=cfg.n_embd)
    copy_blocks(m, sd)
    w = sd["transformer.wte.weight"]
    with torch.no_grad():
        m.wpe.weight.copy_(sd["transformer.wpe.weight"][:g["T"]])
        m.wte.weight[:g["V"]] = w[torch.from_numpy(g["vocab"])]
        m.wte.weight[g["END"]] = w[int(g["comma"][0])]
        m.wte.weight[g["PAD"]] = w.mean(0)
        m.wte.weight[g["LAB"]:g["LAB"] + 2] = w[torch.from_numpy(g["lab"])]
        for j, r in enumerate(g["colids"]):
            m.wte.weight[g["COL0"] + j] = w[torch.from_numpy(r[r >= 0])].mean(0)
    return m.to(dev)


# ---------------------------------------------------------------- train / score
def save_atomic(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(m, R, ydev, rows, epochs, bs, lr, name, seed, max_steps=None, hook=None):
    per = len(rows) // bs
    total = per * epochs
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    ck, start = CK / f"{name}.pt", 0
    skip = 0
    if ck.exists():
        s = torch.load(ck, map_location=dev, weights_only=True)
        m.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); start = int(s["epoch"]) + 1; skip = int(s.get("step", 0))
        log(f"{name}: resumed at epoch {start + 1} step {skip}")
    m.train()
    t0, seen = time.time(), 0
    run = torch.zeros((), device=dev)
    for ep in range(start, epochs):
        torch.manual_seed(seed * 1000 + ep)
        bt, tb = R.batches(rows, bs, np.random.RandomState((seed * 1000 + ep) % 2**31))
        bt_d = torch.as_tensor(bt, device=dev)
        run.zero_()
        for s in range(per):
            if ep == start and s < skip:
                continue
            step = ep * per + s
            for grp in opt.param_groups:
                grp["lr"] = lr * min(1.0, (step + 1) / 200) * max(0.0, 1 - step / total)
            idx = bt_d[s]
            inp, tgt = R.assemble(idx, ydev[idx], R.perm(bs), FIXED_T or int(tb[s]))
            lg = m(inp)
            loss = F.cross_entropy(lg.view(-1, lg.shape[-1]), tgt.reshape(-1), ignore_index=-100)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            run += loss.detach(); seen += bs
            if (s + 1) % 500 == 0:
                torch.mps.empty_cache()
            if (s + 1) % 100 == 0:                        # MPS can fail silently (out of GPU memory -> zeros): stop early
                lv = loss.item()
                if not np.isfinite(lv) or lv < 0.02:
                    raise RuntimeError(f"{name}: abnormal loss {lv} at epoch {ep + 1} step {s + 1} (GPU failure?)")
            if (s + 1) % 1000 == 0 and (s + 1) < per:
                if all(torch.isfinite(p_).all().item() for p_ in m.parameters()):
                    save_atomic({"model": m.state_dict(), "opt": opt.state_dict(), "epoch": ep - 1, "step": s + 1}, ck)
            if (s + 1) % 1000 == 0:
                log(f"{name} ep {ep + 1}/{epochs} step {s + 1}/{per} loss {run.item() / 1000:.4f} {seen / (time.time() - t0):.0f} rows/s")
                run.zero_()
            if max_steps and s + 1 >= max_steps:
                torch.mps.synchronize()
                return seen / (time.time() - t0)
        if not all(torch.isfinite(p_).all().item() for p_ in m.parameters()):
            raise RuntimeError(f"{name}: non-finite weights at end of epoch {ep + 1}")
        save_atomic({"model": m.state_dict(), "opt": opt.state_dict(), "epoch": ep, "step": 0}, ck)
        log(f"{name}: epoch {ep + 1}/{epochs} done, {(time.time() - t0) / 60:.1f} min")
        if hook:
            hook(m, ep)
    return None


@torch.no_grad()
def score(m, R, rows, K, seed, bs=SCORE_BS):
    """log p(row | False), log p(row | True) for K random orders: float32 [n, K, 2]."""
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
            inp, tgt = R.assemble(idx, torch.zeros(n, dtype=torch.long, device=dev), R.perm(n), FIXED_T or int(ls[min(s + n, len(rows)) - 1]))
            both = torch.cat([inp, inp]); both[n:, 0] = R.labid[1]
            lg = m(both)
            nll = F.cross_entropy(lg.view(-1, lg.shape[-1]), tgt.repeat(2, 1).reshape(-1), ignore_index=-100,
                                  reduction="none").view(2 * n, -1).sum(1)
            out[s:s + n, k, 0] = -nll[:n]; out[s:s + n, k, 1] = -nll[n:]
    res = np.empty((len(rows), K, 2), np.float32)
    res[srt] = out.cpu().numpy()
    if not np.isfinite(res).all() or (res == 0).mean() > 0.01:
        raise RuntimeError("scoring produced non-finite or zero log-likelihoods (GPU failure?)")
    m.train()
    return res


def bayes(ll, prior):
    t = np.logaddexp.reduce(ll[:, :, 1].astype(np.float64), axis=1)
    f = np.logaddexp.reduce(ll[:, :, 0].astype(np.float64), axis=1)
    return t - f + np.log(prior / (1 - prior))


def replica(g, R, ydev):
    p = EXP / "lm" / f"replica_{MODEL}_e{REP_EPOCHS}_s{SEED}.pt"
    m = from_pretrained(g)
    if p.exists():
        m.load_state_dict(torch.load(p, map_location=dev, weights_only=True))
        return m
    rows = np.arange(g["ntr"] + g["nte"], len(g["y"]))
    train(m, R, ydev, rows, REP_EPOCHS, REP_BATCH, LR, f"replica_{MODEL}", SEED)
    save_atomic(m.state_dict(), p)
    (CK / f"replica_{MODEL}.pt").unlink(missing_ok=True)
    return m


def run(g, which):
    R = Rows(g)
    y = g["y"]
    ydev = torch.as_tensor(np.maximum(y, 0), device=dev)
    ntr, nte = g["ntr"], g["nte"]
    test = np.arange(ntr, ntr + nte)
    fold = np.load(EXP / "folds.npy")
    t0 = time.time()
    import gc
    m = replica(g, R, ydev)
    rep_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    log(f"replica ready, {(time.time() - t0) / 60:.1f} min")
    for f in which:
        done = OUT / f"test_{f}.npy"
        if done.exists():
            log(f"fold {f}: already scored"); continue
        t1 = time.time()
        a = np.where(fold != int(f))[0]
        b = np.where(fold == int(f))[0]
        m.load_state_dict(rep_state); m.train()
        gc.collect(); torch.mps.empty_cache()
        hook = None
        if f == "0":                                    # progress check: all positives + 20k negatives of fold 0, 2 orders
            rs = np.random.RandomState(0)
            ev = np.r_[b[y[b] == 1], rs.choice(b[y[b] == 0], 20000, replace=False)]

            def hook(mm, ep):
                ll = score(mm, R, ev, 2, 7)
                log(f"fold 0 epoch {ep + 1}: sample AUC {roc_auc_score(y[ev], (ll[:, :, 1] - ll[:, :, 0]).mean(1)):.6f}")
        train(m, R, ydev, a, EPOCHS, BATCH, LR, f"fold_{f}", SEED + int(f), hook=hook)
        t2 = time.time()
        prior = y[a].mean()
        ll = score(m, R, b, K_OOF, SEED + 100 + int(f))
        np.save(OUT / f"oof_{f}.npy", ll)
        z = bayes(ll, prior)
        log(f"fold {f}: AUC {roc_auc_score(y[b], z):.6f} (one order {roc_auc_score(y[b], ll[:, 0, 1] - ll[:, 0, 0]):.6f})")
        lt = score(m, R, test, K_TEST, SEED + 200 + int(f))
        np.save(done, lt)
        log(f"fold {f}: train {(t2 - t1) / 60:.1f} min, score {(time.time() - t2) / 60:.1f} min")
        gc.collect(); torch.mps.empty_cache()
    log("requested folds finished")


def collect(g):
    """Assemble OOF / test log-odds when all folds exist -> experiments/oof/LM_<TAG>_{oof,test}.npy"""
    y = g["y"][:g["ntr"]]
    fold = np.load(EXP / "folds.npy")
    oof = np.zeros(g["ntr"]); tst = []
    for f in range(5):
        a, b = fold != f, np.where(fold == f)[0]
        prior = y[a].mean()
        oof[b] = bayes(np.load(OUT / f"oof_{f}.npy"), prior)
        tst.append(bayes(np.load(OUT / f"test_{f}.npy"), prior))
    tst = np.mean(tst, 0)
    np.save(EXP / "oof" / f"LM_{TAG}_oof.npy", oof); np.save(EXP / "oof" / f"LM_{TAG}_test.npy", tst)
    fa = [roc_auc_score(y[fold == f], oof[fold == f]) for f in range(5)]
    log(f"collected: OOF AUC {roc_auc_score(y, oof):.6f} folds {np.round(fa, 5).tolist()}")


# ---------------------------------------------------------------- checks
def check(g):
    from transformers import GPT2LMHeadModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    hf = GPT2LMHeadModel.from_pretrained(MODEL).eval()
    cfg = hf.config
    m = LM(50257, 50257, 1024, nl=cfg.n_layer, nh=cfg.n_head, d=cfg.n_embd, p=0.0).eval()
    copy_blocks(m, hf.state_dict())
    with torch.no_grad():
        m.wte.weight.copy_(hf.state_dict()["transformer.wte.weight"]); m.wpe.weight.copy_(hf.state_dict()["transformer.wpe.weight"])
        ids = torch.tensor([tok.encode("is_fraud is True, amount_usd is 61.16, card_type is Visa")])
        global DT
        keep, DT = DT, None
        d = (m(ids) - hf(ids).logits).abs().max().item()
        DT = keep
    print("max logit difference vs Hugging Face:", d); assert d < 1e-2
    R = Rows(g)
    inp, tgt = R.assemble(torch.tensor([0, 1], device=dev), torch.tensor([0, 1], device=dev), R.perm(2), int(R.lens[:2].max()))
    nm = lambda t: ("END" if t == g["END"] else "PAD" if t == g["PAD"] else "F" if t == g["LAB"] else "T" if t == g["LAB"] + 1
                    else f"<c{t - g['COL0']}>" if t >= g["COL0"] else "-" if t < 0 else tok.decode([int(g["vocab"][t])]))
    for r in range(2):
        print(" ".join(f"{nm(int(a))}>{nm(int(b))}" for a, b in zip(inp[r].tolist(), tgt[r].tolist()))[:700])
    real = (g["toks"][:g["ntr"]] >= 0).sum((1, 2))
    print("T", g["T"], "V", g["V"], "NTOK", g["NTOK"], "| tokens per row mean", real.mean() + 1, "max", real.max() + 1)
    n_t = int((tgt[0] >= 0).sum()); print("targets row 0:", n_t, "expected", int(real[0]) - 0, "END count", int((tgt[0] == g["END"]).sum()))
    assert int((tgt[0] == g["END"]).sum()) == g["NC"]


def bench(g):
    R = Rows(g)
    ydev = torch.as_tensor(np.maximum(g["y"], 0), device=dev)
    rows = np.arange(g["ntr"])
    m = from_pretrained(g)
    r = train(m, R, ydev, rows, 1, BATCH, LR, f"bench_{MODEL}", 1, max_steps=120)
    print(f"{MODEL} {os.environ.get('DTYPE', 'bf16')} train batch {BATCH}: {r:.0f} rows/s "
          f"-> {EPOCHS} epochs x 560k rows = {EPOCHS * 559968 / r / 3600:.2f} h per fold", flush=True)
    (CK / f"bench_{MODEL}.pt").unlink(missing_ok=True)
    a = np.arange(20000)
    t = time.time(); score(m, R, a, 1, 1); torch.mps.synchronize()
    sr = len(a) / (time.time() - t)
    print(f"score: {sr:.0f} rows/s (both labels, one order) -> OOF {K_OOF} orders + test {K_TEST} orders = "
          f"{(140000 * K_OOF + 299984 * K_TEST) / sr / 3600:.2f} h per fold", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "bench", "run", "collect"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    a = ap.parse_args()
    torch.manual_seed(SEED)
    g = load_data()
    if a.mode == "check":
        check(g)
    elif a.mode == "bench":
        bench(g)
    elif a.mode == "collect":
        collect(g)
    else:
        log(f"start: model {MODEL} dtype {os.environ.get('DTYPE', 'bf16')} epochs {EPOCHS} batch {BATCH} lr {LR} "
            f"rep {REP_EPOCHS}x{REP_BATCH} K {K_OOF}/{K_TEST} seed {SEED} T {g['T']} V {g['V']}")
        run(g, a.folds.split(","))
