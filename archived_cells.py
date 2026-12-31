"""Original source cells 1 through 5. The historical rope arm is a hybrid."""
# %% Archived cell 1
# ═══════════════════════════════════════════════════════════
#  CONFIG — edit then Run All
# ═══════════════════════════════════════════════════════════
QUICK_MODE = False          # True ≈ 8 min, False ≈ 5 hr
SAVE_PATH  = "results.json"

import torch, os, math, time, json
import numpy as np
from collections import defaultdict

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
if DEVICE == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name()}")

# — architecture —
N_LAYERS   = 2
N_HEADS    = 4
DROPOUT    = 0.1

# — data —
V_BRACKETS = 35            # chance ≈ 1/35 ≈ 2.9 %
TRAIN_DEPTH, TEST_DEPTH = 5, 10
N_TRAIN, N_VAL, N_TEST  = 8000, 1000, 2000

# — training —
BATCH_SIZE = 64
N_EPOCHS   = 20
LR         = 3e-4

# — sweep grid —
if QUICK_MODE:
    N_EMBD_LIST = [32, 128]
    SEEDS       = [42]
    POS_TYPES   = ["rope", "quadrify", "alibi"]
else:
    N_EMBD_LIST = [32, 64, 128, 256]
    SEEDS       = [42, 123, 456]
    POS_TYPES   = ["alibi", "quadrify", "cubify", "quartify", "rope"]

PATTERNS   = ["nested", "cross_serial", "sequential"]
VOCAB_SIZE = 2 * V_BRACKETS + 2
BOS_TOKEN  = 2 * V_BRACKETS
PAD_TOKEN  = 2 * V_BRACKETS + 1

total = len(N_EMBD_LIST) * len(POS_TYPES) * len(PATTERNS) * len(SEEDS)
tag = "QUICK" if QUICK_MODE else "FULL"
print(f"\n🔬 {tag} MODE: {total} runs")
print(f"   dims     {N_EMBD_LIST}")
print(f"   schemes  {POS_TYPES}")
print(f"   seeds    {SEEDS}")
# %% Archived cell 2
# ═══════════════════════════════════════════════════════════
#  DATA GENERATION
# ═══════════════════════════════════════════════════════════
import torch.nn.functional as F

def gen_seq(depth, pattern):
    types = np.random.randint(0, V_BRACKETS, size=depth)
    opens = types.tolist()

    if pattern == "sequential":
        seq = []
        for t in types:
            seq.append(t)
            seq.append(t + V_BRACKETS)
        inp = [BOS_TOKEN] + seq
        tgt = seq + [PAD_TOKEN]
        for i in range(len(tgt)):
            if i < len(seq) and seq[i] < V_BRACKETS:
                tgt[i] = -100
        tgt[-1] = -100
        return inp, tgt

    if pattern == "nested":
        closes = [t + V_BRACKETS for t in reversed(types)]
    elif pattern == "cross_serial":
        closes = [t + V_BRACKETS for t in types]
    else:
        raise ValueError(pattern)

    seq = opens + closes
    inp = [BOS_TOKEN] + seq
    tgt = seq + [PAD_TOKEN]
    for i in range(len(tgt)):
        if i < len(seq) and seq[i] < V_BRACKETS:
            tgt[i] = -100
    tgt[-1] = -100
    return inp, tgt


def make_dataset(n, depth, pattern):
    xs, ys = [], []
    for _ in range(n):
        x, y = gen_seq(depth, pattern)
        xs.append(x); ys.append(y)
    ml = max(len(x) for x in xs)
    for i in range(len(xs)):
        pad = ml - len(xs[i])
        xs[i] += [PAD_TOKEN] * pad
        ys[i] += [-100] * pad
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


# quick sanity
np.random.seed(0)
for p in PATTERNS:
    x, y = gen_seq(3, p)
    print(f"  {p:14s}  inp={x}  tgt={y}")
print(f"  vocab={VOCAB_SIZE}  chance={1/V_BRACKETS:.3f}")
# %% Archived cell 3
# ═══════════════════════════════════════════════════════════
#  POSITIONAL ENCODINGS
# ═══════════════════════════════════════════════════════════
import torch.nn as nn

# ---------- RoPE ----------
class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000.0):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv)

    def forward(self, seq_len, device):
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        f = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat([f, f], dim=-1)
        return emb.cos()[None, None], emb.sin()[None, None]   # (1,1,T,d)

def _rot_half(x):
    a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat([-b, a], dim=-1)

def apply_rope(q, k, cos, sin):
    return q * cos + _rot_half(q) * sin, k * cos + _rot_half(k) * sin

# ---------- polynomial bias family ----------
def _alibi_slopes(n_heads):
    def _pow2(n):
        s = 2 ** (-(2 ** -(math.log2(n) - 3)))
        return [s * s ** i for i in range(n)]
    if math.log2(n_heads).is_integer():
        return _pow2(n_heads)
    cp = 2 ** math.floor(math.log2(n_heads))
    sl = _pow2(cp) + _pow2(2 * cp)[0::2][: n_heads - cp]
    return sl

POLY_EXP = {"alibi": 1, "quadrify": 2, "cubify": 3, "quartify": 4}

def poly_bias(seq_len, n_heads, exp, device):
    """−m_h · |i−j|^p  with distance normalisation for p>1."""
    slopes = torch.tensor(_alibi_slopes(n_heads), device=device, dtype=torch.float32)
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    d = (pos[:, None] - pos[None, :]).abs()
    dp = d.pow(exp)
    if exp > 1:
        dp = dp / max(seq_len - 1, 1) ** (exp - 1)
    return -slopes[:, None, None] * dp[None]           # (H, T, T)

print("PE implementations OK")
print(f"  Polynomial ladder: { {k: f'|i−j|^{v}' for k,v in POLY_EXP.items()} }")
print(f"  RoPE: e^{{iθn}}")
# %% Archived cell 4
# ═══════════════════════════════════════════════════════════
#  TRANSFORMER
# ═══════════════════════════════════════════════════════════

class MHA(nn.Module):
    def __init__(self, d, h, pos_type, drop=0.1):
        super().__init__()
        self.h, self.hd, self.pt = h, d // h, pos_type
        self.qkv  = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(drop)
        self.rope = RotaryEmbedding(self.hd) if pos_type == "rope" else None

    def forward(self, x, bias=None):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if self.rope is not None:
            cos, sin = self.rope(T, x.device)
            q, k = apply_rope(q, k, cos[:, :, :T, :self.hd],
                                     sin[:, :, :T, :self.hd])
        att = (q @ k.transpose(-2, -1)) * self.hd ** -0.5
        if bias is not None:
            att = att + bias[:, :T, :T]
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        att = att.masked_fill(mask[None, None], float("-inf"))
        att = self.drop(F.softmax(att, dim=-1))
        out = (att @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, d, h, pt, drop=0.1):
        super().__init__()
        self.ln1  = nn.LayerNorm(d)
        self.attn = MHA(d, h, pt, drop)
        self.ln2  = nn.LayerNorm(d)
        self.mlp  = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(),
            nn.Linear(4 * d, d), nn.Dropout(drop))

    def forward(self, x, bias=None):
        x = x + self.attn(self.ln1(x), bias)
        return x + self.mlp(self.ln2(x))


class BracketLM(nn.Module):
    def __init__(self, V, d, h, nl, pt, drop=0.1):
        super().__init__()
        self.pt, self.h = pt, h
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(512, d) if pt == "rope" else None
        self.blocks = nn.ModuleList([Block(d, h, pt, drop) for _ in range(nl)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.poly_exp = POLY_EXP.get(pt)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def nparams(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x):
        B, T = x.shape
        h = self.tok(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(T, device=x.device))
        bias = poly_bias(T, self.h, self.poly_exp, x.device) if self.poly_exp else None
        for blk in self.blocks:
            h = blk(h, bias)
        return self.head(self.ln(h))

# smoke test
_m = BracketLM(VOCAB_SIZE, 64, N_HEADS, N_LAYERS, "quadrify").to(DEVICE)
_x = torch.randint(0, VOCAB_SIZE, (2, 12), device=DEVICE)
print(f"Smoke test: {_x.shape} → {_m(_x).shape},  {_m.nparams()/1e6:.2f}M params")
del _m, _x
# %% Archived cell 5
# ═══════════════════════════════════════════════════════════
#  TRAINING LOOP
# ═══════════════════════════════════════════════════════════

def train_epoch(model, tx, ty, opt):
    model.train()
    idx = torch.randperm(tx.shape[0])
    tot, nb = 0.0, 0
    for i in range(0, len(idx), BATCH_SIZE):
        b = idx[i : i + BATCH_SIZE]
        x, y = tx[b].to(DEVICE), ty[b].to(DEVICE)
        loss = F.cross_entropy(model(x).view(-1, VOCAB_SIZE), y.view(-1),
                               ignore_index=-100)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); tot += loss.item(); nb += 1
    return tot / max(nb, 1)


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    cor, tot = 0, 0
    for i in range(0, x.shape[0], 256):
        bx, by = x[i:i+256].to(DEVICE), y[i:i+256].to(DEVICE)
        p = model(bx).argmax(-1)
        m = by != -100
        cor += (p[m] == by[m]).sum().item()
        tot += m.sum().item()
    return cor / max(tot, 1)


def run_one(n_embd, pos_type, pattern, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

    trx, try_ = make_dataset(N_TRAIN, TRAIN_DEPTH, pattern)
    vx, vy    = make_dataset(N_VAL,   TRAIN_DEPTH, pattern)
    ex, ey    = make_dataset(N_TEST,  TEST_DEPTH,  pattern)

    model = BracketLM(VOCAB_SIZE, n_embd, N_HEADS, N_LAYERS,
                      pos_type, DROPOUT).to(DEVICE)
    npar = model.nparams()
    opt  = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, N_EPOCHS)

    best_va, best_sd = 0.0, None
    for ep in range(1, N_EPOCHS + 1):
        tl = train_epoch(model, trx, try_, opt); sched.step()
        va = evaluate(model, vx, vy)
        if va > best_va:
            best_va = va
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0:
            print(f"    Epoch {ep:2d}/{N_EPOCHS}  loss={tl:.4f}  "
                  f"val_acc={va:.3f}  lr={opt.param_groups[0]['lr']:.2e}")

    if best_sd: model.load_state_dict(best_sd); model.to(DEVICE)
    ta = evaluate(model, ex, ey)
    print(f"    ✓ Best val_acc={best_va:.3f}  extrap_test_acc={ta:.3f}")

    del model, opt, sched, best_sd, trx, try_, vx, vy, ex, ey
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    return dict(n_embd=n_embd, pos_type=pos_type, pattern=pattern,
                seed=seed, n_params=npar,
                best_val_acc=float(best_va), extrap_test_acc=float(ta))

print("Training functions OK")
