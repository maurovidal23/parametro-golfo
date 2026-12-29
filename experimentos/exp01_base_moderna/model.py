"""Transformer causal denso moderno (EXP-01): RMSNorm, sin bias, GQA, QK-Norm, RoPE y SwiGLU."""
import torch
import torch.nn.functional as F
from torch import nn

_HAS_ENABLE_GQA = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 5)


def rope_cache(length, head_dim, device, base=10000.0):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


class RMSNorm(nn.Module):
    """RMSNorm idéntico a Qwen3RMSNorm (varianza en float32 y peso multiplicativo)."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x_f = x.float()
        y = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * y.to(x.dtype)


class Block(nn.Module):
    def __init__(self, width, heads, kv_heads, mlp, eps=1e-6):
        super().__init__()
        assert width % heads == 0, "width debe ser divisible por heads"
        assert heads % kv_heads == 0, "heads debe ser divisible por kv_heads"
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = width // heads
        kv_width = kv_heads * self.head_dim

        self.ln1 = RMSNorm(width, eps=eps)
        self.ln2 = RMSNorm(width, eps=eps)

        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, kv_width, bias=False)
        self.v = nn.Linear(width, kv_width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=eps)
        self.k_norm = RMSNorm(self.head_dim, eps=eps)

        self.gate = nn.Linear(width, mlp, bias=False)
        self.up = nn.Linear(width, mlp, bias=False)
        self.down = nn.Linear(mlp, width, bias=False)

    def forward(self, x, cos, sin):
        b, t, c = x.shape
        h = self.ln1(x)
        q = self.q_norm(self.q(h).view(b, t, self.heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k(h).view(b, t, self.kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = rotate(q, cos, sin).to(v.dtype), rotate(k, cos, sin).to(v.dtype)

        if self.kv_heads != self.heads and _HAS_ENABLE_GQA:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            if self.kv_heads != self.heads:
                rep = self.heads // self.kv_heads
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        x = x + self.proj(a.transpose(1, 2).reshape(b, t, c))
        h = self.ln2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class ModernGPT(nn.Module):
    def __init__(self, vocab, layers, width, heads, kv_heads, mlp, context=1000, eps=1e-6):
        super().__init__()
        self.emb = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(
            Block(width, heads, kv_heads, mlp, eps=eps) for _ in range(layers)
        )
        self.ln = RMSNorm(width, eps=eps)
        cos, sin = rope_cache(context, width // heads, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith(("proj.weight", "down.weight")):
                nn.init.normal_(p, 0.0, 0.02 / (2 * layers) ** 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx):
        t = idx.shape[1]
        x = self.emb(idx)
        for block in self.blocks:
            x = block(x, self.cos[:t], self.sin[:t])
        return F.linear(self.ln(x), self.emb.weight)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def breakdown(model):
    out = {}
    for name, p in model.named_parameters():
        key = name.split(".")[0] if not name.startswith("blocks.") else "blocks." + name.split(".")[2]
        out[key] = out.get(key, 0) + p.numel()
    return out
