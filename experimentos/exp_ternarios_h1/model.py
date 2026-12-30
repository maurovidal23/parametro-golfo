"""GPT causal ternario 1,58-bit para Hipótesis 1 (SOAP/Muon + Continual QAPT + Tequila).

Mantiene exactamente la geometría del baseline oficial (`baseline/model.py`: 12 capas,
d=768, 12 cabezas, MLP=3072, Pre-LayerNorm, RoPE θ=10.000, GELU, embeddings compartidos,
97.638.912 parámetros) y ternariza únicamente las 48 matrices ocultas (`qkv`, `proj`,
`up`, `down`) con escalas absmean separadas por proyección (`Q, K, V, O, Up, Down`),
activaciones en BF16, Continual QAPT opcional y mecanismo Tequila plegable a coste 0 en
`GPTNeoXForCausalLM`.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def rope_cache(length: int, head_dim: int, device: torch.device | str, base: float = 10000.0):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


def quantize_absmean_chunks(
    weight: torch.Tensor,
    scale_chunks: int = 1,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cuantización ternaria absmean (BitNet b1.58) con escalas separadas por bloque de filas.

    Para `qkv` (`scale_chunks=3`), calcula α_Q, α_K y α_V de forma independiente.
    Para `proj`, `up`, `down` (`scale_chunks=1`), calcula una escala α por matriz.

    Devuelve:
      - `w_q`: pesos cuantizados en `{-α_c, 0, +α_c}` con la forma y dtype de `weight`.
      - `codes`: enteros en `{-1, 0, +1}` (dtype `torch.int8`) con forma `(chunks, m_c, n)`.
      - `alpha`: escalas por chunk (dtype `torch.float32`) con forma `(chunks, 1, 1)`.
    """
    out_features, in_features = weight.shape
    if out_features % scale_chunks != 0:
        raise ValueError(f"out_features={out_features} no es divisible por scale_chunks={scale_chunks}")

    w_3d = weight.detach().float().view(scale_chunks, out_features // scale_chunks, in_features)
    alpha = w_3d.abs().mean(dim=(-2, -1), keepdim=True).clamp_min(eps)
    codes_f = (w_3d / alpha).round().clamp(-1.0, 1.0)
    w_q = (codes_f * alpha).view_as(weight).to(dtype=weight.dtype)
    codes = codes_f.to(dtype=torch.int8)
    return w_q, codes, alpha


class TernaryLinear(nn.Linear):
    """Capa lineal con cuantización ternaria 1,58-bit, STE, Continual QAPT y Tequila.

    Hereda de `nn.Linear` para conservar los nombres exactos de parámetros del baseline
    (`weight`, `bias`) y compatibilidad directa con `partition_params` y `save_hf`.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        scale_chunks: int = 1,
        qapt_lambda: float = 1.0,
        tequila_lambda: float = 0.0,
        eps: float = 1e-6,
    ):
        super().__init__(in_features, out_features, bias=bias)
        self.scale_chunks = int(scale_chunks)
        self._qapt_active = float(qapt_lambda) > 0.0
        self.register_buffer(
            "_qapt_lambda_buf",
            torch.tensor(float(qapt_lambda), dtype=torch.float32),
            persistent=False,
        )
        self.tequila_lambda = float(tequila_lambda)
        self.eps = float(eps)

    @property
    def qapt_lambda(self) -> float:
        return float(self._qapt_lambda_buf.item())

    @qapt_lambda.setter
    def qapt_lambda(self, value: float) -> None:
        val = float(value)
        self._qapt_active = val > 0.0
        self._qapt_lambda_buf.fill_(val)

    def effective_weight_and_bias(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Calcula `(W_eff, b_eff)` diferenciables para forward con STE + QAPT + Tequila.

        Usa un buffer escalar `_qapt_lambda_buf` para que la rampa de Continual QAPT no
        dispare recompilaciones de `torch.compile` (a lo sumo 1 transición al activar).
        """
        if not self._qapt_active:
            return self.weight, self.bias

        w = self.weight
        w_q, codes, _ = quantize_absmean_chunks(w, scale_chunks=self.scale_chunks, eps=self.eps)
        lam_q = self._qapt_lambda_buf.to(dtype=w.dtype)

        # STE exacto para combinación convexa (1 - λ) W + λ W_q:
        # En forward vale (1 - λ) W + λ W_q; en backward dW_eff/dW = 1.
        w_eff = w + (lam_q * (w_q - w)).detach()

        b_eff = self.bias
        lam_teq = self.tequila_lambda
        if lam_teq > 0.0:
            dead_mask = (codes == 0).view_as(w).to(dtype=w.dtype)
            # W no está detached aquí: los pesos en zona muerta reciben gradiente exacto
            # λ_qapt * λ_teq * dL/dY_j además del término STE.
            c_teq = (lam_q * lam_teq) * (w * dead_mask).sum(dim=-1)
            b_eff = c_teq if b_eff is None else (b_eff + c_teq)

        return w_eff, b_eff

    @torch.no_grad()
    def export_quantized_weight_and_bias(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Devuelve `(W_export, b_export)` exactos para inferencia / exportación a HF.

        Cuando `qapt_lambda == 1.0`, devuelve `W_q` directamente (sin error de cancelación
        `w + (w_q - w)` en coma flotante), garantizando estrictamente valores en
        `{-α_c, 0, +α_c}` por chunk y `b_export` con Tequila plegado a coste 0.
        """
        if not self._qapt_active:
            return (
                self.weight.detach().clone(),
                self.bias.detach().clone() if self.bias is not None else None,
            )

        w = self.weight.detach()
        w_q, codes, _ = quantize_absmean_chunks(w, scale_chunks=self.scale_chunks, eps=self.eps)
        lam_q = float(self._qapt_lambda_buf.item())
        if lam_q >= 1.0 - 1e-6:
            w_exp = w_q.clone()
        else:
            w_exp = ((1.0 - lam_q) * w + lam_q * w_q).clone()

        b_exp = self.bias.detach().clone() if self.bias is not None else None
        if self.tequila_lambda > 0.0:
            dead_mask = (codes == 0).view_as(w).to(dtype=w.dtype)
            c_teq = (lam_q * self.tequila_lambda) * (w * dead_mask).sum(dim=-1)
            b_exp = c_teq.clone() if b_exp is None else (b_exp + c_teq)

        return w_exp, b_exp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff, b_eff = self.effective_weight_and_bias()
        return F.linear(x, w_eff, b_eff)


class Block(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        mlp: int,
        *,
        ternary: bool = True,
        split_qkv_scale: bool = True,
        qapt_lambda: float = 1.0,
        tequila_lambda: float = 0.0,
    ):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(width), nn.LayerNorm(width)
        if ternary:
            qkv_chunks = 3 if split_qkv_scale else 1
            self.qkv = TernaryLinear(
                width, 3 * width, scale_chunks=qkv_chunks,
                qapt_lambda=qapt_lambda, tequila_lambda=tequila_lambda,
            )
            self.proj = TernaryLinear(
                width, width, scale_chunks=1,
                qapt_lambda=qapt_lambda, tequila_lambda=tequila_lambda,
            )
            self.up = TernaryLinear(
                width, mlp, scale_chunks=1,
                qapt_lambda=qapt_lambda, tequila_lambda=tequila_lambda,
            )
            self.down = TernaryLinear(
                mlp, width, scale_chunks=1,
                qapt_lambda=qapt_lambda, tequila_lambda=tequila_lambda,
            )
        else:
            self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
            self.up, self.down = nn.Linear(width, mlp), nn.Linear(mlp, width)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = (
            y.view(b, t, self.heads, c // self.heads).transpose(1, 2)
            for y in self.qkv(self.ln1(x)).chunk(3, -1)
        )
        q, k = rotate(q, cos, sin).to(v.dtype), rotate(k, cos, sin).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, c))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class TernaryGPT(nn.Module):
    def __init__(
        self,
        vocab: int,
        layers: int,
        width: int,
        heads: int,
        mlp: int,
        context: int = 1000,
        *,
        ternary: bool = True,
        split_qkv_scale: bool = True,
        qapt_lambda: float = 1.0,
        tequila_lambda: float = 0.0,
    ):
        super().__init__()
        self.ternary = ternary
        self.split_qkv_scale = split_qkv_scale
        self.emb = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(
            Block(
                width,
                heads,
                mlp,
                ternary=ternary,
                split_qkv_scale=split_qkv_scale,
                qapt_lambda=qapt_lambda,
                tequila_lambda=tequila_lambda,
            )
            for _ in range(layers)
        )
        self.ln = nn.LayerNorm(width)
        cos, sin = rope_cache(context, width // heads, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith(("proj.weight", "down.weight")):
                nn.init.normal_(p, 0.0, 0.02 / (2 * layers) ** 0.5)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        t = idx.shape[1]
        x = self.emb(idx)
        for block in self.blocks:
            x = block(x, self.cos[:t], self.sin[:t])
        return F.linear(self.ln(x), self.emb.weight)

    def iter_ternary_modules(self):
        for name, m in self.named_modules():
            if isinstance(m, TernaryLinear):
                yield name, m

    def set_qapt_lambda(self, value: float) -> None:
        val = float(value)
        for _, m in self.iter_ternary_modules():
            m.qapt_lambda = val

    def set_tequila_lambda(self, value: float) -> None:
        val = float(value)
        for _, m in self.iter_ternary_modules():
            m.tequila_lambda = val

    @torch.no_grad()
    def export_state_dict_for_hf(self) -> dict[str, torch.Tensor]:
        """Devuelve un state_dict listo para `to_hf_model` con pesos cuantizados reales y Tequila plegado."""
        sd = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
        for name, m in self.iter_ternary_modules():
            w_exp, b_exp = m.export_quantized_weight_and_bias()
            sd[f"{name}.weight"] = w_exp.cpu()
            if b_exp is not None:
                sd[f"{name}.bias"] = b_exp.cpu()
        return sd


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def ternary_param_count(model: nn.Module) -> int:
    return sum(m.weight.numel() for _, m in model.named_modules() if isinstance(m, TernaryLinear))
