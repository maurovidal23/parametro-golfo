"""Regularización auxiliar y diagnósticos geométricos 100 % compatibles con `baseline/model.py`.

Ninguna función aquí añade parámetros ni altera la exportación `GPTNeoXForCausalLM`:
  - `compute_z_loss`: Z-loss de PaLM/Chameleon sobre `logits.float()`.
  - `QKClipController`: monitor de `max_attn_logit` y QK-Clip (Kimi K2, arXiv:2507.20534)
    mediante `register_forward_hook` sobre `block.qkv` con compuerta rápida Cauchy–Schwarz
    invariante a RoPE, reescalando tanto `qkv.weight` como `qkv.bias` por cabeza.
  - `LAWAWindow`: promediado ligero de últimos snapshots en RAM de CPU (0 FLOPs extra).
"""
from __future__ import annotations

from collections import deque

import torch
import torch.distributed as dist


def compute_z_loss(logits_f32: torch.Tensor, coeff: float) -> torch.Tensor:
    """Z-loss sobre logits planos `[N, V]` en FP32: `coeff * mean(logsumexp(z)^2)`."""
    if coeff <= 0.0:
        return logits_f32.new_zeros(())
    lse = torch.logsumexp(logits_f32, dim=-1)
    return coeff * lse.square().mean()


class QKClipController:
    """Monitor de logits de atención y QK-Clip (arXiv:2507.20534) sin tocar `baseline/model.py`.

    Usa la invarianza ortogonal de RoPE (`‖RoPE(q)‖₂ = ‖q‖₂`):
      S_max^(h) <= (max‖q_h‖₂ * max‖k_h‖₂) / sqrt(d_h)
    Solo se ejecuta cuando `enabled=True` (p. ej. en el último microbatch o cada K pasos)
    para evitar *graph breaks* con `torch.compile`.
    """

    def __init__(self, net: torch.nn.Module, tau: float = 100.0, alpha: float = 0.5, clip_weights: bool = False):
        self.net = net
        self.tau = tau
        self.alpha = alpha
        self.clip_weights = clip_weights
        self.heads = net.blocks[0].heads
        self.head_dim = net.blocks[0].qkv.in_features // self.heads
        self.scale = self.head_dim ** -0.5
        self.layer_max: list[torch.Tensor | None] = [None] * len(net.blocks)
        self.active = False
        self._handles = []

    def attach(self) -> None:
        if not self._handles:
            for idx, blk in enumerate(self.net.blocks):
                self._handles.append(blk.qkv.register_forward_hook(self._make_hook(idx)))

    @torch.no_grad()
    def probe_and_clip(self, x: torch.Tensor, world_size: int = 1) -> tuple[float, int]:
        """Ejecuta una sonda sin gradiente fuera de `torch.compile` (0 graph breaks)."""
        self.reset_step()
        self.attach()
        self.active = True
        try:
            if x.is_cuda:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    self.net(x)
            else:
                self.net(x)
        finally:
            self.active = False
            self.remove()
        return self.finalize_and_clip(world_size=world_size)

    def _make_hook(self, layer_idx: int):
        def _hook(_mod, _inp, out):
            if not self.active:
                return
            with torch.no_grad():
                b, t, three_c = out.shape
                c = three_c // 3
                q, k, _ = out.detach().float().chunk(3, dim=-1)
                q = q.view(b, t, self.heads, self.head_dim)
                k = k.view(b, t, self.heads, self.head_dim)
                # Compuerta rápida Cauchy–Schwarz invariante a RoPE: O(B·T·d_h)
                q_max = q.norm(dim=-1).amax(dim=(0, 1))  # (H,)
                k_max = k.norm(dim=-1).amax(dim=(0, 1))  # (H,)
                cs_bound = q_max * k_max * self.scale  # (H,)

                prev = self.layer_max[layer_idx]
                self.layer_max[layer_idx] = cs_bound if prev is None else torch.maximum(prev, cs_bound)
        return _hook

    def reset_step(self) -> None:
        self.layer_max = [None] * len(self.layer_max)

    @torch.no_grad()
    def finalize_and_clip(self, world_size: int = 1) -> tuple[float, int]:
        """Sincroniza el máximo entre GPUs y aplica QK-Clip por cabeza si `clip_weights=True`.

        Devuelve `(max_bound_global, num_cabezas_recortadas)`.
        """
        global_max = 0.0
        clipped_heads = 0
        for idx, vec in enumerate(self.layer_max):
            if vec is None:
                continue
            if world_size > 1:
                dist.all_reduce(vec, op=dist.ReduceOp.MAX)
            layer_peak = vec.max().item()
            if layer_peak > global_max:
                global_max = layer_peak

            if self.clip_weights and layer_peak > self.tau:
                blk = self.net.blocks[idx]
                w = blk.qkv.weight  # (3*C, C)
                b = blk.qkv.bias    # (3*C,)
                c = w.size(1)
                for h in range(self.heads):
                    s_h = vec[h].item()
                    if s_h > self.tau:
                        gamma = self.tau / s_h
                        g_q = gamma ** self.alpha
                        g_k = gamma ** (1.0 - self.alpha)
                        q0, q1 = h * self.head_dim, (h + 1) * self.head_dim
                        k0, k1 = c + q0, c + q1
                        w[q0:q1].mul_(g_q)
                        w[k0:k1].mul_(g_k)
                        if b is not None:
                            b[q0:q1].mul_(g_q)
                            b[k0:k1].mul_(g_k)
                        clipped_heads += 1
        self.reset_step()
        return global_max, clipped_heads

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


class LAWAWindow:
    """Ventana deslizante de snapshots en RAM de CPU (Latest Weight Averaging, 0 FLOPs extra)."""

    def __init__(self, max_snapshots: int = 8):
        self.max_snapshots = max_snapshots
        self.snapshots: deque[dict[str, torch.Tensor]] = deque(maxlen=max_snapshots)

    @torch.no_grad()
    def record(self, net: torch.nn.Module) -> None:
        snap = {k: v.detach().to("cpu", dtype=torch.float32).clone() for k, v in net.state_dict().items()}
        self.snapshots.append(snap)

    @torch.no_grad()
    def averaged_state_dict(self) -> dict[str, torch.Tensor]:
        if not self.snapshots:
            raise RuntimeError("LAWAWindow no tiene snapshots registrados")
        keys = list(self.snapshots[0].keys())
        n = len(self.snapshots)
        avg = {}
        for k in keys:
            acc = sum(s[k] for s in self.snapshots)
            avg[k] = acc / n
        return avg
