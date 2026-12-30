"""Telemetría ligera de dinámica discreta para entrenamiento ternario 1,58-bit.

Mide las métricas diagnósticas definidas en Hipótesis 1 sin introducir overhead apreciable:
  - `flip_rate_step`: tasa exacta de weight flips en un paso r_flip(t) (snapshot justo antes
    de `opt.step()` únicamente en los pasos de logging).
  - `flip_rate_window`: tasa neta de flips entre ventanas de logging consecutivas (25 pasos).
  - `deadzone_frac` (global / atención / MLP): fracción ρ_0 de pesos mapeados a 0.
  - `boundary_mass`: fracción μ_∂ de pesos congestionados cerca de ±0,5α (| |w|/α - 0,5 | < 0,05).
  - `pos_frac`, `neg_frac`: balance de signos {-1, +1}.
  - `alpha_mean`, `alpha_attn`, `alpha_mlp`: evolución de las escalas absmean α_ℓ.
  - `step_snr`: ratio promedio ||ΔW_ℓ||_F / (α_ℓ * sqrt(mn)) en el paso de logging.
  - `tequila_bias_rms`: norma RMS del sesgo dinámico de Tequila cuando está activo.
"""
from __future__ import annotations

import math

import torch

try:
    from .model import TernaryGPT, quantize_absmean_chunks
except ImportError:
    from model import TernaryGPT, quantize_absmean_chunks


class TernaryTelemetry:
    """Rastreador ligero de dinámica discreta por ventana y por paso."""

    def __init__(self, net: TernaryGPT, boundary_eps: float = 0.05):
        self.net = net
        self.boundary_eps = float(boundary_eps)
        self._window_codes: dict[str, torch.Tensor] = {}
        self._pre_step_codes: dict[str, torch.Tensor] | None = None
        self._pre_step_weights: dict[str, torch.Tensor] | None = None
        self._init_window_snapshot()

    @torch.no_grad()
    def _init_window_snapshot(self) -> None:
        self._window_codes.clear()
        for name, m in self.net.iter_ternary_modules():
            _, codes, _ = quantize_absmean_chunks(m.weight, scale_chunks=m.scale_chunks, eps=m.eps)
            self._window_codes[name] = codes.detach().cpu()

    @torch.no_grad()
    def capture_pre_step(self) -> None:
        """Llamar justo ANTES de `opt.step()` solo en pasos de logging."""
        pre_codes: dict[str, torch.Tensor] = {}
        pre_weights: dict[str, torch.Tensor] = {}
        for name, m in self.net.iter_ternary_modules():
            _, codes, _ = quantize_absmean_chunks(m.weight, scale_chunks=m.scale_chunks, eps=m.eps)
            pre_codes[name] = codes.detach().cpu().clone()
            pre_weights[name] = m.weight.detach().float().cpu().clone()
        self._pre_step_codes = pre_codes
        self._pre_step_weights = pre_weights

    @torch.no_grad()
    def compute_post_step(self) -> dict[str, float]:
        """Llamar justo DESPUÉS de `opt.step()` en pasos de logging."""
        total_elems = 0
        total_zero = 0
        total_pos = 0
        total_neg = 0
        total_boundary = 0

        attn_elems = 0
        attn_zero = 0
        mlp_elems = 0
        mlp_zero = 0

        flips_step = 0
        flips_window = 0

        alphas_all: list[float] = []
        alphas_attn: list[float] = []
        alphas_mlp: list[float] = []
        step_snrs: list[float] = []
        teq_sq_sum = 0.0
        teq_count = 0

        for name, m in self.net.iter_ternary_modules():
            w = m.weight.detach().float()
            _, codes, alpha = quantize_absmean_chunks(w, scale_chunks=m.scale_chunks, eps=m.eps)
            codes_cpu = codes.cpu()
            n_el = codes_cpu.numel()
            total_elems += n_el

            n_zero = int((codes_cpu == 0).sum().item())
            n_pos = int((codes_cpu == 1).sum().item())
            n_neg = int((codes_cpu == -1).sum().item())
            total_zero += n_zero
            total_pos += n_pos
            total_neg += n_neg

            is_attn = name.endswith((".qkv", ".proj"))
            if is_attn:
                attn_elems += n_el
                attn_zero += n_zero
            else:
                mlp_elems += n_el
                mlp_zero += n_zero

            # Masa de frontera cerca de ±0.5α: | |w|/α - 0.5 | < boundary_eps
            out_f, in_f = w.shape
            w_3d = w.view(m.scale_chunks, out_f // m.scale_chunks, in_f)
            ratio = w_3d.abs() / alpha
            n_bound = int(((ratio - 0.5).abs() < self.boundary_eps).sum().item())
            total_boundary += n_bound

            alpha_vals = alpha.view(-1).cpu().tolist()
            alphas_all.extend(alpha_vals)
            if is_attn:
                alphas_attn.extend(alpha_vals)
            else:
                alphas_mlp.extend(alpha_vals)

            # Flips de ventana (desde último log)
            prev_win = self._window_codes.get(name)
            if prev_win is not None:
                flips_window += int((codes_cpu != prev_win).sum().item())
            self._window_codes[name] = codes_cpu

            # Flips exactos de 1 paso y SNR de paso ||ΔW||_F / (α sqrt(mn))
            if self._pre_step_codes is not None and name in self._pre_step_codes:
                flips_step += int((codes_cpu != self._pre_step_codes[name]).sum().item())
            if self._pre_step_weights is not None and name in self._pre_step_weights:
                dw = w.cpu() - self._pre_step_weights[name]
                alpha_mean_layer = float(alpha.mean().item())
                denom = alpha_mean_layer * math.sqrt(n_el)
                if denom > 0.0:
                    step_snrs.append(float(dw.norm().item() / denom))

            # Sesgo dinámico de Tequila (si activo)
            if m.qapt_lambda > 0.0 and m.tequila_lambda > 0.0:
                dead_mask = (codes == 0).view_as(w).to(dtype=w.dtype)
                c_teq = (m.qapt_lambda * m.tequila_lambda) * (w * dead_mask).sum(dim=-1)
                teq_sq_sum += float(c_teq.square().sum().item())
                teq_count += c_teq.numel()

        self._pre_step_codes = None
        self._pre_step_weights = None

        if total_elems == 0:
            return {}

        return {
            "flip_rate_step": round(flips_step / total_elems, 6),
            "flip_rate_window": round(flips_window / total_elems, 6),
            "deadzone_frac": round(total_zero / total_elems, 5),
            "deadzone_attn": round(attn_zero / max(attn_elems, 1), 5),
            "deadzone_mlp": round(mlp_zero / max(mlp_elems, 1), 5),
            "pos_frac": round(total_pos / total_elems, 5),
            "neg_frac": round(total_neg / total_elems, 5),
            "boundary_mass": round(total_boundary / total_elems, 5),
            "alpha_mean": round(sum(alphas_all) / max(len(alphas_all), 1), 6),
            "alpha_attn": round(sum(alphas_attn) / max(len(alphas_attn), 1), 6),
            "alpha_mlp": round(sum(alphas_mlp) / max(len(alphas_mlp), 1), 6),
            "step_snr": round(sum(step_snrs) / max(len(step_snrs), 1), 6),
            "tequila_bias_rms": round(math.sqrt(teq_sq_sum / teq_count), 6) if teq_count > 0 else 0.0,
        }
