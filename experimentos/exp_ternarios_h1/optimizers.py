"""Optimizadores geométricos y de 2.º orden para Ternarios H1 (PyTorch puro).

Adapta la implementación verificada de `exp02_optimizadores/optimizers.py` para Hipótesis 1:
  - `AdamW` (referencia ternaria limpia T0, con opción de CWD o `wd=0` en cooldown).
  - `SOAP` (Vyas et al., arXiv:2409.11321): Full Two-Sided (`max_precond_dim=4096`) o
    One-Sided (`1024`), Split QKV (`3 × 768 × 768`), actualización QR cada 10 pasos y CWD.
  - `NorMuon` / `NorMuon++` / `MARS-NorMuon` (Polar Express T=5/6, normalización neuronal,
    Split QKV y CWD).
  - `HybridOptimizer`: añade `set_wd_multiplier(mult)` para aplicar `wd=0` en cooldown
    sin alterar `base_weight_decay` ni romper reanudación.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch.optim import Optimizer

NS_CLASSIC_5: tuple[tuple[float, float, float], ...] = (
    (3.4445, -4.7750, 2.0315),
) * 5

POLAR_EXPRESS_5: tuple[tuple[float, float, float], ...] = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def _apply_safety(
    raw: Sequence[tuple[float, float, float]], sf: float = 1.01
) -> tuple[tuple[float, float, float], ...]:
    out = []
    for i, (a, b, c) in enumerate(raw):
        if i < len(raw) - 1:
            out.append((a / sf, b / (sf ** 3), c / (sf ** 5)))
        else:
            out.append((a, b, c))
    return tuple(out)


POLAR_EXPRESS_6: tuple[tuple[float, float, float], ...] = _apply_safety(
    (
        (8.28721201814563, -23.595886519098837, 17.300387312530933),
        (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
        (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
        (3.3184196573706015, -2.488488024314874, 0.51004894012372),
        (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
        (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    ),
    sf=1.01,
)


def orthogonalize_polar(
    G: torch.Tensor,
    coeffs: Sequence[tuple[float, float, float]] = POLAR_EXPRESS_5,
    norm_safety: float = 1.02,
) -> torch.Tensor:
    compute_dtype = (
        torch.bfloat16
        if (G.is_cuda and torch.cuda.get_device_capability(G.device)[0] >= 8)
        else torch.float32
    )
    X = G.to(dtype=compute_dtype)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * norm_safety + 1e-7)
    for a, b, c in coeffs:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


def normuon_variance_reduction(
    O: torch.Tensor,
    v_buf: torch.Tensor,
    beta2: float,
    red_dim: int,
) -> torch.Tensor:
    v_mean = O.float().square().mean(dim=red_dim, keepdim=True)
    red_size = O.size(red_dim)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_size).sqrt()

    v_buf.lerp_(v_mean.to(dtype=v_buf.dtype), 1.0 - beta2)
    step_scale = v_buf.float().clamp_min(1e-10).rsqrt()

    v_norm_new = ((v_mean * red_size) * step_scale.square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_scale * (v_norm / v_norm_new.clamp_min(1e-10))
    return O.float() * final_scale


def apply_weight_decay(
    p: torch.Tensor,
    upd: torch.Tensor,
    lr: float,
    wd: float,
    cautious: bool,
) -> None:
    if wd == 0.0:
        return
    if cautious:
        mask = (upd * p) >= 0
        p.addcmul_(p, mask.to(p.dtype), value=-lr * wd)
    else:
        p.mul_(1.0 - lr * wd)


class NorMuon(Optimizer):
    """Familia Muon/NorMuon con Polar Express, Split QKV, CWD y MARS opcional."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        beta1: float = 0.95,
        beta2: float = 0.95,
        weight_decay: float = 0.01,
        nesterov: bool = True,
        ortho_mode: str = "polar5",
        use_normuon: bool = True,
        adaptive_red_dim: bool = True,
        scale_mode: str = "keller",
        cautious_wd: bool = True,
        mars_gamma: float = 0.0,
        mars_clip: float = 1.0,
    ):
        defaults = dict(
            lr=lr,
            base_lr=lr,
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
            base_weight_decay=weight_decay,
            nesterov=nesterov,
            ortho_mode=ortho_mode,
            use_normuon=use_normuon,
            adaptive_red_dim=adaptive_red_dim,
            scale_mode=scale_mode,
            cautious_wd=cautious_wd,
            mars_gamma=mars_gamma,
            mars_clip=mars_clip,
            split_chunks=1,
        )
        super().__init__(params, defaults)
        self.last_upd_ratio = 0.0

    @staticmethod
    def _ortho_spec(mode: str):
        if mode == "ns5":
            return NS_CLASSIC_5, 1.0
        if mode == "polar5":
            return POLAR_EXPRESS_5, 1.02
        if mode == "polar6":
            return POLAR_EXPRESS_6, 1.01
        raise ValueError(f"ortho_mode desconocido: {mode}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        upd_ratios = []
        for g in self.param_groups:
            lr = g["lr"]
            b1 = g["beta1"]
            b2 = g["beta2"]
            wd = g["weight_decay"]
            chunks = g["split_chunks"]
            coeffs, safety = self._ortho_spec(g["ortho_mode"])
            mars_gamma = g["mars_gamma"]
            mars_clip = g["mars_clip"]

            for p in g["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                st = self.state[p]
                if len(st) == 0:
                    st["m"] = torch.zeros_like(p)
                    if g["use_normuon"]:
                        m_eff, n_eff = p.size(0) // chunks, p.size(1)
                        red_dim = (-1 if m_eff >= n_eff else -2) if g["adaptive_red_dim"] else -1
                        v_shape = (chunks, m_eff, 1) if red_dim == -1 else (chunks, 1, n_eff)
                        st["v"] = torch.zeros(v_shape, device=p.device, dtype=torch.float32)
                        st["red_dim"] = red_dim
                    if mars_gamma > 0.0:
                        st["last_grad"] = grad.detach().clone()

                if mars_gamma > 0.0:
                    last_g = st["last_grad"]
                    coef = mars_gamma * b1 / max(1.0 - b1, 1e-4)
                    g_eff = grad + coef * (grad - last_g)
                    g_norm = g_eff.float().norm()
                    if g_norm > mars_clip:
                        g_eff = g_eff * (mars_clip / (g_norm + 1e-8))
                    last_g.copy_(grad)
                else:
                    g_eff = grad

                m_buf = st["m"]
                m_buf.lerp_(g_eff, 1.0 - b1)
                u = g_eff.lerp(m_buf, b1) if g["nesterov"] else m_buf

                u_3d = u.view(chunks, p.size(0) // chunks, p.size(1))
                O = orthogonalize_polar(u_3d, coeffs=coeffs, norm_safety=safety)

                if g["use_normuon"]:
                    O = normuon_variance_reduction(O, st["v"], b2, st["red_dim"])
                else:
                    O = O.float()

                m_eff, n_eff = O.size(-2), O.size(-1)
                mode = g["scale_mode"]
                if mode == "keller":
                    scale = max(1.0, m_eff / n_eff) ** 0.5
                elif mode == "moonlight":
                    scale = 0.2 * (max(m_eff, n_eff) ** 0.5)
                elif mode == "spectral":
                    scale = (m_eff / n_eff) ** 0.5
                else:
                    raise ValueError(f"scale_mode desconocido: {mode}")

                upd = (O * scale).view_as(p).to(dtype=p.dtype)

                p_norm = p.float().norm().item()
                if p_norm > 0.0:
                    upd_ratios.append(lr * upd.float().norm().item() / p_norm)

                apply_weight_decay(p, upd, lr, wd, g["cautious_wd"])
                p.add_(upd, alpha=-lr)

        self.last_upd_ratio = sum(upd_ratios) / len(upd_ratios) if upd_ratios else 0.0
        return loss


class SOAP(Optimizer):
    """SOAP en PyTorch puro (Vyas et al., ICLR 2025, arXiv:2409.11321)."""

    def __init__(
        self,
        params,
        lr: float = 2e-3,
        betas: tuple[float, float] = (0.95, 0.95),
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        precondition_frequency: int = 10,
        max_precond_dim: int = 4096,
        cautious_wd: bool = True,
    ):
        defaults = dict(
            lr=lr,
            base_lr=lr,
            betas=betas,
            shampoo_beta=shampoo_beta,
            eps=eps,
            weight_decay=weight_decay,
            base_weight_decay=weight_decay,
            precondition_frequency=precondition_frequency,
            max_precond_dim=max_precond_dim,
            cautious_wd=cautious_wd,
            split_chunks=1,
        )
        super().__init__(params, defaults)
        self.last_upd_ratio = 0.0

    @staticmethod
    def _project(x: torch.Tensor, q_l: torch.Tensor | None, q_r: torch.Tensor | None) -> torch.Tensor:
        if q_l is not None:
            x = q_l.mT @ x
        if q_r is not None:
            x = x @ q_r
        return x

    @staticmethod
    def _project_back(x: torch.Tensor, q_l: torch.Tensor | None, q_r: torch.Tensor | None) -> torch.Tensor:
        if q_l is not None:
            x = q_l @ x
        if q_r is not None:
            x = x @ q_r.mT
        return x

    @staticmethod
    def _init_eigenbasis(mat: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(mat.size(-1), device=mat.device, dtype=torch.float32)
        sym = 0.5 * (mat + mat.mT) + 1e-30 * eye
        _, q = torch.linalg.eigh(sym)
        return q.flip(-1).contiguous()

    @staticmethod
    def _update_eigenbasis_qr(
        mat: torch.Tensor,
        q_prev: torch.Tensor,
        exp_avg_sq: torch.Tensor,
        dim_axis: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sym = 0.5 * (mat + mat.mT)
        rayleigh = (q_prev * (sym @ q_prev)).sum(dim=-2)
        order = torch.argsort(rayleigh, dim=-1, descending=True)

        idx_q = order.unsqueeze(-2).expand_as(q_prev)
        q_sorted = torch.gather(q_prev, -1, idx_q)
        if dim_axis == -2:
            idx_v = order.unsqueeze(-1).expand_as(exp_avg_sq)
            exp_avg_sq = torch.gather(exp_avg_sq, -2, idx_v)
        else:
            idx_v = order.unsqueeze(-2).expand_as(exp_avg_sq)
            exp_avg_sq = torch.gather(exp_avg_sq, -1, idx_v)

        y = sym @ q_sorted
        q_new, r = torch.linalg.qr(y)
        signs = torch.where(torch.diagonal(r, dim1=-2, dim2=-1) < 0, -1.0, 1.0)
        q_new = q_new * signs.unsqueeze(-2)
        return q_new.contiguous(), exp_avg_sq.contiguous()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        upd_ratios = []
        for g in self.param_groups:
            lr = g["lr"]
            b1, b2 = g["betas"]
            b_sh = g["shampoo_beta"]
            eps = g["eps"]
            wd = g["weight_decay"]
            freq = g["precondition_frequency"]
            max_dim = g["max_precond_dim"]
            chunks = g["split_chunks"]

            for p in g["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                m_eff, n_eff = p.size(0) // chunks, p.size(1)
                g_3d = grad.view(chunks, m_eff, n_eff)

                st = self.state[p]
                if len(st) == 0:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(g_3d, dtype=torch.float32)
                    st["exp_avg_sq"] = torch.zeros_like(g_3d, dtype=torch.float32)
                    use_l = m_eff <= max_dim
                    use_r = n_eff <= max_dim
                    st["use_l"] = use_l
                    st["use_r"] = use_r
                    st["L"] = torch.zeros((chunks, m_eff, m_eff), device=p.device, dtype=torch.float32) if use_l else None
                    st["R"] = torch.zeros((chunks, n_eff, n_eff), device=p.device, dtype=torch.float32) if use_r else None
                    st["Q_L"] = None
                    st["Q_R"] = None

                st["step"] += 1
                step_t = st["step"]

                if st["use_l"]:
                    gg_l = g_3d @ g_3d.mT
                    if step_t == 1:
                        st["L"].copy_(gg_l)
                    else:
                        st["L"].lerp_(gg_l, 1.0 - b_sh)
                if st["use_r"]:
                    gg_r = g_3d.mT @ g_3d
                    if step_t == 1:
                        st["R"].copy_(gg_r)
                    else:
                        st["R"].lerp_(gg_r, 1.0 - b_sh)

                if step_t == 1:
                    if st["use_l"]:
                        st["Q_L"] = self._init_eigenbasis(st["L"])
                    if st["use_r"]:
                        st["Q_R"] = self._init_eigenbasis(st["R"])
                elif step_t % freq == 0:
                    if st["use_l"]:
                        st["Q_L"], st["exp_avg_sq"] = self._update_eigenbasis_qr(
                            st["L"], st["Q_L"], st["exp_avg_sq"], dim_axis=-2
                        )
                    if st["use_r"]:
                        st["Q_R"], st["exp_avg_sq"] = self._update_eigenbasis_qr(
                            st["R"], st["Q_R"], st["exp_avg_sq"], dim_axis=-1
                        )

                q_l, q_r = st["Q_L"], st["Q_R"]

                st["exp_avg"].lerp_(g_3d, 1.0 - b1)
                g_rot = self._project(g_3d, q_l, q_r)
                st["exp_avg_sq"].lerp_(g_rot.square(), 1.0 - b2)

                m_rot = self._project(st["exp_avg"], q_l, q_r)
                bc1 = 1.0 - b1 ** step_t
                bc2 = 1.0 - b2 ** step_t
                u_rot = (m_rot / bc1) / ((st["exp_avg_sq"] / bc2).sqrt() + eps)

                upd = self._project_back(u_rot, q_l, q_r).view_as(p).to(dtype=p.dtype)

                p_norm = p.float().norm().item()
                if p_norm > 0.0:
                    upd_ratios.append(lr * upd.float().norm().item() / p_norm)

                apply_weight_decay(p, upd, lr, wd, g["cautious_wd"])
                p.add_(upd, alpha=-lr)

        self.last_upd_ratio = sum(upd_ratios) / len(upd_ratios) if upd_ratios else 0.0
        return loss


class HybridOptimizer:
    """Combina optimizador 2D (SOAP / NorMuon) con AdamW auxiliar (emb + 1D)."""

    def __init__(self, opt_2d: Optimizer | None, opt_aux: Optimizer):
        self.opt_2d = opt_2d
        self.opt_aux = opt_aux

    @property
    def param_groups(self) -> list[dict]:
        groups = []
        if self.opt_2d is not None:
            groups.extend(self.opt_2d.param_groups)
        groups.extend(self.opt_aux.param_groups)
        return groups

    @property
    def params_2d(self) -> list[torch.nn.Parameter]:
        if self.opt_2d is not None:
            return [p for g in self.opt_2d.param_groups for p in g["params"]]
        # En AdamW puro el primer grupo son las 48 matrices ocultas 2D
        return list(self.opt_aux.param_groups[0]["params"])

    @property
    def params_aux(self) -> list[torch.nn.Parameter]:
        if self.opt_2d is not None:
            return [p for g in self.opt_aux.param_groups for p in g["params"]]
        return [p for g in self.opt_aux.param_groups[1:] for p in g["params"]]

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.opt_2d is not None:
            self.opt_2d.zero_grad(set_to_none=set_to_none)
        self.opt_aux.zero_grad(set_to_none=set_to_none)

    def set_lr_multiplier(self, mult: float) -> None:
        for g in self.param_groups:
            g["lr"] = g["base_lr"] * mult

    def set_wd_multiplier(self, mult: float, *, only_2d: bool = True) -> None:
        """Escala weight_decay sobre `base_weight_decay` (p.ej. `mult=0.0` en cooldown)."""
        if only_2d:
            target_groups = (
                self.opt_2d.param_groups
                if self.opt_2d is not None
                else self.opt_aux.param_groups[:1]
            )
        else:
            target_groups = self.param_groups
        for g in target_groups:
            if "base_weight_decay" in g:
                g["weight_decay"] = g["base_weight_decay"] * mult

    def set_momentum_2d(self, beta1: float) -> None:
        if self.opt_2d is None:
            return
        for g in self.opt_2d.param_groups:
            if "beta1" in g:
                g["beta1"] = beta1

    def step(self) -> None:
        if self.opt_2d is not None:
            self.opt_2d.step()
        self.opt_aux.step()

    @property
    def last_upd_ratio_2d(self) -> float:
        if self.opt_2d is None:
            return 0.0
        return float(getattr(self.opt_2d, "last_upd_ratio", 0.0))

    def state_dict(self) -> dict:
        return {
            "opt_2d": self.opt_2d.state_dict() if self.opt_2d is not None else None,
            "opt_aux": self.opt_aux.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        if self.opt_2d is not None and state["opt_2d"] is not None:
            self.opt_2d.load_state_dict(state["opt_2d"])
        self.opt_aux.load_state_dict(state["opt_aux"])


def partition_params(net: torch.nn.Module) -> dict[str, list[torch.nn.Parameter]]:
    """Separa los parámetros en `qkv`, `hidden_2d`, `emb` y `one_d`."""
    buckets: dict[str, list[torch.nn.Parameter]] = {
        "qkv": [],
        "hidden_2d": [],
        "emb": [],
        "one_d": [],
    }
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if name == "emb.weight":
            buckets["emb"].append(p)
        elif p.ndim < 2:
            buckets["one_d"].append(p)
        elif name.endswith("qkv.weight"):
            buckets["qkv"].append(p)
        else:
            buckets["hidden_2d"].append(p)
    return buckets


OPTIMIZER_PRESETS: dict[str, dict] = {
    "adamw": {
        "lr_2d": 1.5e-3,  # punto medio ternario; micro-barrido en {6e-4, 1.5e-3, 3e-3}
        "lr_emb": 6e-4,
        "lr_1d": 6e-4,
        "wd_2d": 0.1,
        "wd_emb": 0.1,
        "betas_aux": (0.9, 0.95),
    },
    "soap": {
        "lr_2d": 2.0e-3,
        "lr_emb": 1.5e-3,
        "lr_1d": 1.0e-3,
        "wd_2d": 0.1,
        "wd_emb": 0.0,
        "betas_aux": (0.8, 0.95),
        "betas_soap": (0.95, 0.95),
        "shampoo_beta": 0.95,
        "precondition_frequency": 10,
        "max_precond_dim": 4096,  # SOAP Full (ganador 1,0918 en denso)
        "split_qkv": True,
        "cautious_wd": True,
    },
    "normuon_plus": {
        "lr_2d": 0.02,
        "lr_emb": 1.5e-3,
        "lr_1d": 1.0e-3,
        "wd_2d": 0.01,
        "wd_emb": 0.0,
        "betas_aux": (0.8, 0.95),
        "ortho_mode": "polar5",
        "use_normuon": True,
        "adaptive_red_dim": True,
        "split_qkv": True,
        "cautious_wd": True,
        "scale_mode": "keller",
    },
    "mars_normuon": {
        "lr_2d": 0.02,
        "lr_emb": 1.5e-3,
        "lr_1d": 1.0e-3,
        "wd_2d": 0.01,
        "wd_emb": 0.0,
        "betas_aux": (0.8, 0.95),
        "ortho_mode": "polar5",
        "use_normuon": True,
        "adaptive_red_dim": True,
        "split_qkv": True,
        "cautious_wd": True,
        "scale_mode": "keller",
        "mars_gamma": 0.025,
    },
    "muon": {
        "lr_2d": 0.02,
        "lr_emb": 6e-4,
        "lr_1d": 6e-4,
        "wd_2d": 0.01,
        "wd_emb": 0.0,
        "betas_aux": (0.9, 0.95),
        "ortho_mode": "ns5",
        "use_normuon": False,
        "split_qkv": True,
        "cautious_wd": False,
        "scale_mode": "keller",
    },
}


def build_optimizer(
    net: torch.nn.Module,
    name: str,
    *,
    lr_2d: float | None = None,
    lr_emb: float | None = None,
    lr_1d: float | None = None,
    wd_2d: float | None = None,
    wd_emb: float | None = None,
    cautious_wd: bool | None = None,
    split_qkv: bool | None = None,
    ortho_mode: str | None = None,
    mars_gamma: float | None = None,
    soap_max_dim: int | None = None,
    soap_freq: int | None = None,
) -> tuple[HybridOptimizer, dict]:
    if name not in OPTIMIZER_PRESETS:
        raise ValueError(f"Optimizador no soportado: {name}. Opciones: {sorted(OPTIMIZER_PRESETS)}")

    cfg = dict(OPTIMIZER_PRESETS[name])
    if lr_2d is not None:
        cfg["lr_2d"] = lr_2d
    if lr_emb is not None:
        cfg["lr_emb"] = lr_emb
    if lr_1d is not None:
        cfg["lr_1d"] = lr_1d
    if wd_2d is not None:
        cfg["wd_2d"] = wd_2d
    if wd_emb is not None:
        cfg["wd_emb"] = wd_emb
    if cautious_wd is not None:
        cfg["cautious_wd"] = cautious_wd
    if split_qkv is not None:
        cfg["split_qkv"] = split_qkv
    if ortho_mode is not None:
        cfg["ortho_mode"] = ortho_mode
    if mars_gamma is not None:
        cfg["mars_gamma"] = mars_gamma
    if soap_max_dim is not None:
        cfg["max_precond_dim"] = soap_max_dim
    if soap_freq is not None:
        cfg["precondition_frequency"] = soap_freq

    buckets = partition_params(net)
    use_fused = any(p.is_cuda for p in net.parameters())

    if name == "adamw":
        adam_groups = [
            {
                "params": buckets["qkv"] + buckets["hidden_2d"],
                "lr": cfg["lr_2d"],
                "base_lr": cfg["lr_2d"],
                "weight_decay": cfg["wd_2d"],
                "base_weight_decay": cfg["wd_2d"],
            },
            {
                "params": buckets["emb"],
                "lr": cfg["lr_emb"],
                "base_lr": cfg["lr_emb"],
                "weight_decay": cfg["wd_emb"],
                "base_weight_decay": cfg["wd_emb"],
            },
            {
                "params": buckets["one_d"],
                "lr": cfg["lr_1d"],
                "base_lr": cfg["lr_1d"],
                "weight_decay": 0.0,
                "base_weight_decay": 0.0,
            },
        ]
        opt_aux = torch.optim.AdamW(adam_groups, betas=cfg["betas_aux"], fused=use_fused)
        return HybridOptimizer(None, opt_aux), cfg

    aux_groups = [
        {
            "params": buckets["emb"],
            "lr": cfg["lr_emb"],
            "base_lr": cfg["lr_emb"],
            "weight_decay": cfg["wd_emb"],
            "base_weight_decay": cfg["wd_emb"],
        },
        {
            "params": buckets["one_d"],
            "lr": cfg["lr_1d"],
            "base_lr": cfg["lr_1d"],
            "weight_decay": 0.0,
            "base_weight_decay": 0.0,
        },
    ]
    opt_aux = torch.optim.AdamW(aux_groups, betas=cfg["betas_aux"], fused=use_fused)

    qkv_chunks = 3 if cfg.get("split_qkv", True) else 1
    groups_2d = [
        {"params": buckets["qkv"], "split_chunks": qkv_chunks},
        {"params": buckets["hidden_2d"], "split_chunks": 1},
    ]

    if name in ("muon", "normuon_plus", "mars_normuon"):
        opt_2d: Optimizer = NorMuon(
            groups_2d,
            lr=cfg["lr_2d"],
            beta1=0.95,
            beta2=0.95,
            weight_decay=cfg["wd_2d"],
            nesterov=True,
            ortho_mode=cfg["ortho_mode"],
            use_normuon=cfg["use_normuon"],
            adaptive_red_dim=cfg.get("adaptive_red_dim", True),
            scale_mode=cfg["scale_mode"],
            cautious_wd=cfg["cautious_wd"],
            mars_gamma=cfg.get("mars_gamma", 0.0),
        )
    elif name == "soap":
        opt_2d = SOAP(
            groups_2d,
            lr=cfg["lr_2d"],
            betas=cfg["betas_soap"],
            shampoo_beta=cfg["shampoo_beta"],
            weight_decay=cfg["wd_2d"],
            precondition_frequency=cfg["precondition_frequency"],
            max_precond_dim=cfg["max_precond_dim"],
            cautious_wd=cfg["cautious_wd"],
        )
    else:
        raise ValueError(name)

    return HybridOptimizer(opt_2d, opt_aux), cfg
