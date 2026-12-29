"""Optimizadores geométricos para EXP-02 en PyTorch puro (sin dependencias externas).

Implementa de forma didáctica y fiel a fuentes primarias las 3 geometrías principales
sobre las matrices 2D ocultas de `baseline/model.py` (`qkv`, `proj`, `up`, `down`),
manteniendo AdamW en embeddings compartidos (`emb.weight`) y parámetros 1D (`ln*`, `*.bias`):

1. Descomposición Polar (familia Muon):
   - `NorMuon`: Newton–Schulz clásico o Polar Express (Remez minimax en BF16) +
     normalización neuronal post-ortogonalización con preservación de norma Frobenius +
     Split QKV opcional (`3 × 768 × 768`) + Cautious Weight Decay + MARS-approx opcional.
2. Cambio de Base Espectral (2.º orden):
   - `SOAP` (Vyas et al., arXiv:2409.11321): factores de Kronecker L, R + actualización
     de eigenbase por iteración de subespacio QR + AdamW en la base rotada.
3. Grupo de Lie Triangular (2.º orden sin autovectores):
   - `PSGDKron` (Xi-Lin Li, arXiv:1809.10232 / 2402.11858): precondicionadores de
     Kronecker triangulares/diagonales actualizados multiplicativamente en el álgebra
     de Lie para minimizar el criterio de blanqueamiento E[tr(P G G^T + P^{-1})].
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
from torch.optim import Optimizer

# =============================================================================
# 1. POLINOMIOS DE ORTOGONALIZACIÓN (Newton–Schulz vs Polar Express)
# =============================================================================

# Newton–Schulz clásico de Keller Jordan (5 iteraciones del mismo polinomio quíntico)
NS_CLASSIC_5: tuple[tuple[float, float, float], ...] = (
    (3.4445, -4.7750, 2.0315),
) * 5

# Polar Express T=5 preajustado para BF16 (modded-nanogpt / Amsel et al., arXiv:2505.16932)
POLAR_EXPRESS_5: tuple[tuple[float, float, float], ...] = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)

# Polar Express T=6 del paper con safety_factor=1.01 aplicado a los 5 primeros pasos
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
    """Aproxima el factor polar U V^T de una matriz 2D o batch 3D `(B, m, n)`.

    En GPU opera en BF16 (Tensor Cores); en CPU opera en FP32 para tests exactos y rápidos.
    Siempre transpone si `m > n` para que `A = X @ X^T` tenga tamaño `min(m, n) × min(m, n)`.
    """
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
    """Normalización neuronal post-ortogonalización (NorMuon) con preservación exacta de ‖O‖_F."""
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
    """Aplica weight decay desacoplado estándar o Cautious Weight Decay (arXiv:2510.12402)."""
    if wd == 0.0:
        return
    if cautious:
        mask = (upd * p) >= 0
        p.addcmul_(p, mask.to(p.dtype), value=-lr * wd)
    else:
        p.mul_(1.0 - lr * wd)


# =============================================================================
# 2. GEOMETRÍA 1: NorMuon / NorMuon++ / MARS-NorMuon
# =============================================================================

class NorMuon(Optimizer):
    """Familia Muon/NorMuon con ortogonalización polar, Split QKV, CWD y MARS opcional.

    Parámetros clave:
      - `ortho_mode`: 'ns5' (Newton–Schulz clásico), 'polar5' (Polar Express T=5),
        'polar6' (Polar Express T=6).
      - `use_normuon`: True activa normalización por neurona (NorMuon); False es Muon puro.
      - `adaptive_red_dim`: True normaliza el eje largo `max(m, n)` (modded-nanogpt);
        False normaliza siempre filas (`dim=-1`, Algoritmo 1 del paper).
      - `scale_mode`: 'keller' (`sqrt(max(1, m/n))`), 'moonlight' (`0.2 * sqrt(max(m, n))`),
        o 'spectral' (`sqrt(m/n)`).
      - `cautious_wd`: True aplica Cautious Weight Decay (`u * p >= 0`).
      - `mars_gamma`: si > 0, activa reducción de varianza MARS-approx (arXiv:2510.21800)
        ANTES de acumular momento y ortogonalizar.
      - `split_chunks` por grupo: 3 para `qkv.weight` `(2304, 768) -> (3, 768, 768)`.
    """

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

                # Paso 0 (opcional): MARS-approx (reducción de varianza antes de Polar Express)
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

                # Paso 1: Primer momento (Nesterov)
                m_buf = st["m"]
                m_buf.lerp_(g_eff, 1.0 - b1)
                u = g_eff.lerp(m_buf, b1) if g["nesterov"] else m_buf

                # Paso 2: Ortogonalización polar (batched 3D si qkv se parte en 3 bloques)
                u_3d = u.view(chunks, p.size(0) // chunks, p.size(1))
                O = orthogonalize_polar(u_3d, coeffs=coeffs, norm_safety=safety)

                # Paso 3: Normalización neuronal (NorMuon) preservando ‖O‖_F
                if g["use_normuon"]:
                    O = normuon_variance_reduction(O, st["v"], b2, st["red_dim"])
                else:
                    O = O.float()

                # Paso 4: Escalado de aspect ratio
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

                # Telemetría ligera: ratio de actualización relativo ‖lr*upd‖_F / ‖p‖_F
                p_norm = p.float().norm().item()
                if p_norm > 0.0:
                    upd_ratios.append(lr * upd.float().norm().item() / p_norm)

                # Paso 5: Weight decay (estándar o Cautious) + descenso
                apply_weight_decay(p, upd, lr, wd, g["cautious_wd"])
                p.add_(upd, alpha=-lr)

        self.last_upd_ratio = sum(upd_ratios) / len(upd_ratios) if upd_ratios else 0.0
        return loss


# =============================================================================
# 3. GEOMETRÍA 2: SOAP (Shampoo with Adam in the Preconditioner's Eigenbasis)
# =============================================================================

class SOAP(Optimizer):
    """SOAP en PyTorch puro (Vyas et al., ICLR 2025, arXiv:2409.11321).

    Idea geométrica:
      1. Estima las matrices de covarianza izquierda L = E[G G^T] y derecha R = E[G^T G]
         (solo para dimensiones <= `max_precond_dim`, habilitando One-Sided SOAP en 1024
         o Full SOAP en 4096).
      2. Cada `precondition_frequency` pasos, actualiza la base propia ortogonal (Q_L, Q_R)
         mediante iteración de subespacio QR (rápida y consistente en signos con V_t; `eigh`
         exacto en el paso inicial).
      3. Rota el gradiente G y el primer momento M a la eigenbase (Q_L^T · Q_R), aplica Adam
         en esa base donde la curvatura es casi diagonal, y rota el paso de vuelta (Q_L · Q_R^T).
    """

    def __init__(
        self,
        params,
        lr: float = 2e-3,
        betas: tuple[float, float] = (0.95, 0.95),
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        precondition_frequency: int = 10,
        max_precond_dim: int = 1024,
        cautious_wd: bool = False,
    ):
        defaults = dict(
            lr=lr,
            base_lr=lr,
            betas=betas,
            shampoo_beta=shampoo_beta,
            eps=eps,
            weight_decay=weight_decay,
            precondition_frequency=precondition_frequency,
            max_precond_dim=max_precond_dim,
            cautious_wd=cautious_wd,
            split_chunks=1,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _project(x: torch.Tensor, q_l: torch.Tensor | None, q_r: torch.Tensor | None) -> torch.Tensor:
        """Rota x (B, m, n) a la eigenbase: Q_L^T @ x @ Q_R."""
        if q_l is not None:
            x = q_l.mT @ x
        if q_r is not None:
            x = x @ q_r
        return x

    @staticmethod
    def _project_back(x: torch.Tensor, q_l: torch.Tensor | None, q_r: torch.Tensor | None) -> torch.Tensor:
        """Devuelve x desde la eigenbase al espacio original: Q_L @ x @ Q_R^T."""
        if q_l is not None:
            x = q_l @ x
        if q_r is not None:
            x = x @ q_r.mT
        return x

    @staticmethod
    def _init_eigenbasis(mat: torch.Tensor) -> torch.Tensor:
        """Descomposición espectral exacta en paso 1 (autovectores ordenados descendentemente)."""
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
        """Iteración de subespacio QR (estilo nikhilvyas/SOAP): 3-5x más rápida que eigh y
        preserva la correspondencia de autovectores con `exp_avg_sq`."""
        # Ordena columnas actuales por cociente de Rayleigh aproximado (autovalor estimado)
        sym = 0.5 * (mat + mat.mT)
        rayleigh = (q_prev * (sym @ q_prev)).sum(dim=-2)  # (B, d)
        order = torch.argsort(rayleigh, dim=-1, descending=True)

        # Reordena columnas de Q y el eje correspondiente de exp_avg_sq
        idx_q = order.unsqueeze(-2).expand_as(q_prev)
        q_sorted = torch.gather(q_prev, -1, idx_q)
        if dim_axis == -2:
            idx_v = order.unsqueeze(-1).expand_as(exp_avg_sq)
            exp_avg_sq = torch.gather(exp_avg_sq, -2, idx_v)
        else:
            idx_v = order.unsqueeze(-2).expand_as(exp_avg_sq)
            exp_avg_sq = torch.gather(exp_avg_sq, -1, idx_v)

        # Paso de iteración de potencia + ortogonalización QR (sign-stabilized)
        y = sym @ q_sorted
        q_new, r = torch.linalg.qr(y)
        # Fija signo de columnas de Q usando diagonal de R para evitar flips bruscos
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

                # 1. Acumulación exponencial de los factores de Kronecker L y R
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

                # 2. Inicialización o actualización periódica de la eigenbase (Q_L, Q_R)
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

                # 3. Primer momento en espacio original + segundo momento en la eigenbase
                st["exp_avg"].lerp_(g_3d, 1.0 - b1)
                g_rot = self._project(g_3d, q_l, q_r)
                st["exp_avg_sq"].lerp_(g_rot.square(), 1.0 - b2)

                m_rot = self._project(st["exp_avg"], q_l, q_r)
                bc1 = 1.0 - b1 ** step_t
                bc2 = 1.0 - b2 ** step_t
                u_rot = (m_rot / bc1) / ((st["exp_avg_sq"] / bc2).sqrt() + eps)

                # 4. Proyección de vuelta al espacio de pesos
                upd = self._project_back(u_rot, q_l, q_r).view_as(p).to(dtype=p.dtype)

                p_norm = p.float().norm().item()
                if p_norm > 0.0:
                    upd_ratios.append(lr * upd.float().norm().item() / p_norm)

                apply_weight_decay(p, upd, lr, wd, g["cautious_wd"])
                p.add_(upd, alpha=-lr)

        self.last_upd_ratio = sum(upd_ratios) / len(upd_ratios) if upd_ratios else 0.0
        return loss


# =============================================================================
# 4. GEOMETRÍA 3: PSGD-Kron (Kronecker Preconditioner en Grupo de Lie Triangular)
# =============================================================================

def _apply_kron_factor(x: torch.Tensor, q: torch.Tensor, side: str, transpose: bool = False) -> torch.Tensor:
    """Multiplica x (B, m, n) por Q (triangular 3D o diagonal 2D) por izquierda o derecha."""
    if q.ndim == 2:  # diagonal (B, d)
        if side == "left":
            return q.unsqueeze(-1) * x
        return x * q.unsqueeze(-2)
    # triangular (B, d, d)
    mat = q.mT if transpose else q
    if side == "left":
        return mat @ x
    return x @ mat


def _inv_fro_sq(q: torch.Tensor, eye_cache: dict[tuple, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Devuelve `(Q^{-T} Q^{-1}, tr(Q^{-T} Q^{-1}))` exacto sin SVD.

    - Si `q` es diagonal `(B, d)`: costo O(d).
    - Si `q` es triangular superior `(B, d, d)`: 1 sustitución triangular `solve_triangular`.
    """
    if q.ndim == 2:
        inv_sq = q.clamp_min(1e-7).pow(-2)  # (B, d)
        return inv_sq, inv_sq.sum(dim=-1)  # (B, d), (B,)
    b, d, _ = q.shape
    key = (d, q.device, q.dtype)
    eye = eye_cache.get(key)
    if eye is None:
        eye = torch.eye(d, device=q.device, dtype=q.dtype)
        eye_cache[key] = eye
    eye_b = eye.unsqueeze(0).expand(b, d, d)
    # Resuelve Q^T X = I  =>  X = Q^{-T}  =>  Q^{-T} Q^{-1} = X X^T
    q_inv_t = torch.linalg.solve_triangular(q.mT, eye_b, upper=False)
    gram_inv = q_inv_t @ q_inv_t.mT
    trace_inv = q_inv_t.square().sum(dim=(-2, -1))
    return gram_inv, trace_inv


class PSGDKron(Optimizer):
    """PSGD-Kron en Grupo de Lie triangular/diagonal (Xi-Lin Li, arXiv:1809.10232 & 2402.11858).

    Idea geométrica:
      - Factoriza el precondicionador simétrico positivo P = (Q_L^T Q_L) ⊗ (Q_R^T Q_R),
        donde Q_L y Q_R viven en el grupo de Lie de matrices triangulares superiores
        con diagonal positiva (o diagonales en modo `one_diag` para ahorrar VRAM).
      - Minimiza el criterio de blanqueamiento c(P) = E[tr(P G G^T + P^{-1})] mediante
        pasos multiplicativos en el álgebra de Lie:
            Q <- (I - mu * triu(E)) Q
        garantizando invertibilidad y positividad definida por construcción, sin SVD ni eigh.
      - No necesita buffer de segundo momento V (ocupa menos VRAM que AdamW en `one_diag`).
    """

    def __init__(
        self,
        params,
        lr: float = 8e-4,
        beta1: float = 0.9,
        weight_decay: float = 0.1,
        precond_lr: float = 0.05,
        memory_save_mode: str = "one_diag",
        max_size_triangular: int = 1024,
        precond_update_prob_start: float = 1.0,
        precond_update_prob_end: float = 0.05,
        precond_prob_decay_steps: int = 1500,
        trust_region_rms: float = 1.0,
        cautious_wd: bool = False,
        seed: int = 101,
    ):
        defaults = dict(
            lr=lr,
            base_lr=lr,
            beta1=beta1,
            weight_decay=weight_decay,
            precond_lr=precond_lr,
            memory_save_mode=memory_save_mode,
            max_size_triangular=max_size_triangular,
            precond_update_prob_start=precond_update_prob_start,
            precond_update_prob_end=precond_update_prob_end,
            precond_prob_decay_steps=precond_prob_decay_steps,
            trust_region_rms=trust_region_rms,
            cautious_wd=cautious_wd,
            split_chunks=1,
        )
        super().__init__(params, defaults)
        self._rng = torch.Generator(device="cpu")
        self._rng.manual_seed(seed)
        self._eye_cache: dict[tuple, torch.Tensor] = {}

    def _should_update_precond(self, step_t: int, g: dict) -> bool:
        if step_t <= 10:
            return True
        p0 = g["precond_update_prob_start"]
        p1 = g["precond_update_prob_end"]
        decay = max(g["precond_prob_decay_steps"], 1)
        frac = min(step_t / decay, 1.0)
        # Decaimiento exponencial suave de p0 a p1
        prob = p0 * ((p1 / max(p0, 1e-6)) ** frac)
        u = torch.rand((), generator=self._rng).item()
        return u < prob

    @staticmethod
    def _is_diag(dim_this: int, dim_other: int, mode: str, max_tri: int) -> bool:
        if mode == "all_diag":
            return True
        if mode == "full":
            return dim_this > max_tri
        if mode == "one_diag":
            # En matrices rectangulares, el lado más grande va diagonal y el pequeño triangular
            return dim_this > max_tri or dim_this > dim_other
        raise ValueError(f"memory_save_mode desconocido: {mode}")

    @staticmethod
    def _init_factor(chunks: int, d: int, is_diag: bool, init_scale: float, device) -> torch.Tensor:
        if is_diag:
            return torch.full((chunks, d), init_scale, device=device, dtype=torch.float32)
        eye = torch.eye(d, device=device, dtype=torch.float32)
        return (eye * init_scale).unsqueeze(0).expand(chunks, d, d).clone()

    @staticmethod
    def _update_factor(
        q: torch.Tensor,
        t1: torch.Tensor,
        t2: torch.Tensor,
        mu: float,
    ) -> torch.Tensor:
        """Paso multiplicativo seguro en el grupo de Lie (diagonal o triangular superior)."""
        if q.ndim == 2:
            # Diagonal: q_i <- q_i * (1 - clamp(mu * (t1 - t2) / (t1 + t2), -0.4, 0.4))
            step = mu * (t1 - t2) / (t1 + t2).clamp_min(1e-8)
            step = step.clamp(-0.4, 0.4)
            return (q * (1.0 - step)).clamp_min(1e-5)

        # Triangular superior: Q <- (I - mu * triu(T1 - T2) / denom) @ Q
        grad_lie = torch.triu(t1 - t2)
        # Cota superior segura de norma espectral de T1 + T2 (norma infinito / max suma filas)
        denom = (t1 + t2).abs().sum(dim=-1).amax(dim=-1).clamp_min(1e-8)  # (B,)
        delta = (mu / denom).view(-1, 1, 1) * grad_lie
        # Protege estrictamente la positividad de la diagonal de (I - delta)
        diag_idx = torch.arange(q.size(-1), device=q.device)
        delta[:, diag_idx, diag_idx] = delta[:, diag_idx, diag_idx].clamp(-0.4, 0.4)
        q_new = q - delta @ q
        # Garantiza estructura triangular superior exacta y diagonal positiva
        q_new = torch.triu(q_new)
        q_new[:, diag_idx, diag_idx] = q_new[:, diag_idx, diag_idx].clamp_min(1e-5)
        return q_new

    @staticmethod
    def _balance_factors(q_l: torch.Tensor, q_r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reequilibra normas entre Q_L y Q_R aprovechando (α Q_L) ⊗ (α⁻¹ Q_R) = Q_L ⊗ Q_R."""
        max_l = q_l.abs().amax(dim=tuple(range(1, q_l.ndim))).clamp_min(1e-8)
        max_r = q_r.abs().amax(dim=tuple(range(1, q_r.ndim))).clamp_min(1e-8)
        ratio = (max_l / max_r).sqrt()
        q_l = q_l / ratio.view(-1, *([1] * (q_l.ndim - 1)))
        q_r = q_r * ratio.view(-1, *([1] * (q_r.ndim - 1)))
        return q_l, q_r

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
            wd = g["weight_decay"]
            mu = g["precond_lr"]
            mode = g["memory_save_mode"]
            max_tri = g["max_size_triangular"]
            tr_rms = g["trust_region_rms"]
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
                    st["m"] = torch.zeros_like(g_3d, dtype=torch.float32)
                    # Escala inicial analítica para que P G tenga RMS O(1) desde el paso 1
                    g_rms = g_3d.square().mean().sqrt().clamp_min(1e-6).item()
                    init_scale = (g_rms ** -0.25)
                    diag_l = self._is_diag(m_eff, n_eff, mode, max_tri)
                    diag_r = self._is_diag(n_eff, m_eff, mode, max_tri)
                    st["Q_L"] = self._init_factor(chunks, m_eff, diag_l, init_scale, p.device)
                    st["Q_R"] = self._init_factor(chunks, n_eff, diag_r, init_scale, p.device)

                st["step"] += 1
                step_t = st["step"]
                q_l, q_r = st["Q_L"], st["Q_R"]

                # 1. Actualización del precondicionador en el Grupo de Lie (criterio de blanqueamiento)
                if self._should_update_precond(step_t, g):
                    # Pequeño jitter relativo para convexidad estricta si hay direcciones nulas
                    g_std = g_3d.std().clamp_min(1e-8)
                    g_damped = g_3d + (1e-6 * g_std) * torch.randn_like(g_3d)

                    # Gradiente blanqueado A = Q_L @ G @ Q_R^T
                    a_mat = _apply_kron_factor(
                        _apply_kron_factor(g_damped, q_l, "left", transpose=False),
                        q_r,
                        "right",
                        transpose=True,
                    )

                    inv_l, tr_l = _inv_fro_sq(q_l, self._eye_cache)
                    inv_r, tr_r = _inv_fro_sq(q_r, self._eye_cache)

                    # T1_L = A A^T (o diag), T2_L = tr(Q_R^{-T} Q_R^{-1}) * Q_L^{-T} Q_L^{-1}
                    if q_l.ndim == 2:
                        t1_l = a_mat.square().sum(dim=-1)
                        t2_l = tr_r.unsqueeze(-1) * inv_l
                    else:
                        t1_l = a_mat @ a_mat.mT
                        t2_l = tr_r.view(-1, 1, 1) * inv_l

                    # T1_R = A^T A (o diag), T2_R = tr(Q_L^{-T} Q_L^{-1}) * Q_R^{-T} Q_R^{-1}
                    if q_r.ndim == 2:
                        t1_r = a_mat.square().sum(dim=-2)
                        t2_r = tr_l.unsqueeze(-1) * inv_r
                    else:
                        t1_r = a_mat.mT @ a_mat
                        t2_r = tr_l.view(-1, 1, 1) * inv_r

                    q_l = self._update_factor(q_l, t1_l, t2_l, mu)
                    q_r = self._update_factor(q_r, t1_r, t2_r, mu)
                    if step_t % 10 == 0:
                        q_l, q_r = self._balance_factors(q_l, q_r)
                    st["Q_L"], st["Q_R"] = q_l, q_r

                # 2. Momento exponencial con corrección de sesgo
                st["m"].lerp_(g_3d, 1.0 - b1)
                m_hat = st["m"] / (1.0 - b1 ** step_t)

                # 3. Precondicionamiento: Δ = (Q_L^T Q_L) M_hat (Q_R^T Q_R)
                tmp = _apply_kron_factor(
                    _apply_kron_factor(m_hat, q_l, "left", transpose=False),
                    q_r,
                    "right",
                    transpose=True,
                )
                upd_3d = _apply_kron_factor(
                    _apply_kron_factor(tmp, q_l, "left", transpose=True),
                    q_r,
                    "right",
                    transpose=False,
                )

                # Trust-region suave por RMS (como en kron_torch) para blindar arranque temprano
                if tr_rms > 0.0:
                    rms = upd_3d.square().mean().sqrt()
                    if rms > tr_rms:
                        upd_3d = upd_3d * (tr_rms / (rms + 1e-8))

                upd = upd_3d.view_as(p).to(dtype=p.dtype)

                p_norm = p.float().norm().item()
                if p_norm > 0.0:
                    upd_ratios.append(lr * upd.float().norm().item() / p_norm)

                apply_weight_decay(p, upd, lr, wd, g["cautious_wd"])
                p.add_(upd, alpha=-lr)

        self.last_upd_ratio = sum(upd_ratios) / len(upd_ratios) if upd_ratios else 0.0
        return loss


# =============================================================================
# 5. WRAPPER HÍBRIDO (2D GEOMÉTRICO + ADAMW AUXILIAR PARA EMBEDDINGS Y 1D)
# =============================================================================

class HybridOptimizer:
    """Combina un optimizador geométrico (matrices 2D ocultas) con AdamW (emb + 1D).

    Expone una interfaz compatible con `torch.optim.Optimizer` (`zero_grad`, `step`,
    `state_dict`, `load_state_dict`, `param_groups`) y aplica multiplicadores de LR y
    de momentum sobre `base_lr` sin pisar los LRs diferenciados de cada grupo.
    """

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
        if self.opt_2d is None:
            return []
        return [p for g in self.opt_2d.param_groups for p in g["params"]]

    @property
    def params_aux(self) -> list[torch.nn.Parameter]:
        return [p for g in self.opt_aux.param_groups for p in g["params"]]

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.opt_2d is not None:
            self.opt_2d.zero_grad(set_to_none=set_to_none)
        self.opt_aux.zero_grad(set_to_none=set_to_none)

    def set_lr_multiplier(self, mult: float) -> None:
        for g in self.param_groups:
            g["lr"] = g["base_lr"] * mult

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


# =============================================================================
# 6. PARTICIÓN EXACTA DE `baseline/model.py` Y FÁBRICA DE OPTIMIZADORES
# =============================================================================

def partition_baseline_params(net: torch.nn.Module) -> dict[str, list[torch.nn.Parameter]]:
    """Separa los parámetros de `baseline/model.py` por su naturaleza geométrica:

      - `qkv`: 12 matrices `(2304, 768)` fusionadas `[Q; K; V]` (21,75 %)
      - `hidden_2d`: 36 matrices `proj`, `up`, `down` (65,25 %)
      - `emb`: `emb.weight` `(16384, 768)` compartido con `lm_head` (12,89 %)
      - `one_d`: LayerNorms y sesgos 1D (0,12 %)
    """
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


# Valores por defecto calibrados a partir de los 3 informes de investigación
OPTIMIZER_PRESETS: dict[str, dict] = {
    "adamw": {
        "lr_2d": 6e-4,
        "lr_emb": 6e-4,
        "lr_1d": 6e-4,
        "wd_2d": 0.1,
        "wd_emb": 0.1,
        "betas_aux": (0.9, 0.95),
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
        "split_qkv": False,
        "cautious_wd": False,
        "scale_mode": "keller",
    },
    "normuon": {
        "lr_2d": 0.02,
        "lr_emb": 6e-4,
        "lr_1d": 6e-4,
        "wd_2d": 0.01,
        "wd_emb": 0.0,
        "betas_aux": (0.9, 0.95),
        "ortho_mode": "ns5",
        "use_normuon": True,
        "adaptive_red_dim": True,
        "split_qkv": False,
        "cautious_wd": False,
        "scale_mode": "keller",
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
        "max_precond_dim": 1024,  # One-Sided SOAP (~1,06 GB); usar 4096 para Full SOAP (~3,38 GB)
        "split_qkv": True,
        "cautious_wd": False,
    },
    "psgd_kron": {
        "lr_2d": 8e-4,
        "lr_emb": 1.5e-3,
        "lr_1d": 1.0e-3,
        "wd_2d": 0.1,
        "wd_emb": 0.0,
        "betas_aux": (0.8, 0.95),
        "beta1_kron": 0.9,
        "precond_lr": 0.05,
        "memory_save_mode": "one_diag",  # ~584 MB estados (< AdamW); usar 'full' para triangular en ambos lados
        "max_size_triangular": 1024,
        "split_qkv": True,
        "cautious_wd": False,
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
    psgd_mode: str | None = None,
    seed: int = 101,
) -> tuple[HybridOptimizer, dict]:
    """Construye el optimizador híbrido para `baseline/model.py` y devuelve `(opt, resolved_cfg)`."""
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
    if psgd_mode is not None:
        cfg["memory_save_mode"] = psgd_mode

    buckets = partition_baseline_params(net)
    use_fused = any(p.is_cuda for p in net.parameters())

    if name == "adamw":
        adam_groups = [
            {"params": buckets["qkv"] + buckets["hidden_2d"], "lr": cfg["lr_2d"], "base_lr": cfg["lr_2d"], "weight_decay": cfg["wd_2d"]},
            {"params": buckets["emb"], "lr": cfg["lr_emb"], "base_lr": cfg["lr_emb"], "weight_decay": cfg["wd_emb"]},
            {"params": buckets["one_d"], "lr": cfg["lr_1d"], "base_lr": cfg["lr_1d"], "weight_decay": 0.0},
        ]
        opt_aux = torch.optim.AdamW(adam_groups, betas=cfg["betas_aux"], fused=use_fused)
        return HybridOptimizer(None, opt_aux), cfg

    # Grupo auxiliar AdamW para embeddings compartidos + LayerNorms/biases 1D
    aux_groups = [
        {"params": buckets["emb"], "lr": cfg["lr_emb"], "base_lr": cfg["lr_emb"], "weight_decay": cfg["wd_emb"]},
        {"params": buckets["one_d"], "lr": cfg["lr_1d"], "base_lr": cfg["lr_1d"], "weight_decay": 0.0},
    ]
    opt_aux = torch.optim.AdamW(aux_groups, betas=cfg["betas_aux"], fused=use_fused)

    # Grupos 2D con opción de partir qkv.weight (2304, 768) -> (3, 768, 768)
    qkv_chunks = 3 if cfg.get("split_qkv", False) else 1
    groups_2d = [
        {"params": buckets["qkv"], "split_chunks": qkv_chunks},
        {"params": buckets["hidden_2d"], "split_chunks": 1},
    ]

    if name in ("muon", "normuon", "normuon_plus", "mars_normuon"):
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
    elif name == "psgd_kron":
        opt_2d = PSGDKron(
            groups_2d,
            lr=cfg["lr_2d"],
            beta1=cfg["beta1_kron"],
            weight_decay=cfg["wd_2d"],
            precond_lr=cfg["precond_lr"],
            memory_save_mode=cfg["memory_save_mode"],
            max_size_triangular=cfg["max_size_triangular"],
            cautious_wd=cfg["cautious_wd"],
            seed=seed,
        )
    else:
        raise ValueError(name)

    return HybridOptimizer(opt_2d, opt_aux), cfg
