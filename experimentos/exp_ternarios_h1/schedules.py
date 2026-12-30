"""Calendarios de LR, Momentum, Continual QAPT y Weight Decay para Ternarios H1."""
from __future__ import annotations

import math

SCHEDULES = ("cosine", "cosine_zero", "linear_d2z", "wsd_1sqrt", "wsd_linear")


def lr_multiplier(
    step: int,
    total: int,
    schedule: str = "cosine",
    warmup_frac: float = 0.02,
    floor: float | None = None,
    decay_frac: float = 0.35,
) -> float:
    """Multiplicador de LR en [0, 1] para `step` en `[0, total - 1]`."""
    if schedule not in SCHEDULES:
        raise ValueError(f"Calendario no soportado: {schedule}. Opciones: {SCHEDULES}")

    warm = max(int(total * warmup_frac), 1)
    if step < warm:
        return (step + 1) / warm

    if schedule == "cosine":
        fl = 0.1 if floor is None else floor
        t = (step - warm) / max(total - warm - 1, 1)
        return fl + (1.0 - fl) * 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))

    if schedule == "cosine_zero":
        fl = 0.0 if floor is None else floor
        t = (step - warm) / max(total - warm - 1, 1)
        return fl + (1.0 - fl) * 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))

    if schedule == "linear_d2z":
        fl = 0.0 if floor is None else floor
        t = (step - warm) / max(total - warm - 1, 1)
        return fl + (1.0 - fl) * max(0.0, 1.0 - min(t, 1.0))

    fl = 0.0 if floor is None else floor
    decay_steps = max(int(total * decay_frac), 1)
    decay_start = max(total - decay_steps, warm)
    if step < decay_start:
        return 1.0
    u = (step - decay_start) / max(total - decay_start - 1, 1)
    u = min(max(u, 0.0), 1.0)
    if schedule == "wsd_1sqrt":
        return fl + (1.0 - fl) * max(0.0, 1.0 - math.sqrt(u))
    if schedule == "wsd_linear":
        return fl + (1.0 - fl) * max(0.0, 1.0 - u)
    raise AssertionError(schedule)


def momentum_at(
    step: int,
    total: int,
    beta_start: float = 0.85,
    beta_peak: float = 0.95,
    warmup_steps: int = 250,
    cooldown_steps: int = 0,
) -> float:
    """Schedule de momentum β1 para Muon/NorMuon: rampa 0.85 → 0.95 y cooldown opcional."""
    eff_warm = min(warmup_steps, max(total // 4, 1))
    if step < eff_warm:
        return beta_start + (beta_peak - beta_start) * (step / max(eff_warm, 1))
    if cooldown_steps > 0:
        cool_start = max(total - cooldown_steps, eff_warm)
        if step >= cool_start:
            frac = (step - cool_start) / max(total - cool_start - 1, 1)
            return beta_peak - (beta_peak - beta_start) * min(frac, 1.0)
    return beta_peak


def qapt_lambda_at(
    step: int,
    total: int,
    *,
    enabled: bool = False,
    start_frac: float = 0.20,
    ramp_frac: float = 0.04,
) -> float:
    """Factor λ_qapt(t) en [0, 1] para Continual QAPT (arXiv:2502.11895).

    - Si `enabled=False`: devuelve siempre `1.0` (1,58-bit nativo desde paso 0).
    - Si `enabled=True`: `0.0` hasta `start_frac`, rampa lineal durante `ramp_frac`,
      y `1.0` en adelante. Con `start_frac=0.20, ramp_frac=0.04` en MiniGolfo (3.906 pasos),
      la rampa va del paso 781 al 937, llegando a 100 % ternario antes de `ck_025` (paso 976).
    """
    if not enabled:
        return 1.0
    if not (0.0 <= start_frac <= 1.0):
        raise ValueError(f"start_frac fuera de [0, 1]: {start_frac}")
    if ramp_frac < 0.0:
        raise ValueError(f"ramp_frac negativo: {ramp_frac}")

    start_step = round(total * start_frac)
    if step < start_step:
        return 0.0
    ramp_steps = round(total * ramp_frac)
    if ramp_steps <= 0:
        return 1.0
    progress = (step - start_step) / ramp_steps
    return min(max(progress, 0.0), 1.0)


def wd_multiplier_at(
    step: int,
    total: int,
    *,
    schedule: str = "cosine",
    warmup_frac: float = 0.02,
    decay_frac: float = 0.35,
    zero_in_cooldown: bool = False,
) -> float:
    """Multiplicador de weight decay en [0, 1] (BitNet 2B4T fija wd=0 en cooldown).

    - Si `zero_in_cooldown=False`: devuelve `1.0` en todos los pasos.
    - Si `zero_in_cooldown=True`: devuelve `0.0` durante la ventana final `decay_frac`
      (exactamente la fase de cooldown en `wsd_1sqrt` / `wsd_linear` y el último tramo en `cosine`).
    """
    if not zero_in_cooldown:
        return 1.0
    warm = max(int(total * warmup_frac), 1)
    decay_steps = max(int(total * decay_frac), 1)
    decay_start = max(total - decay_steps, warm)
    return 0.0 if step >= decay_start else 1.0
