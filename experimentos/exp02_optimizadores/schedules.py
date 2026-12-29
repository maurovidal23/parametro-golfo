"""Calendarios adimensionales de LR y Momentum para EXP-02.

Todos devuelven un multiplicador en [0, 1] que se aplica sobre `base_lr` de cada grupo
(evitando sobrescribir los LRs diferenciados de matrices 2D vs embeddings/1D).
"""
from __future__ import annotations

import math

SCHEDULES = ("cosine", "cosine_zero", "linear_d2z", "wsd_1sqrt", "wsd_linear")


def lr_multiplier(
    step: int,
    total: int,
    schedule: str = "cosine",
    warmup_frac: float = 0.02,
    floor: float | None = None,
    decay_frac: float = 0.25,
) -> float:
    """Multiplicador de LR en [0, 1] para `step` en `[0, total - 1]`.

    - `cosine`: idéntico al baseline oficial (warmup 2 % + coseno hasta `floor=0.1`).
    - `cosine_zero`: warmup + coseno hasta `floor=0.0` (Straight-to-Zero).
    - `linear_d2z`: warmup + decaimiento lineal hasta `0.0` (Bergsma et al., 2502.15938).
    - `wsd_1sqrt`: Warmup–Stable–Decay con curva `1 - sqrt(u)` en el último `decay_frac`
      (Hägele et al., 2405.18392).
    - `wsd_linear`: Warmup–Stable–Decay trapezoidal lineal en el último `decay_frac`
      (modded-nanogpt / Schaipp et al., 2501.18965).
    """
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

    # WSD: meseta estable + cooldown final de longitud `decay_steps`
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
