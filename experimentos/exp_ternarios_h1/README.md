# Ternarios H1 — Optimizadores de 2.º orden / espectrales (SOAP / NorMuon++) en 1,58-bit + Continual QAPT + Tequila

Implementación aislada de la **Hipótesis 1** de la línea de Modelos Ternarios sobre la geometría exacta del baseline de Parámetro golfo (`12L × 768d`, `12` cabezas, `MLP=3072`, `97.638.912` parámetros, `2,929 × 10¹⁷` FLOPs en Minigolfo).

## Qué implementa

- **`model.py`**: `TernaryLinear` + `TernaryGPT` manteniendo intactos embeddings compartidos (`emb.weight`), LayerNorms, sesgos y activaciones en BF16, y ternarizando únicamente las 48 matrices ocultas (`84.934.656` parámetros, `87,0 %`) con:
  - Escalas absmean separadas por proyección (`Q, K, V, O, Up, Down`).
  - *Straight-Through Estimator* (STE) compatible con `torch.compile` (rampa Continual QAPT en buffer tensorial escalar sin recompilaciones por paso).
  - Mecanismo **Tequila** (`arXiv:2509.23809`) con reactivación diferenciable de zona muerta plegable de forma exacta en el sesgo nativo de `GPTNeoXForCausalLM` (coste `0` en inferencia, sin `trust_remote_code`).
- **`optimizers.py`**: `AdamW`, `SOAP` (Full Two-Sided / One-Sided, Split QKV, CWD), `NorMuon++` / `MARS-NorMuon` (Polar Express T=5/6, Split QKV, CWD) con `HybridOptimizer.set_wd_multiplier(...)` para fijar `wd=0` en cooldown.
- **`schedules.py`**: `cosine`, `cosine_zero`, `linear_d2z`, `wsd_1sqrt`, `wsd_linear`, rampa lineal `Continual QAPT` (`20 % → 24 %`, 100 % ternario antes de `ck_025`) y `wd=0` en cooldown.
- **`telemetry.py`**: telemetría cada 25 pasos de `flip_rate_step`, `flip_rate_window`, `deadzone_frac` (global/atención/MLP), `boundary_mass`, `alpha_mean`, `step_snr` y `tequila_bias_rms`.
- **`train.py`**: entrenamiento, reanudación exacta (`resume.pt` con pesos latentes FP32 + estado del optimizador), verificación de paridad HF (`--verificar-hf`) y exportación `save_hf` que verifica estrictamente `<= 3` valores distintos (`{-α, 0, +α}`) por proyección al exportar checkpoints ternarios.
- **`colab_run_h1.py`**: automatización para ablaciones cortas y ejecuciones completas de 500 M tokens con evaluación oficial `lm_eval` (`prefix_token_id=1`).

## Verificación en CPU

```bash
python -m unittest tests/test_ternarios_h1.py -v
python experimentos/exp_ternarios_h1/train.py --verificar-hf
```

## Ejemplos de ejecución

```bash
# Referencia ternaria limpia T0 (ablación corta de 400 pasos)
python experimentos/exp_ternarios_h1/train.py \
  --optimizador adamw --calendario cosine --lr-2d 1.5e-3 --pasos 400 --variante t0-adamw-lr15e4

# Ablación SOAP Full sobre arquitectura ternaria (800 pasos)
python experimentos/exp_ternarios_h1/train.py \
  --optimizador soap --calendario wsd_1sqrt --lr-2d 2e-3 --pasos 800 --variante o1-soap-wsd

# Receta H1 completa (SOAP Full + WSD + wd=0 en cooldown + Continual QAPT + Tequila)
python experimentos/exp_ternarios_h1/train.py \
  --optimizador soap --calendario wsd_1sqrt --qapt --wd-cooldown-zero --tequila-lambda 1e-3 \
  --variante h1-soap-qapt-teq-s101
```
