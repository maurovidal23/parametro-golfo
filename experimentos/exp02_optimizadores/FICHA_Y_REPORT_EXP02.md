# Línea EXP-02 — Investigación de Optimizadores Geométricos sobre el Baseline Oficial

> **Licencia del report:** CC-BY-4.0 · **Licencia del código:** Apache-2.0 *(conforme a [CONTRIBUTING.md](../../CONTRIBUTING.md))*
> **Proyecto / Benchmark:** `parametro-golfo` · Etapa **Minigolfo** (`500 M` tokens, `3.906` pasos, tope `3,00 × 10¹⁷` FLOPs, examen `spanislm_bpb_heldout` v1.2 con `prefix_token_id=1`, pesos `0,40 ES / 0,20 CA / 0,20 GL / 0,20 EU`)
> **Referencias a batir sobre el baseline exacto (`97.638.912` params, `GPT-NeoX`, semilla `101`):**
> - Baseline oficial (`AdamW`): **`1,1688`** BPB ponderado (`ES 1,0491 · CA 1,1735 · GL 1,2297 · EU 1,3424`)
> - Compañero (`Muon`): **`1,1389`** (`-0,0299` BPB / `-2,56 %`)
> - Compañero (`NorMuon`): **`1,1317`** (`-0,0371` BPB / `-3,17 %`)

---

## 1. Ficha de propuesta de línea *(plantilla oficial de 4 campos)*

### 1. Hipótesis falsable
Manteniendo **intactos** `baseline/model.py` (`97.638.912` parámetros, `2,929 × 10¹⁷` FLOPs), los datos, su orden y el tokenizador oficial (`spanislm-16k-baseline`), comparar sistemáticamente tres geometrías de optimización matricial —**Descomposición Polar** (`NorMuon++` / `MARS-NorMuon`), **Cambio de Base Espectral** (`SOAP`) y **Grupo de Lie Triangular** (`PSGD-Kron`)— junto con regularización matricial no destructiva (*Cautious Weight Decay*, *Split QKV*, `wd_emb=0`, *QK-Clip* / *Z-loss*) y calendarios *Straight-to-Zero* (`WSD` / `Cosine floor=0`) logra:
1. Contrastar cuantitativamente el comportamiento en régimen **sub-Chinchilla (`5,12` tokens/parámetro)** de las tres geometrías (BPB en los 5 checkpoints, `tok/s`, VRAM y telemetría geométrica).
2. Reducir el BPB ponderado final (`ck_100`) **por debajo de la mejor referencia actual sobre el baseline (`< 1,1317`, objetivo `< 1,122`)**, con ganancias consistentes en las cuatro lenguas (`ES, CA, GL, EU`) y exportación 100 % nativa a `GPTNeoXForCausalLM`.

### 2. Cambio concreto sobre el baseline
Código completamente aislado en `experimentos/exp02_optimizadores/` ([optimizers.py](optimizers.py), [schedules.py](schedules.py), [regularization.py](regularization.py), [train.py](train.py)) importando `GPT` directamente de `baseline/model.py`:
- **Partición geométrica de parámetros:** 48 matrices ocultas 2D (`87,0 %`) en optimizador geométrico + `emb.weight` compartido (`12,9 %`) y 1D (`0,12 %`) en `AdamW` con LR y `weight_decay` desacoplados (`base_lr × mult(step)`).
- **Geometría 1 (Polar):** `NorMuon` (NS-5), `NorMuon++` (Polar Express `T=5/6`, *Split QKV* `3×768×768`, *Cautious WD*, warmup de $\beta_1$ `0,85→0,95`), y `MARS-NorMuon` (reducción de varianza antes de Polar Express).
- **Geometría 2 (Eigenbase):** `SOAP` (`One-Sided` `max_dim=1024`, ~1,06 GB estados; `Full` `max_dim=4096`, ~3,38 GB; actualización QR cada 10 pasos).
- **Geometría 3 (Grupo de Lie):** `PSGD-Kron` (`one_diag`, ~584 MB estados, pasos multiplicativos triangulares en el álgebra de Lie para blanqueamiento sin SVD).
- **Estabilidad sin QK-Norm y calendarios:** Z-loss opcional (`1e-4`), sonda/recorte `QK-Clip` por *hook* fuera de `torch.compile`, y calendarios `cosine` (`floor=0.1` para control 1:1), `cosine_zero`, `linear_d2z`, `wsd_1sqrt` y `wsd_linear` + evaluación dual `LAWA`.

### 3. Tope de GPU-horas / cómputo
- **Plataforma:** Google Colab CLI (`A100` / `L4`, saldo inicial `853,81` CU).
- **Presupuesto inicial asignado:** ~`12–16 GPU-horas` en A100/L4 distribuidas en pruebas independientes de 500 M tokens (comenzando por la comparativa de geometrías **SOAP** vs **PSGD-Kron** vs **NorMuon++** con el mismo calendario `cosine`, y posteriormente calendario `WSD`/D2Z sobre el ganador + réplica a 3 semillas si se consolida récord).

### 4. Condición de éxito y de parada
- **Condición de éxito:**
  1. `train.py --verificar-hf` y `tests/test_exp02.py` pasan al 100 % (`max_abs_diff < 1e-4`, `N = 97.638.912`, `flops_6nd = 2,929e17 ≤ 3,0e17`).
  2. Smoke tests de 40 pasos en GPU confirman estabilidad numérica, caída limpia de pérdida y presupuesto de VRAM/`tok/s` en todas las geometrías.
  3. Al menos una configuración bate limpiamente `1,1317` en `ck_100` (objetivo `< 1,122`) y deja evidencia clara de la comparativa entre geometrías (Polar vs Eigenbase vs Grupo de Lie).
- **Condición de parada:**
  1. Si una geometría diverge o queda > `0,015` BPB detrás de `NorMuon` en `ck_025`/`ck_050` bajo el mismo calendario `cosine`, se documenta su telemetría geométrica y se cierra esa rama sin desperdiciar cómputo adicional.

---

## 2. Report de seguimiento

### Report #0 — Investigación profunda, implementación y validación en GPU (pre-lanzamiento)
- **Qué se probó:**
  - Revisión primaria en 3 informes ([01](research/01_ortogonalizacion_y_muon_familia.md), [02](research/02_regularizacion_de_matrices.md), [03](research/03_segundo_orden_calendarios_y_ema.md)) e implementación modular en PyTorch puro de las 3 geometrías (`NorMuon/NorMuon++/MARS-NorMuon`, `SOAP`, `PSGD-Kron`), calendarios (`cosine`, `cosine_zero`, `linear_d2z`, `wsd_1sqrt`, `wsd_linear`), regularización (`CWD`, `Z-loss`, `QK-Clip`, `LAWA`) y tests unitarios ([tests/test_exp02.py](../../tests/test_exp02.py)).
  - Verificación completa: `verify.py` (`Tokenizador verificado`), `verify_bpb_heldout.py` (`RESULTADO: ok`), `30/30` tests en `tests/` OK, y `train.py --verificar-hf` (`97.638.912` params, `2,9290e17` FLOPs, `max_abs_diff = 0,00e+00` en GPU / `2,07e-06` en CPU).
  - Smoke tests en GPU (`Tesla T4`, 10 pasos, `microbatch=8`, `fp16`, `--no-compile`) validando las 4 geometrías y la telemetría:

| Variante | Geometría | Loss @ 5 | Loss @ 10 | `tok/s` (T4) | VRAM máx | `max_attn_cs` |
|---|---|---:|---:|---:|---:|---:|
| `soap_cos` | Eigenbase QR (`one_sided`) | `8,8000` | `7,7902` | `15.285` | `7,19 GB` | `24,49` |
| `psgd_cos` | Grupo de Lie triangular (`one_diag`) | `8,6248` | `7,8352` | `14.781` | `6,63 GB` | `4,25` |
| `normuon_plus_cos` | Polar Express + Split QKV + CWD | `8,5566` | `7,4484` | `14.059` | `6,36 GB` | `4,49` |
| `mars_wsd` | MARS + NorMuon++ + WSD + Z-loss + QK-Clip + LAWA | `8,5826` | `7,5506` | `15.406` *(step)* | `7,16 GB` | `4,58` |

- **Hallazgos / bloqueos:**
  - En la primera lectura de telemetría ya aparece un patrón geométrico interesante: `SOAP` eleva `max_attn_cs` a `24,49` en solo 10 pasos frente a `4,25` (`PSGD-Kron`) y `4,49` (`NorMuon++`), lo que confirma el valor de vigilar logits de atención / `QK-Clip` al entrenar sin QK-Norm.
  - En el momento de la validación, Colab devolvió `503` (sin capacidad temporal) en `A100`, `G4` y `L4`; `T4` se asignó al instante. Para los runs completos de 500 M tokens convendrá lanzar en `L4` o `A100` (en `bf16` nativo + `torch.compile`, ~1–3,5 h/run).
- **Plan inmediato:** Lanzar los primeros runs completos de Minigolfo (`500 M` tokens, `3.906` pasos, `bf16`, mismo calendario `cosine` para contraste 1:1): duelo de 2.º orden **`SOAP`** vs **`PSGD-Kron`** + referencia polar avanzada **`NorMuon++`**.
