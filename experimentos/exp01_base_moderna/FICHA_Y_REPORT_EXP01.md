# Línea EXP-01 — Base moderna densa (`12L × 768d`, RMSNorm + GQA 12/4 + QK-Norm + SwiGLU)

> **Licencia del report:** CC-BY-4.0 · **Licencia del código:** Apache-2.0 *(conforme al plan de trabajo SpaniSLM v0.3 y [CONTRIBUTING.md](../../CONTRIBUTING.md))*
> **Proyecto / Benchmark:** `parametro-golfo` · Etapa **Minigolfo** (`500 M` tokens, tope `3,00 × 10¹⁷` FLOPs, examen `spanislm_bpb_heldout` v1.2 con `prefix_token_id=1`, pesos `0,40 ES / 0,20 CA / 0,20 GL / 0,20 EU`)
> **Baseline congelado a batir:** `1,1688` BPB ponderado (`ES 1,0491 · CA 1,1735 · GL 1,2297 · EU 1,3424`, 97.638.912 params, `2,929 × 10¹⁷` FLOPs, semilla `101`).

---

## 1. Ficha de propuesta de línea *(plantilla oficial de 4 campos)*

### 1. Hipótesis falsable
Sustituir el bloque GPT-NeoX de 2021 del baseline (`LayerNorm + bias + MHA 12/12 + GELU`) por un bloque denso moderno (`RMSNorm + sin bias + GQA 12/4 + QK-Norm + SwiGLU`) manteniendo **idéntica geometría (`12L × 768d`), idéntico optimizador (`AdamW`, `lr=6e-4`, `SEED=101`) e igual o menor cómputo (`2,908 × 10¹⁷` vs. `2,929 × 10¹⁷` FLOPs)** reduce el **BPB ponderado en el examen held-out v1.2** por debajo del baseline congelado (`< 1,1688`, objetivo orientativo `≤ 1,14–1,15`, una mejora $\ge 0{,}015$ BPB), con ganancias consistentes en las cuatro lenguas (`ES, CA, GL, EU`) y exportación 100 % nativa a `Qwen3ForCausalLM` sin código custom.

### 2. Cambio concreto sobre el baseline
Código aislado en `experimentos/exp01_base_moderna/` ([model.py](model.py), [train.py](train.py)) sin tocar `baseline/`, datos, orden ni tokenizador (`spanislm-16k-baseline`):
- **Normalización:** `LayerNorm` → `RMSNorm` (`eps=1e-6`), eliminando media $\mu$ y sesgo $\beta$.
- **Capas lineales:** `bias=False` en atención (`q, k, v, proj`) y MLP (`gate, up, down`).
- **Atención:** MHA (`12Q / 12K / 12V`, $d_h=64$) → **GQA (`12Q / 4K / 4V`, $d_h=64$)**, liberando **9,47 M** parámetros.
- **Estabilidad:** **QK-Norm** (`RMSNorm(64)` por cabeza en `Q` y `K` antes de RoPE, +1.536 params).
- **MLP:** `GELU` de 2 matrices (`d_ff=3.072`) → **SwiGLU** de 3 matrices (`d_ff=2.368`, múltiplo de 64), reinvirtiendo el ahorro de GQA (+8,80 M params en MLP).
- **Total verificado:** **96.948.480 parámetros** (`-0,71 %` respecto al baseline) → **`2,9083 × 10¹⁷` FLOPs** en Minigolfo (`96,94 %` del tope).
- **Exportación HF:** `GPTNeoXForCausalLM` → **`Qwen3ForCausalLM`** nativo (`transformers>=4.57,<5`), verificado numéricamente con `--verificar-hf`.

### 3. Tope de GPU-horas de la semana
- **Tope asignado a la línea:** **4 GPU-horas** (equivalente a 1 ejecución completa de Minigolfo en 1× L4 ~2,5–3,0 h + evaluación completa de los 5 checkpoints ~0,4 h + smoke test inicial ~0,1 h; o ~1,2 h totales en 1× A100).
- Si la primera semilla (`101`) bate claramente al baseline y se decide confirmar con 3 semillas (`101, 102, 103`), las 2 semillas adicionales se imputan en una extensión o nueva cuota explícita (~6 GPU-horas extra en L4 / ~2,2 GPU-horas en A100).

### 4. Condición de éxito y de parada
- **Condición de éxito:**
  1. `train.py --verificar-hf` pasa con `max_abs_diff < 1e-4` y `6·N·D ≤ 3,00 × 10¹⁷`.
  2. Entrenamiento estable sin *loss spikes* ni NaNs hasta `ck_100` (`500 M` tokens).
  3. **BPB ponderado final (`ck_100`) estrictamente inferior a `1,1688`** (preferiblemente mejora $\ge 0{,}010$ BPB para justificar pasar a 3 semillas y desbloquear EXP-02 sobre esta base).
- **Condición de parada (early-stop / cierre con post-mortem):**
  1. Si a **50 M (`ck_010`)** y **125 M (`ck_025`)** tokens el BPB ponderado queda **peor que el baseline** (`> 1,8543` en `ck_010` y `> 1,4128` en `ck_025`) o aparecen divergencias numéricas no resueltas en 1 ajuste.
  2. Si al completar los `500 M` tokens (`ck_100`) no mejora `1,1688`, se cierra la línea en plazo (≤ 1 semana) publicando código, curvas y post-mortem en el hub.

---

## 2. Report de seguimiento *(plantilla oficial de 4 campos — cada 3–4 días)*

### Report #0 — Cierre de diseño e implementación (pre-lanzamiento)
- **Qué se probó:** Diseño completo de EXP-01 (Nivel A conservador `12L × 768d`), análisis exacto de parámetros/FLOPs, implementación de [model.py](model.py) y [train.py](train.py) en rama `exp01-modern-dense`, verificación estática de presupuesto (`96.948.480` params; `2,9083 × 10¹⁷` FLOPs) y mapeo exacto a `Qwen3ForCausalLM` + script de equivalencia numérica (`--verificar-hf`).
- **GPU-horas consumidas:** `0,00` GPU-h (fase de diseño e implementación local).
- **Hallazgos / bloqueos:**
  - *Hallazgo clave:* Al pasar de MHA `12/12` a GQA `12/4` sin reinvertir (`d_ff=2.048`), el modelo caía a `88,10 M` params (`-9,54 M` desaprovechados). Subir `d_ff` a `2.368` (múltiplo de 64) absorbe ese presupuesto de forma limpia manteniendo `N < N_baseline`.
  - *Hallazgo de exportación:* Elegir `SwiGLU` + `QK-Norm` permite exportar 1:1 a `Qwen3ForCausalLM` sin `trust_remote_code`, a diferencia de `ReLU²` (que obligaría a código custom en `lm_eval`).
  - *Bloqueos:* Ninguno; pendiente lanzar smoke test + Minigolfo completo en GPU (Google Colab L4/A100).
- **Plan de los próximos 3 días:**
  1. Hacer fork/push de la rama `exp01-modern-dense`.
  2. Ejecutar en Colab `--verificar-hf` + smoke test de 40 pasos + verificación de carga en `lm_eval --limit 2`.
  3. Lanzar Minigolfo completo (`3.906` pasos, semilla `101`) guardando checkpoints en Drive y evaluar los 5 checkpoints (`ck_010` a `ck_100`).
  4. Publicar Report #1 con la tabla completa de BPB y decidir si abrir réplica de 3 semillas / PR.

---

### Report #1 — Resultados Minigolfo (`500 M` tokens, semilla `101`) · **ÉXITO (`-0,0200` BPB)**
- **Qué se probó:** Entrenamiento completo de Minigolfo (`499.968.000` tokens, `3.906` pasos, semilla `101`, BF16, `torch.compile`) de `exp01_base_moderna` (`12L × 768d`, RMSNorm, sin bias, GQA `12Q/4KV`, QK-Norm, RoPE, SwiGLU `d_ff=2.368`, mismo `AdamW` que el baseline) y evaluación oficial held-out v1.2 (`lm_eval 0.4.13`, `prefix_token_id=1`) sobre los 5 checkpoints exportados a `Qwen3ForCausalLM` nativo (`Max abs diff = 0.00e+00`).
- **GPU-horas consumidas:** **`3,48 GPU-h`** entrenamiento (`12.538 s`, `39.876 tok/s`, `10,47 GiB` VRAM máx) + **`0,15 GPU-h`** evaluación completa de los 5 checkpoints = **`3,63 GPU-h`** en `1 × NVIDIA L4` *(dentro del tope semanal de `4 GPU-h`; total ~10,06 CU en Colab)*.
- **Hallazgos / bloqueos:**
  - **Veredicto:** **EXP-01 bate al baseline congelado en los 5 checkpoints y en las 4 lenguas**, con **menos parámetros** (`96.948.480` vs. `97.638.912`) y **menos FLOPs** (`2,9083 × 10¹⁷` vs. `2,9290 × 10¹⁷`).
  - **Ganancia final en `ck_100`:** **`1,1488` vs. `1,1688` (`Δ = -0,0200` BPB ponderado)**, superando el umbral de éxito propuesto (`≤ 1,15`).
  - **Ganancia por lengua en `ck_100`:** `ES -0,0175` · **`CA -0,0233`** · **`GL -0,0212`** · **`EU -0,0203`** (las lenguas con menor cuota de entrenamiento son las que más ganan).
  - **Convergencia temprana y estabilidad:** cero *loss spikes* en los `3.906` pasos (pérdida final `3,0866`), menor pico de VRAM (`10,47 GiB` vs. `11,12 GiB` del baseline) y ventaja masiva desde el primer checkpoint (`-0,1214` BPB en `50 M` tokens).
  - **Bloqueos resueltos:** `F.scaled_dot_product_attention` es un *builtin* C++ en PyTorch 2.14 (`inspect.signature` fallaba); sustituido por comprobación de versión de PyTorch.

| Checkpoint | Tokens | ES | CA | GL | EU | **Ponderado EXP-01** | Baseline | **$\Delta$ BPB** |
|---|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `ck_010` | 50 M | `1,5558` *(1,6533)* | `1,7270` *(1,8592)* | `1,8262` *(1,9561)* | `1,9997` *(2,1495)* | **`1,7329`** | `1,8543` | **`-0,1214`** |
| `ck_025` | 125 M | `1,2228` *(1,2605)* | `1,3741` *(1,4199)* | `1,4404` *(1,4866)* | `1,5860` *(1,6364)* | **`1,3692`** | `1,4128` | **`-0,0436`** |
| `ck_050` | 250 M | `1,1120` *(1,1342)* | `1,2394` *(1,2703)* | `1,3023` *(1,3304)* | `1,4297` *(1,4559)* | **`1,2391`** | `1,2650` | **`-0,0259`** |
| `ck_075` | 375 M | `1,0555` *(1,0736)* | `1,1767` *(1,2014)* | `1,2382` *(1,2596)* | `1,3581` *(1,3797)* | **`1,1768`** | `1,1976` | **`-0,0208`** |
| **`ck_100`** | **500 M** | **`1,0316`** *(1,0491)* | **`1,1502`** *(1,1735)* | **`1,2085`** *(1,2297)* | **`1,3221`** *(1,3424)* | **`1,1488`** | **`1,1688`** | **`-0,0200`** |

- **Plan de los próximos 3 días:**
  1. Hacer fork de `parametro-golfo`, subir la rama `exp01-modern-dense` y publicar este Report #1 en Discord/PR (adjuntando `resumen_minigolfo.json`, `bpb_minigolfo.json`, `log.jsonl` y los 5 JSONs de `lm_eval`).
  2. Decidir entre: (a) confirmar EXP-01 con 2 semillas adicionales (`102, 103`) para merge al baseline, o (b) abrir **EXP-02** (máscara intra-documento `<eos>` + **Muon + WSD** + EMA) sobre esta nueva base de `1,1488`.

---

## 3. Checklist de merge / PR *(SpaniSLM v0.3 + CONTRIBUTING.md)*
- [x] Config y comando 100 % reproducibles desde rama dedicada (sin tocar `baseline/`, tokenizador ni datos).
- [x] `train.py --verificar-hf` verificado (`max_abs_diff = 0.00e+00`, `flops_6nd = 2,9083e17 ≤ 3e17`).
- [x] `resumen_minigolfo.json`, `bpb_minigolfo.json`, `log.jsonl` y JSONs completos de `lm_eval` (5 checkpoints) generados y verificados con `bpb_ponderado.py`.
- [x] Sin checkpoints pesados ni credenciales en Git (`resultados/` ignorado; `ck_100` guardado fuera del repo).
- [ ] Hacer fork, commit con identidad del autor, push y marcar las 4 casillas obligatorias del CLA en la plantilla de PR.
- [ ] Reproducción independiente verificada por un revisor ajeno a la línea (para merge al baseline oficial).
