# EXP-01 — Base moderna densa (`12L × 768d`, GQA 12/4, QK-Norm, SwiGLU)

Actualización conservadora del [baseline oficial](../../baseline/README.md) manteniendo la misma geometría (`12L × 768d`), los mismos datos y orden, el mismo tokenizador (`spanislm-16k-baseline`) y el mismo optimizador (`AdamW` + warmup 2 % + coseno al 10 %, `SEED=101`), sustituyendo exclusivamente las piezas de arquitectura de 2021 por el estándar denso moderno (compatible 1:1 con `Qwen3ForCausalLM`).

## Cambios exactos respecto al baseline

| Componente | Baseline (`GPTNeoX`) | EXP-01 (`Qwen3`) |
|---|---|---|
| Normalización | Pre-LayerNorm (`μ, σ, γ, β`) | Pre-RMSNorm (`γ`, `eps=1e-6`) |
| Sesgos lineales (`bias`) | Sí | No (`bias=False`) |
| Atención | MHA `12Q / 12K / 12V` ($d_h=64$) | GQA `12Q / 4K / 4V` ($d_h=64$) |
| QK-Norm | No | Sí (`RMSNorm(64)` en `Q` y `K` antes de RoPE) |
| MLP | GELU 2 matrices (`d_ff = 3.072`) | SwiGLU 3 matrices (`d_ff = 2.368`) |
| Embeddings | Compartidos (`16.384 × 768`) | Compartidos (`16.384 × 768`) |
| **Parámetros totales** | **97.638.912** | **96.948.480** (`-0,71 %`) |
| **FLOPs Minigolfo (`6·N·D`)** | **$2{,}9290 \times 10^{17}$** | **$2{,}9083 \times 10^{17}$** (`96,94 %` del tope) |

## Desglose de parámetros

| Parte | Baseline | EXP-01 | Diferencia |
|---|---:|---:|---:|
| Embeddings (tied) | 12.582.912 | 12.582.912 | 0 |
| Atención | 28.348.416 | 18.874.368 | `-9.474.048` |
| MLP | 56.669.184 | 65.470.464 | `+8.801.280` |
| Normalizaciones (LN / RMS + QK-Norm) | 38.400 | 20.736 | `-17.664` |
| **Total** | **97.638.912** | **96.948.480** | **`-690.432`** |

## Comandos (desde la raíz del repositorio)

```bash
# 1. Verificar equivalencia exacta con Qwen3ForCausalLM y presupuesto de FLOPs
python experimentos/exp01_base_moderna/train.py --verificar-hf

# 2. Smoke test corto (40 pasos)
torchrun --nproc_per_node=1 experimentos/exp01_base_moderna/train.py --pasos 40 --salida resultados/exp01_prueba

# 3. Minigolfo completo (500 M tokens, 3.906 pasos)
torchrun --nproc_per_node=1 experimentos/exp01_base_moderna/train.py --microbatch 16 --salida resultados/exp01_base_moderna

# 4. Evaluar un checkpoint (repetir para ck_010, ck_025, ck_050, ck_075 y ck_100)
lm_eval --model hf --model_args pretrained=resultados/exp01_base_moderna/ck_100,prefix_token_id=1 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size auto --output_path resultados/exp01_eval_ck_100
python evals/bpb_heldout/tools/bpb_ponderado.py resultados/exp01_eval_ck_100
```

## Report y seguimiento

Ver [FICHA_Y_REPORT_EXP01.md](FICHA_Y_REPORT_EXP01.md) (formato oficial de SpaniSLM: ficha de 4 campos + plantilla de report de 4 campos bajo licencia CC-BY-4.0).
