# EXP-02 — Investigación de Optimizadores Geométricos sobre el Baseline Oficial

Estudio controlado de **geometrías de optimización** sobre el [baseline oficial intacto](../../baseline/model.py) (`GPT-NeoX`, `12L × 768d`, **97.638.912 parámetros**, `2,929 × 10¹⁷` FLOPs en Minigolfo, `500 M` tokens, semilla `101`), sin alterar la arquitectura, los datos ni la exportación nativa a `GPTNeoXForCausalLM`.

## Referencias congeladas a comparar (Minigolfo, BPB v1.2)

| Referencia | Optimizador | Geometría | BPB 500 M | $\Delta$ vs AdamW |
|---|---|---|---:|---:|
| Baseline oficial | `AdamW` | Escalar por coordenada | **1,1688** | — |
| Compañero | `Muon` | Factor polar (NS-5) | **1,1389** | `-0,0299` (-2,56 %) |
| Compañero | `NorMuon` | Factor polar + norm por neurona | **1,1317** | `-0,0371` (-3,17 %) |

## Geometrías implementadas en PyTorch puro ([optimizers.py](optimizers.py))

1. **Descomposición Polar (`muon`, `normuon`, `normuon_plus`, `mars_normuon`)**
   - Polinomios minimax **Polar Express** (`T=5` / `T=6`, `arXiv:2505.16932`) frente a Newton–Schulz clásico.
   - **Split QKV (`3 × 768 × 768`)** dentro del optimizador sin modificar `baseline/model.py`.
   - **Cautious Weight Decay** (`u · w ≥ 0`, `arXiv:2510.12402`) y reducción de varianza **MARS-approx** (`arXiv:2510.21800`).
2. **Cambio de Base Espectral (`soap`, `arXiv:2409.11321`)**
   - Factores de Kronecker $L, R$ + actualización de eigenbase vía iteración de subespacio QR + AdamW en la base rotada (`--soap-max-dim 1024` One-Sided `~1,06 GB`, o `4096` Full `~3,38 GB`).
3. **Grupo de Lie Triangular (`psgd_kron`, `arXiv:1809.10232` / `2402.11858`)**
   - Precondicionadores de Kronecker en el grupo de Lie triangular/diagonal actualizados multiplicativamente $Q \leftarrow (I - \mu\,\operatorname{triu}(E))Q$ para minimizar el blanqueamiento $\mathbb{E}[\operatorname{tr}(PGG^\top + P^{-1})]$ **sin SVD ni autovectores** (`~584 MB` en `one_diag`).

## Comandos rápidos (desde la raíz del repositorio)

```bash
# 1. Verificar equivalencia exacta con GPTNeoXForCausalLM y presupuesto de FLOPs
python experimentos/exp02_optimizadores/train.py --verificar-hf

# 2. Tests unitarios en CPU (todas las geometrías, calendarios, QK-Clip, LAWA y resume)
python -m unittest discover -s tests -v

# 3. Duelo directo de geometrías de 2.º orden (mismo calendario coseno que el baseline)
torchrun --nproc_per_node=1 experimentos/exp02_optimizadores/train.py --optimizador soap --calendario cosine
torchrun --nproc_per_node=1 experimentos/exp02_optimizadores/train.py --optimizador psgd_kron --calendario cosine

# 4. Geometría polar avanzada (NorMuon++ y MARS-NorMuon) + calendario Straight-to-Zero / WSD
torchrun --nproc_per_node=1 experimentos/exp02_optimizadores/train.py --optimizador normuon_plus --calendario cosine
torchrun --nproc_per_node=1 experimentos/exp02_optimizadores/train.py --optimizador mars_normuon --calendario wsd_1sqrt --lawa-snapshots 8

# 5. Evaluar checkpoint exportado con el examen oficial BPB v1.2
lm_eval --model hf --model_args pretrained=RUTA/ck_100,prefix_token_id=1 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size auto --output_path resultados/exp02_eval_NOMBRE
python evals/bpb_heldout/tools/bpb_ponderado.py resultados/exp02_eval_NOMBRE
```

## Documentación e investigación

- Ficha y reports de seguimiento: [FICHA_Y_REPORT_EXP02.md](FICHA_Y_REPORT_EXP02.md)
- Informes de investigación primaria:
  - [research/01_ortogonalizacion_y_muon_familia.md](research/01_ortogonalizacion_y_muon_familia.md)
  - [research/02_regularizacion_de_matrices.md](research/02_regularizacion_de_matrices.md)
  - [research/03_segundo_orden_calendarios_y_ema.md](research/03_segundo_orden_calendarios_y_ema.md)
  - [research/diagrama_scaleup_exp02.html](research/diagrama_scaleup_exp02.html)
