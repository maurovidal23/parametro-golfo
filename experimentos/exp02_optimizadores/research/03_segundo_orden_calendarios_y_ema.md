# Investigación EXP-02 (Parte 3): Optimizadores de Segundo Orden / Varianza Reducida, Calendarios de LR/Momentum y Promediado de Pesos en Régimen Corto

> **Contexto del experimento (`Parámetro Golfo — Minigolfo`)**:
> - **Arquitectura** ([`baseline/model.py`](../../../baseline/model.py)): GPT causal denso estilo GPT-NeoX, pre-LayerNorm, RoPE ($\theta = 10\,000$), MLP GELU ($4d$), sesgos lineales activos (`bias=True`) y **embeddings de entrada y salida compartidos** (`tie_word_embeddings=True`).
> - **Dimensiones y parámetros**: $12\text{L} \times 768\text{d}$, 12 cabezas ($d_h = 64$), $d_{\text{mlp}} = 3072$, $V = 16\,384$, $L_{\text{ctx}} = 1000 \implies \mathbf{97{,}64\text{M}}$ parámetros totales:
>   - `emb.weight` (compartido con `lm_head`): $16\,384 \times 768 = 12{,}58\text{M}$ (**12,89 %**).
>   - Matrices 2D ocultas ($12 \times \{`qkv`: 2304\times 768,\ `proj`: 768\times 768,\ `up`: 3072\times 768,\ `down`: 768\times 3072\}$): $84{,}93\text{M}$ (**86,99 %**). Nótese que `qkv` está **fusionado** en una sola matriz $(3d \times d)$.
>   - Parámetros 1D (LayerNorms + sesgos lineales): $121{,}3\text{K}$ (**0,12 %**).
> - **Presupuesto y régimen crítico**: $D = 500\text{M}$ tokens, lote global $B = 128 \times 1000 = 128\text{K}$ tok/paso $\implies \mathbf{T = 3\,906}$ **pasos exactos**. Ratio de datos: **$\text{TPP} = 500\text{M} / 97{,}64\text{M} \approx 5{,}12$ tokens/parámetro** (**0,256× Chinchilla clásico** de 20 TPP). Régimen estrictamente **corto / sub-Chinchilla**.
> - **Checkpoints oficiales**: `ck_010` (paso 391), `ck_025` (paso 976), `ck_050` (paso 1953), `ck_075` (paso 2930) y `ck_100` (paso 3906; **métrica principal: BPB ponderado**).
> - **Referencias internas actuales**:
>   - Baseline oficial (`AdamW`, `lr=6e-4`, `betas=(0.9, 0.95)`, `wd=0.1`, `warmup=2%`, `cosine floor=0.1`): **1,1688 BPB**.
>   - Referencias del equipo: `Muon` **1,1389 BPB** ($-0{,}0299$), `NorMuon` **1,1317 BPB** ($-0{,}0371$ vs AdamW; $-0{,}0072$ vs Muon).

---

## 1. Optimizadores competidores fuera de la familia Muon (y sinergias directas)

Los dos grandes benchmarks rigurosos de 2025 — **Wen et al. (2025)** (*"Fantastic Pretraining Optimizers and Where to Find Them"*, `arXiv:2509.02046`) y **Semenov, Pagliardini & Jaggi (2025)** (*"Benchmarking Optimizers for Large Language Model Pretraining"*, `arXiv:2509.01440`) — establecen un resultado estructural clave para nuestra escala (~100M–210M):

- Los **optimizadores con precondicionamiento matricial** (**Muon**, **SOAP**, **PSGD-Kron**) logran las mayores aceleraciones reales frente a AdamW bien afinado (**~1,3×–1,4×** a escala ~124M–130M, reduciéndose hacia ~1,1× a 1,2B parámetros).
- Los **optimizadores puramente escalares** (NAdamW, Lion, AdEMAMix, MARS-AdamW, Schedule-Free) obtienen mejoras más modestas tras ajuste justo de hiperparámetros (**<1,2×** de media en Wen et al., 2025), aunque algunos (especialmente **MARS**) pueden **combinarse con precondicionamiento matricial** (`MARS-M` / `MARS-Muon`).
- **Factor decisivo del régimen de TPP (tokens/parámetro)**: Wen et al. (2025) muestran que **Muon domina en ratios Chinchilla bajos (1×–4×)**, mientras que **SOAP y PSGD-Kron lo alcanzan o superan en horizontes muy sobreentrenados ($\ge 8\times$–$16\times$ Chinchilla)**. Dado que Minigolfo está en **0,256× Chinchilla (5,1 TPP)**, la ventaja estructural de los métodos de segundo orden con acumulación lenta de curvatura es más difícil de amortizar que a 160–320 TPP.

---

### 1.1 SOAP (*Shampoo with Adam in the Preconditioner's Eigenbasis*)

- **Fuente primaria**: Vyas et al. (2024), *"SOAP: Improving and Stabilizing Shampoo using Adam"*, `arXiv:2409.11321` (ICLR 2025) y repositorio oficial `nikhilvyas/SOAP`.
- **Formulación matemática**: Para una matriz de pesos $W_t \in \mathbb{R}^{m \times n}$ con gradiente $G_t \in \mathbb{R}^{m \times n}$:
  1. Acumulación exponencial de los factores de Kronecker (con $\beta_3 \equiv \text{shampoo\_beta}$):
     $$L_t = \beta_3 L_{t-1} + (1 - \beta_3) G_t G_t^\top, \qquad R_t = \beta_3 R_{t-1} + (1 - \beta_3) G_t^\top G_t$$
  2. Cada $f = \text{precondition\_frequency}$ pasos, se actualiza la base propia ortogonal mediante descomposición espectral (o iteración de potencias + QR en la implementación oficial):
     $$L_t = Q_L \Lambda_L Q_L^\top, \qquad R_t = Q_R \Lambda_R Q_R^\top$$
  3. Rotación del gradiente a la base propia y paso de Adam en esa base:
     $$\tilde{G}_t = Q_L^\top G_t Q_R$$
     $$M_t = \beta_1 M_{t-1} + (1 - \beta_1) \tilde{G}_t, \qquad V_t = \beta_2 V_{t-1} + (1 - \beta_2) \tilde{G}_t^{\odot 2}$$
     $$\Delta_t = Q_L \left( \frac{\hat{M}_t}{\sqrt{\hat{V}_t} + \epsilon} \right) Q_R^\top, \qquad W_{t+1} = W_t - \eta_t (\Delta_t + \lambda W_t)$$
  *(Vyas et al. prueban que Shampoo con exponente $-1/2$ equivale a Adafactor en la base propia de Shampoo; sustituirlo por Adam completo en la base propia estabiliza el optimizador y permite espaciar el recálculo de $Q_L, Q_R$.)*

- **Hiperparámetros clave** (Vyas et al., 2024; `nikhilvyas/SOAP`):
  - `precondition_frequency`: **10** es el punto óptimo reportado. Subirlo a **100** degrada visiblemente la pérdida final porque la base propia queda desfasada respecto a la curvatura local (aunque mucho menos catastróficamente que en Shampoo clásico). En 3.906 pasos, `f=10` implica 390 recálculos QR/eigen.
  - `shampoo_beta` ($\beta_3$): por defecto **0,95** (o igual a `beta2`; en la implementación oficial `shampoo_beta=-1` hereda `beta2`). Con `0.95` la ventana efectiva es de ~20 pasos ($\frac{1}{1-0{,}95}$), adecuada incluso para 3.906 pasos.
  - `betas`: `(0.95, 0.95)` en Vyas et al. (también funcionan `(0.9, 0.95)`).
  - `lr`: ~2×–5× el de AdamW (p. ej. `1.5e-3` a `3e-3` en 100M–360M), con `weight_decay` de `0.01`–`0.1` (desacoplado).
  - `max_precond_dim`: limita qué dimensiones llevan precondicionador completo (las que lo superan pasan a ser diagonales / AdamW o **One-Sided SOAP**).

- **Coste real en VRAM y tiempo de pared para Parámetro Golfo (97,6M)**:
  - *VRAM (estados en fp32)*: AdamW ocupa **781 MB** ($2 \times 97{,}64\text{M} \times 4\text{ B}$). SOAP completo (`max_precond_dim=4096`) almacena $M, V$ + las 4 matrices cuadradas ($L, R, Q_L, Q_R$) por capa:
    - En nuestras 12 capas (`qkv` $2304\times 768$, `proj` $768\times 768$, `up`/`down` $3072\times 768$), los precondicionadores ocupan $12 \times 2 \times (2304^2 + 3072^2 + 3072^2 + 5\cdot 768^2) = 651{,}1\text{M}$ floats = **2,60 GB adicionales** (total **~3,38 GB**, **4,3×** los estados de AdamW y **7,6×** los de NorMuon!).
    - Con **One-Sided SOAP** (`max_precond_dim=1024`, precondicionando solo el lado de tamaño $768$ en `qkv`, `up`, `down`, y ambos lados en `proj`): solo **283 MB adicionales** (total **~1,06 GB**), manteniendo la mayoría de la ganancia.
  - *Tiempo de paso*: Vyas et al. (2024) reportan >40 % menos iteraciones y >35 % menos tiempo de pared que AdamW en 360M/660M con lotes grandes, pero **por paso individual** SOAP añade entre **+15 % y +35 %** de overhead de cómputo (rotaciones $Q_L^\top G Q_R$ en cada paso + QR cada 10 pasos). En un presupuesto **fijo de tokens/pasos (3.906 pasos)**, el overhead por paso penaliza el tiempo de experimento pero **no cuenta en los FLOPs oficiales $6ND$** (siempre que la implementación sea viable en tiempo real).

- **Comparación directa vs Muon / NorMuon en Minigolfo**:
  - En Wen et al. (2025) y Semenov et al. (2025), a escala 124M–210M con presupuestos bajos/Chinchilla, SOAP es competitivo con **Muon base**, pero **NorMuon** (`arXiv:2510.05491`, +11,3 % eficiencia sobre Muon) ya incorpora escalado adaptativo por neurona encima de la ortogonalización espectral, cerrando gran parte de la ventaja de curvatura diagonal en base propia que SOAP tenía sobre Muon plano.
  - **Veredicto para EXP-02**: Merece **una corrida comparativa controlada** (con `max_precond_dim=1024` o `4096`, `precondition_frequency=10`, `shampoo_beta=0.95`, `emb` en AdamW) para verificar empíricamente si SOAP bate el `1,1317` de NorMuon a 5,1 TPP, pero es menos probable que lo supere con holgura que mejoras directas sobre NorMuon.

---

### 1.2 PSGD-Kron (*Preconditioned SGD con Factores de Kronecker sobre Grupos de Lie*)

- **Fuentes primarias**:
  - Xi-Lin Li (2018), *"Preconditioner on Matrix Lie Group for SGD"*, `arXiv:1809.10232`.
  - Xi-Lin Li (2024), *"Stochastic Hessian Fittings with Lie Groups"*, `arXiv:2402.11858`.
  - Evan Walters, Omead Pooladzandi & Xi-Lin Li, repositorio oficial `evanatyourservice/kron_torch` y `psgd_jax`.
- **Por qué destaca tanto en benchmarks de LLMs pequeños**:
  1. **Geometría de Grupo de Lie sin SVD ni inversión explícita**: Factoriza el precondicionador simétrico definido positivo como $P = Q^\top Q$ con estructura de Kronecker $Q = Q_L \otimes Q_R$, donde $Q_L \in \mathbb{R}^{m\times m}$ y $Q_R \in \mathbb{R}^{n\times n}$ viven en el grupo de Lie de matrices **triangulares** (o diagonales en modo de ahorro de memoria). El gradiente precondicionado es simplemente:
     $$\Delta_t = (Q_L^\top Q_L)\, M_t\, (Q_R^\top Q_R)$$
  2. **Objetivo de blanqueo (*whitening*) fuertemente convexo en el grupo de Lie**: En lugar de promediar $GG^\top$ y sacar raíces cuartas inversas (Shampoo/SOAP), PSGD-Kron minimiza el criterio de blanqueo:
     $$c(P) = \mathbb{E}\!\left[\operatorname{tr}(P\, G G^\top + P^{-1})\right]$$
     mediante pasos multiplicativos en el álgebra de Lie ($Q_{t+1} = (I - \mu_Q \mathcal{E}_t) Q_t$, con $\mathcal{E}_t$ proyectado a triangular), lo que **garantiza positividad definida e invertibilidad por construcción**, sin amortiguación ad-hoc ($\epsilon$) ni inestabilidad de `eigh` en fp32/bf16.
  3. **No necesita segundo momento $V$ elemento a elemento** (a diferencia de SOAP y AdamW): el blanqueo de Kronecker absorbe el escalado de curvatura. Por eso en Wen et al. (2025, `arXiv:2509.02046`), **PSGD-Kron empata o supera a SOAP y a Muon en ratios altos de datos/parámetros ($8\times$–$16\times$ Chinchilla)** y destaca por su generalización asintótica y baja sensibilidad a hiperparámetros.
- **Hiperparámetros, coste y trampa específica de los 3.906 pasos**:
  - *Hiperparámetros en `kron_torch`*: `lr` ($\sim 3\times 10^{-4}$ a $1\times 10^{-3}$, escala parecida a AdamW), `b1=0.9` (momentum), `weight_decay=0.1`, `preconditioner_update_probability` (por defecto empieza en `1.0` y decae exponencialmente a `0.03` hacia los ~4.000 pasos), `max_size_triangular=4096` (o `1024`), `memory_save_mode="one_diag"` (o `"smart_one_diag"`).
  - *Coste VRAM en 97,6M*:
    - Full triangular (`max_size_triangular=4096`, `emb` en AdamW): 340 MB (momentum 2D) + 1,30 GB ($Q_L, Q_R$) + 102 MB (`emb`) = **1,74 GB** (la mitad que SOAP completo).
    - Con `memory_save_mode="one_diag"` (triangular en $d=768$, diagonal en $2304/3072$): 340 MB + 142 MB + 102 MB = **~584 MB** (**menos VRAM que AdamW**).
  - *Overhead temporal y particularidad de Minigolfo*: Como el schedule por defecto de `preconditioner_update_probability` mantiene la probabilidad alta durante los primeros ~4.000 pasos, en una corrida de **3.906 pasos** PSGD-Kron pasará casi todo el entrenamiento actualizando el precondicionador con frecuencia alta (coste por paso **~1,3×–1,6×** el de AdamW sin `torch.compile`, menor compilado). Además, el ajuste del precondicionador requiere unos cientos de pasos iniciales para estabilizar las escalas (en el régimen muy corto de 5,1 TPP, Muon/NorMuon arrancan con ortogonalización exacta desde el paso 1 sin período de calentamiento del precondicionador).
  - *Estabilidad*: Muy alta gracias a la parametrización triangular en grupo de Lie y el balanceo periódico de normas entre $Q_L$ y $Q_R$ (`balance_prob=0.01`).
- **Veredicto para EXP-02**: Competidor serio y elegante (especialmente en `one_diag` o `smart_one_diag`), excelente candidato de **Tier 2** para contrastar con NorMuon y SOAP, teniendo presente que su punto fuerte histórico son horizontes largos ($\ge 20$ TPP; aún más relevante para la etapa `golfo` de 2B tokens = 20,5 TPP).

---

### 1.3 MARS (*Make vAriance Reduction Shine*): `MARS-AdamW`, `MARS-M` (`MARS-Muon`) y posible `MARS-NorMuon`

- **Fuentes primarias**:
  - Huizhuo Yuan, Yifeng Liu, Shuang Wu, Xun Zhou & Quanquan Gu (2024/2025), *"MARS: Unleashing the Power of Variance Reduction for Training Large Models"*, `arXiv:2411.10438` (ICML 2025).
  - Yifeng Liu, Angela Yuan & Quanquan Gu (2025), *"MARS-M: When Variance Reduction Meets Matrices"*, `arXiv:2510.21800`, código oficial en `AGI-Arena/MARS/tree/main/MARS_M`.
- **Mecanismo y formulación exacta (`MARS-approx` y `MARS-M-approx`)**:
  - La versión exacta de STORM/MARS requeriría evaluar $\nabla f(x_{t-1}, \xi_t)$ en cada paso (2 pasadas *backward*, duplicando FLOPs). Para evitarlo, ambos papers proponen la versión **`approx`** (coste de **1 sola pasada *backward***, 0 FLOPs extra de modelo), que almacena el gradiente del paso anterior $g_{t-1} = \nabla f(x_{t-1}, \xi_{t-1})$ y construye el gradiente corregido por varianza reducida:
    $$C_t = g_t + \gamma_t \frac{\beta_1}{1 - \beta_1} \left( g_t - g_{t-1} \right)$$
    *(Nótese que con $\beta_1 = 0{,}95$ y $\gamma = 0{,}025$, el coeficiente efectivo es $\gamma \frac{\beta_1}{1-\beta_1} = 0{,}025 \times 19 = 0{,}475$; la corrección añade una extrapolación estilo diferencia finita temporal del gradiente que cancela sesgo de momentum y reduce varianza).*
  - En **`MARS-M-approx`** (Liu, Yuan & Gu, 2025, `arXiv:2510.21800`), para matrices $X_t \in \mathbb{R}^{m \times n}$:
    $$M_t = \beta_1 M_{t-1} + (1 - \beta_1)\,\operatorname{Clip}(C_t, 1)$$
    $$O_t = \operatorname{NewtonSchulz}(M_t)$$
    $$X_{t+1} = X_t - \eta_t \left( 0{,}2 \cdot \sqrt{\max(m, n)}\, O_t + \lambda X_t \right)$$
    Teóricamente mejora la tasa de convergencia a punto estacionario de primer orden de $\tilde{\mathcal{O}}(T^{-1/4})$ (Muon) a **$\tilde{\mathcal{O}}(T^{-1/3})$** (MARS-M).
- **Evidencia empírica concreta a escala ~125M**:
  - En **GPT-2 Small (125M)** sobre OpenWebText (`arXiv:2411.10438`, `AGI-Arena/MARS`), con $\gamma = 0{,}025$ (óptimo en ablación junto con $0{,}05$):
    - **5B tokens**: AdamW `3.193` vs Muon `3.165` vs **MARS-AdamW-approx `3.108`**.
    - **20B tokens**: AdamW `3.024` vs Muon `3.006` vs **MARS-AdamW-approx `2.981`**.
    - **50B tokens**: AdamW `2.885` vs Muon `2.901` vs **MARS-AdamW-approx `2.849`**.
  - En **MARS-M** (`arXiv:2510.21800`) sobre GPT-2 (125M / 355M) en OpenWebText y FineWeb-Edu, **MARS-M supera consistentemente tanto a Muon (Moonlight) como a AdamW** en pérdida de validación y tareas downstream (HellaSwag, SciQ), manteniendo una mejora estable desde el inicio del entrenamiento siempre que $\gamma \ll 1$ ($\gamma \in [0{,}025,\, 0{,}05]$).
- **¿Existe `MARS-NorMuon`?**
  - **No existe aún paper publicado de `MARS-NorMuon`**, pero ambos mecanismos son **estrictamente ortogonales y componibles**:
    - `MARS-M` actúa **antes** de Newton–Schulz (sustituyendo el gradiente $g_t$ que entra al momentum $M_t$ por el estimador con reducción de varianza $C_t = g_t + \gamma \frac{\beta_1}{1-\beta_1}(g_t - g_{t-1})$).
    - `NorMuon` (`arXiv:2510.05491`) actúa **después** de Newton–Schulz (normalizando por fila/neurona $O_t$ con un segundo momento fila a fila $v_t$).
  - **Coste en 97,6M**: solo añade el buffer `last_grad` ($g_{t-1}$) en las matrices 2D: **+340 MB en fp32** (o +170 MB en bf16), llevando el estado total de `MARS-NorMuon` a **~781 MB** (idéntico a AdamW) y **~0 % FLOPs extra de modelo**.
  - **Cautela importante** (Semenov et al., 2025, `arXiv:2509.01440`): MARS muestra sensibilidad en lotes muy pequeños (ruido de gradiente excesivo donde $g_t - g_{t-1}$ amplifica ruido de varianza en lugar de cancelarlo). Nuestro lote global de **128K tokens/paso** es moderado-pequeño (vs 512K–2M tokens de GPT-2/FineWeb), por lo que en EXP-02 conviene barrer valores conservadores de $\gamma \in \{0{,}01,\ 0{,}025,\ 0{,}05\}$ y confirmar que el clipping de $C_t$ está activo.
- **Veredicto para EXP-02**: **`MARS-NorMuon` (con `approx`, $\gamma \in \{0{,}01, 0{,}025, 0{,}05\}$) es la apuesta de mayor valor esperado fuera del Muon puro**, al ser un cambio de ~10 líneas sobre NorMuon con 0 FLOPs extra de forward/backward. `MARS-AdamW` también es interesante para el grupo de **embeddings/1D** (12,9 % del modelo) acoplado a NorMuon.

---

### 1.4 AdEMAMix y Schedule-Free AdamW: ¿aportan ganancia a 3.906 pasos / 5,1 TPP?

#### AdEMAMix (*Better, Faster, Older*)
- **Fuente primaria**: Pagliardini, Ablin & Grangier (2024), *"The AdEMAMix Optimizer: Better, Faster, Older"*, `arXiv:2409.03137` (ICLR 2025).
- **Formulación**: Combina un momentum rápido $m_1$ ($\beta_1 = 0{,}9$) y un momentum ultralento $m_2$ ($\beta_3 = 0{,}9999$):
  $$m_1^{(t)} = \beta_1 m_1^{(t-1)} + (1-\beta_1) g_t, \qquad m_2^{(t)} = \beta_3 m_2^{(t-1)} + (1-\beta_3) g_t$$
  $$\Delta_t = \frac{\hat{m}_1^{(t)} + \alpha(t) m_2^{(t)}}{\sqrt{\hat{v}^{(t)}} + \epsilon}$$
  con rampas $T_\alpha, T_{\beta_3}$ que suelen igualarse a la duración total $T$ (o 50k–100k pasos) para evitar inestabilidad temprana.
- **Análisis cuantitativo para 3.906 pasos**:
  - La vida media efectiva del momentum lento es $t_{1/2} = \frac{\ln 2}{|\ln \beta_3|}$. Para el valor estándar $\beta_3 = 0{,}9999$, $t_{1/2} \approx 6\,931$ pasos y la escala temporal $1/(1-\beta_3) = 10\,000$ pasos: **2,56× más largo que todo el entrenamiento de Minigolfo**.
  - Aunque puede re-escalarse a $\beta_3 = 0{,}999$ ($t_{1/2} \approx 693$ pasos), $\alpha \in [2, 5]$, $T_\alpha = T_{\beta_3} \approx 2000$–$3906$, AdEMAMix sigue siendo un **optimizador escalar** (+50 % VRAM = 1,17 GB). En Semenov et al. (2025, `arXiv:2509.01440`) destaca sobre AdamW especialmente en horizontes largos (donde reduce olvido catastrófico y ahorra hasta ~50 % de tokens), pero en 5,1 TPP un optimizador escalar muy difícilmente cerrará la brecha de **$-0{,}0371$ BPB** que ya tiene NorMuon sobre AdamW.
  - *Excepción interesante*: Probar **AdEMAMix únicamente para el grupo de embeddings** (que tiene gradientes dispersos por token) si sobra presupuesto, aunque en 3.906 pasos el beneficio esperado frente a AdamW con `betas=(0.8, 0.95)` es reducido.

#### Schedule-Free AdamW
- **Fuente primaria**: Defazio et al. (2024), *"The Road Less Scheduled"*, `arXiv:2405.15682` (NeurIPS 2024); seguimiento *ScheduleFree+* (`arXiv:2605.19095`).
- **Formulación**: Elimina el calendario explícito de LR mediante interpolación y promediado continuo de iterados ($z_t$ paso base de AdamW, $x_t$ promedio de Polyak-Ruppert ponderado, $y_t = (1-\beta) z_t + \beta x_t$ punto donde se evalúa el gradiente).
- **Por qué NO es competitivo en Minigolfo (3.906 pasos fijos)**:
  1. Su principal ventaja es el régimen **anytime** (horizonte $T$ desconocido) y entrenamientos largos (p. ej. 1.000 TPP en *ScheduleFree+*). Aquí **$T = 3\,906$ pasos es exactamente conocido de antemano**.
  2. Bajo horizontes ultra-cortos ($<5\,000$ pasos), Schedule-Free AdamW dedica una fracción desproporcionada al warmup y no acumula suficiente recorrido para que el promediado implícito iguale la caída controlada a cero de un decay explícito (Cosine-0 / D2Z / WSD).
  3. Sigue siendo puramente escalar (AdamW), lejos del precondicionamiento matricial de NorMuon.

---

### 1.5 Resumen comparativo de optimizadores en Parámetro Golfo (97,6M, 3.906 pasos)

| Optimizador | Familia | VRAM estados (fp32, 97,6M) | Overhead tiempo/paso vs AdamW | Ventaja a 5,1 TPP (3.906 pasos) | Prioridad EXP-02 |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **AdamW** (baseline) | Escalar | 781 MB | 1,00× | Referencia (`1,1688` BPB) | Control |
| **NorMuon + AdamW** | Matricial + fila | **442 MB** | ~1,05× | Excelente (`1,1317` BPB actual) | **Base a batir** |
| **MARS-NorMuon (approx)** | Matricial + VR | **781 MB** (611 MB bf16) | ~1,06× | **Muy alta** (reduce varianza sin 2º backward; $\tilde{\mathcal{O}}(T^{-1/3})$) | **Tier 1** |
| **SOAP** (`max_dim=1024`) | 2º orden eigenbasis | 1,06 GB (3,38 GB full) | ~1,15×–1,35× | Media-alta (muy fuerte en $\ge 8\times$ Chinchilla; evaluar a 0,26×) | **Tier 2** |
| **PSGD-Kron** (`one_diag`) | 2º orden Lie group | **584 MB** (1,74 GB full) | ~1,20×–1,50× | Media (brilla a $\ge 20$ TPP; mejor candidato para `golfo` 2B) | **Tier 2** |
| **AdEMAMix** | Escalar (dual EMA) | 1,17 GB | ~1,03× | Baja en 3.906 pasos ($\beta_3$ diseñado para $\ge 10^4$ pasos) | **Tier 3 / Descartar** |
| **Schedule-Free AdamW** | Escalar (anytime) | 1,17 GB | ~1,02× | Baja ($T=3906$ es fijo y corto; inferior a decay explícito a 0) | **Descartar** |

---

## 2. Calendarios de LR y Momentum en horizonte corto (3.906 pasos, 500M tokens)

### 2.1 Cosine `floor=0.1` vs `floor=0.0` vs Linear Decay-to-Zero (D2Z)

- **Fuentes primarias**:
  - **Bergsma et al. (2025, Cerebras)**, *"Straight to Zero: Why Linearly Decaying the Learning Rate to Zero Works Best for LLMs"*, `arXiv:2502.15938`.
  - **Hägele et al. (2024, EPFL)**, *"Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations"*, `arXiv:2405.18392`.
  - **Schaipp et al. (2025)**, *"The Surprising Agreement Between Convex Optimization Theory and Learning-Rate Scheduling for Large Model Training"*, `arXiv:2501.18965`.

- **Por qué el `floor=0.1` del baseline oficial deja BPB gratis sobre la mesa**:
  - En `baseline/train.py`, `FLOOR = 0.1` detiene el coseno en $\eta_{\min} = 0{,}1\,\eta_{\max}$. Esta convención histórica (Chinchilla, Hoffmann et al. 2022; Llama 2/3) evita que el modelo «se congele» si luego se continúa el preentrenamiento, pero **deja un ruido estocástico residual del 10 % en los pasos finales** que impide descender al fondo del valle de pérdida (*river valley*, Wen et al. 2024).
  - **Bergsma et al. (2025, `arXiv:2502.15938`)** demuestran que AdamW con weight decay desacoplado actúa como una **media móvil exponencial (EMA) implícita de actualizaciones pasadas** controlada por $\eta_t$. Al decaer **hasta `0.0`** (y en particular con **decaimiento lineal a cero, D2Z**), la ponderación implícita de actualizaciones recientes se uniformiza y promedia el ruido de gradiente al final del entrenamiento:
    - En sus experimentos (610M parámetros), **D2Z a 80 TPP logra menor pérdida que Cosine `floor=0.1` a 200 TPP (~60 % ahorro de cómputo)**.
    - **Cosine `floor=0.0`** mejora sustancialmente a **Cosine `floor=0.1`**, y **Linear D2Z** empata o supera ligeramente a Cosine `floor=0.0` (e incluso supera a WSD en ~0,84 % de pérdida en configuraciones óptimas a 20 TPP).
  - **Interacción con el LR pico**: Al eliminar el suelo (`0.1 → 0.0`), el LR efectivo promedio durante la segunda mitad es menor, por lo que el **LR pico óptimo suele subir ligeramente (~1,15×–1,3×)** respecto al óptimo con `floor=0.1`. Incluso sin retocar el LR pico, bajar `floor` de `0.1` a `0.0` produce una caída limpia en `ck_100` (en los últimos ~500–800 pasos).

---

### 2.2 WSD (*Warmup–Stable–Decay*) en 3.906 pasos: forma, fracción y paradoja de checkpoints

- **Fuentes primarias**:
  - **Hu et al. (2024, MiniCPM)**, `arXiv:2404.06395` (introducción de WSD a gran escala).
  - **Hägele et al. (2024)**, `arXiv:2405.18392` (estudio sistemático de formas y fracciones de cooldown).
  - **Wen et al. (2024)**, *"Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective"*, `arXiv:2410.05192`.
  - **Keller Jordan / comunidad `modded-nanogpt`** (régimen de referencia más cercano a Minigolfo: GPT-2 124M en FineWeb durante ~1.750–3.500 pasos, ~500M–800M tokens).

- **Formas del decay** (para $u = \frac{t - t_{\text{decay}}}{T_{\text{decay}}} \in [0, 1]$, con $\eta_{\min} = 0$):
  1. **`1 - sqrt`** (Hägele et al., 2024):
     $$\eta(u) = \eta_{\max} \cdot \left(1 - \sqrt{u}\right)$$
     Cae rápido al comienzo del cooldown (silenciando pronto las oscilaciones transversales en las paredes del valle) y pasa más pasos explorando suavemente cerca del fondo. En Hägele et al. (2024), **`1 - sqrt` supera consistentemente al decay lineal y al coseno** dentro de WSD, con una brecha creciente al escalar.
  2. **Lineal (Trapezoidal / `modded-nanogpt`)**:
     $$\eta(u) = \eta_{\max} \cdot (1 - u)$$
     Muy robusto, simple y óptimo en cotas de último iterado convexo no suave (Schaipp et al., 2025, `arXiv:2501.18965`). Usado en casi todos los récords de `modded-nanogpt`.
  3. **Coseno en el cooldown**:
     $$\eta(u) = \eta_{\max} \cdot \frac{1 + \cos(\pi u)}{2}$$
     Cae lentamente al inicio del cooldown y demasiado rápido en medio; suele quedar ligeramente por detrás de `1 - sqrt` y lineal en WSD corto.

- **Fracción óptima de decay ($f_{\text{decay}}$) cuando solo hay 3.906 pasos**:
  - **Hägele et al. (2024)** encuentran que en WSD el rendimiento mejora claramente al pasar de **10 % a 20 %**, y **se satura alrededor del 20 %** (30 % da retornos decrecientes en horizontes medianos/largos).
  - **Sin embargo, en horizonte muy corto (~1.750–3.906 pasos, ~5 TPP)**:
    - Con **10 %** (solo **391 pasos**), el cooldown es demasiado abrupto: el modelo apenas tiene tiempo de descender por las paredes del valle y aprovechar el tramo de bajo ruido.
    - En **`modded-nanogpt`** (124M, ~500M–800M tokens, ~1.800–3.500 pasos, idéntico a nuestro régimen), los récords convergen sistemáticamente a **fracciones de warmdown largas: 30 % a 45 %** (en 3.906 pasos: **1.172 a 1.758 pasos**), e incluso Bergsma et al. (2025) muestran que en horizonte fijo conocido el límite extremo (**100 % lineal D2Z** tras el warmup) compite de tú a tú o vence a WSD.
  - **Recomendación concreta de barrido para 3.906 pasos** (todas con `floor=0.0` y `warmup=2%–5%`, es decir 78–195 pasos):
    1. `WSD 1-sqrt` con **$f_{\text{decay}} = 20\%$** (781 pasos, inicio en paso 3.125) y **$f_{\text{decay}} = 30\%$** (1.172 pasos, inicio en paso 2.734).
    2. `Trapezoidal lineal` (estilo `modded-nanogpt`) con **$f_{\text{decay}} = 30\%$–$40\%$** hasta `0.0`.
    3. `Linear D2Z` (warmup 2 % + lineal 98 % hasta `0.0`) y `Cosine floor=0.0` como controles directos frente al `Cosine floor=0.1` actual.

- **Efecto crítico sobre checkpoints intermedios (`ck_050`, `ck_075`) vs final (`ck_100`)**:
  - Según el modelo de **valle fluvial (*River Valley*)** de **Wen et al. (2024, `arXiv:2410.05192`)**, durante la fase estable de WSD el modelo avanza rápidamente a lo largo del eje plano del río, pero **oscila con gran amplitud por las paredes empinadas**, mostrando una pérdida instantánea artificialmente alta.
  - Consecuencia directa en Parámetro Golfo:
    - Con `WSD` ($f_{\text{decay}} = 20\%$): en `ck_050` (paso 1.953) y **`ck_075` (paso 2.930)** el LR sigue al **100 % de $\eta_{\max}$**, mientras que en `Cosine` el LR ya ha bajado al 55 % y 23 % respectivamente. Por tanto, **WSD parecerá mucho peor que Cosine en `ck_050` y `ck_075`**, para luego desplomarse en los últimos 781 pasos y **alcanzar o batir a Cosine en `ck_100`**.
    - **Regla metodológica** (Wen et al., 2025, `arXiv:2509.02046`): **nunca descartar WSD por sus lecturas en `ck_050` o `ck_075`**. Si además queremos buenos `ck_050`/`ck_075` en las tablas intermedias de diagnóstico, se puede evaluar una copia **EMA/LAWA** en esos checkpoints (ver §3).

---

### 2.3 Schedule de Momentum en Muon / NorMuon

- **Fuentes primarias**:
  - `KellerJordan/modded-nanogpt` (Track 1–3 y récords de FineWeb 124M).
  - Li et al. (2025), *"NorMuon: Making Muon more efficient and scalable"*, `arXiv:2510.05491`.
- **Warmup de $\beta_1$ (`0.85 → 0.95`)**:
  - En `modded-nanogpt`, el momentum de Muon sube linealmente de **0,85 a 0,95** durante los primeros **300 pasos** (en Minigolfo 3.906 pasos, **200–300 pasos**, equivalentes al 5 %–8 % del total):
    $$\beta_1(t) = 0{,}85 + 0{,}10 \cdot \min\!\left(\frac{t}{T_{\text{m-warm}}},\, 1\right)$$
  - *Motivo*: Al inicio, las direcciones de gradiente cambian muy rápido; un momentum de 0,95 arrastra direcciones obsoletas antes de la ortogonalización de Newton–Schulz, degradando los primeros cientos de pasos. Bajarlo a 0,85 al inicio estabiliza el arranque y permite usar un LR pico más alto con menos warmup de LR.
- **Cooldown de momentum durante la fase de decay (`0.95 → 0.85`)**:
  - En los récords tardíos de `modded-nanogpt` (p. ej. corridas de ~2.900 pasos), el momentum desciende linealmente de **0,95 a 0,85** durante los últimos **50–200 pasos** (al final del warmdown de LR):
    $$\beta_1(t) = 0{,}95 - 0{,}10 \cdot \frac{t - (T - T_{\text{m-cool}})}{T_{\text{m-cool}}}, \quad t \ge T - T_{\text{m-cool}}$$
  - *Motivo e impacto real*: Reducir la inercia en la cola del decay ayuda a frenar el sobreimpulso (*overshoot*) en el fondo del valle estrecho. Sin embargo, los propios registros de `modded-nanogpt` documentan que la ganancia del cooldown de momentum es **pequeña/marginal** (~0,0005–0,002 nats) comparada con el warmup de momentum y con el propio schedule de LR.
  - **Matiz específico para NorMuon**: En el paper de NorMuon (`arXiv:2510.05491`), la segunda estadística por neurona ($\beta_2$, p. ej. `0.95` o `0.8` según escala/configuración) ya amortigua picos de norma por fila. Conviene verificar en ablación que el warmup `0.85 → 0.95` (y cooldown opcional `0.95 → 0.85` en los últimos 150–200 pasos) se aplique **solo a $\beta_1$**, manteniendo $\beta_2$ constante (`0.95`).

---

### 2.4 LR, `betas` y schedule diferenciados: Grupo 2D (Muon/NorMuon) vs Embeddings/1D (AdamW)

Este punto es **crítico** en Parámetro Golfo por dos peculiaridades de `baseline/model.py`:
1. **`emb.weight` está compartido con la cabeza de salida** (`tie_word_embeddings=True`) y representa el **12,89 %** de todos los parámetros ($16\,384 \times 768$).
2. **Todas las capas lineales tienen `bias=True`** (a diferencia de Llama/`modded-nanogpt`), y los LayerNorms tienen `weight` y `bias`.

| Referencia primaria | LR Grupo 2D (Muon/NorMuon) | LR Embeddings / LM Head (AdamW) | Betas AdamW (emb/1D) | Notas sobre `tied` y `wd` |
| :--- | :--- | :--- | :--- | :--- |
| **Keller Jordan (Muon original)** | `0.02` (escalado por $\sqrt{\max(1, m/n)}$) | `3e-4`–`6e-4` (mismo orden que AdamW baseline) | `(0.9, 0.95)` | Excluye siempre `emb`, `lm_head`, 1D de Muon (entradas dispersas *one-hot*). |
| **`modded-nanogpt`** (124M, **untied**) | `0.025`–`0.05` (Muon/NorMuon) | `emb`: **`0.3`–`0.6`** (!); `lm_head`: **`0.004`–`0.008`**; escalares: `0.04` | **`(0.8, 0.95)`**, `eps=1e-10` | **¡OJO!** Solo permite `lr_emb=0.6` porque `emb` y `lm_head` están **desacoplados** y usan `logit softcap` + RMSNorm. |
| **Moonlight** (`arXiv:2502.16982`) | Mismo LR base que AdamW $\times\ 0{,}2\sqrt{\max(m, n)}$ | Mismo LR base que AdamW (sin el factor $0{,}2\sqrt{\max}$) | `(0.9, 0.95)` | Matching de RMS de actualización ($\approx 0{,}2$) para reutilizar el LR y `wd` de AdamW directamente. |
| **NorMuon** (`arXiv:2510.05491`) | `0.008` (en 1,1B) o escalado tipo Moonlight | AdamW separado en emb/1D | `(0.9, 0.95)` / `(0.95, 0.99)` | Preserva el RMS de actualización por neurona; igual separación estricta 2D vs emb/1D. |

- **Reglas prácticas derivadas para Parámetro Golfo (`tie_word_embeddings=True`)**:
  1. **Ratio de LR entre `emb.weight` y 2D**:
     - Debido al *weight tying*, `emb.weight` recibe gradientes densos de la capa de salida (`lm_head`) **y** gradientes dispersos de la búsqueda de tokens de entrada. Un LR demasiado alto (como el `0.3–0.6` de `modded-nanogpt` untied) **desestabiliza inmediatamente los logits**.
     - Con la convención de Moonlight (`0.2 * sqrt(max(m, n))` aplicada dentro de Muon/NorMuon), el LR efectivo de AdamW en `emb.weight` suele ser óptimo en el rango **1,5×–5× el LR del baseline AdamW** (`1e-3` a `3e-3`), es decir, un ratio $\eta_{\text{AdamW-emb}} / \eta_{\text{Muon-raw}} \approx 0{,}05\text{–}0{,}15$ si $\eta_{\text{Muon-raw}} \approx 0{,}02$, o **~1,5×–3× el LR base unificado** si se usa el escalado de Moonlight.
     - Separar `1D` (sesgos y LayerNorms) con `weight_decay=0.0` y probar si `emb.weight` rinde mejor con **`wd=0.0` o `wd=0.01`** (en vez del `wd=0.1` del baseline, que en `baseline/train.py` se aplica a `emb.weight` porque tiene `dim == 2`!). En horizontes cortos (5,1 TPP), un `wd=0.1` agresivo sobre embeddings compartidos puede frenar la especialización léxica.
  2. **`betas=(0.8, 0.95)` vs `(0.9, 0.95)` en el grupo AdamW (embeddings/1D)**:
     - En 3.906 pasos con embeddings compartidos, **`betas=(0.8, 0.95)`** (con `eps=1e-8` o `1e-10`) reduce la inercia del primer momento de 10 pasos a 5 pasos, permitiendo que los embeddings se adapten el doble de rápido a los cambios de representación acelerados que produce NorMuon en los bloques internos (evitando que los embeddings se conviertan en el cuello de botella del modelo!). Es una ablación de coste cero muy recomendada en EXP-02.
  3. **Schedule sincronizado vs desfasado**:
     - Mantener el mismo punto de inicio de decay (y `floor=0.0`) para ambos grupos; solo el warmup puede ser más corto o incluso nulo en Muon si se usa warmup de momentum `0.85 → 0.95`, mientras que el grupo AdamW (`emb`+1D) se beneficia de mantener un warmup lineal de 2 %–3 % (78–120 pasos).

---

## 3. Promediado de pesos (0 FLOPs extra de entrenamiento)

- **Fuentes primarias**:
  - **Kaddour (2022)** (*LAWA*, `arXiv:2209.14981`) y **Sanyal, Kaddour et al. (2023)**, *"Early Weight Averaging meets High Learning Rates for LLM Pre-training"*, `arXiv:2306.03241`.
  - **Sandler et al. (2023)**, *"Training trajectories, mini-batch losses and the curious role of the learning rate"*, `arXiv:2301.07720` (equivalencia matemática entre decay de LR y promediado de pesos).
  - **Busbridge et al. (2023)**, *"How to Scale Your EMA"*, `arXiv:2307.13813` (regla de escala $\gamma_{\text{ema}}^\kappa$ al cambiar el tamaño de lote).
  - **Hägele et al. (2024)**, `arXiv:2405.18392` (SWA sobre fase estable de WSD como sustituto del cooldown).
  - **Li et al. / ByteDance Seed (2025)**, *"Model Merging in Pre-training of Large Language Models"* (**PMA**), `arXiv:2505.12082`.
  - **Tian, Wang, Zhao et al. (2025)**, *"WSM: Decay-Free Learning Rate Schedule via Checkpoint Merging for LLM Pre-training"*, `arXiv:2507.17634`.

### 3.1 Formulación y coste
- **EMA online**: $\bar{\theta}_t = \gamma_{\text{ema}} \bar{\theta}_{t-1} + (1 - \gamma_{\text{ema}}) \theta_t$ (con corrección de sesgo $\hat{\theta}_t = \bar{\theta}_t / (1 - \gamma_{\text{ema}}^t)$). Cero FLOPs de entrenamiento; ocupa 1 copia de pesos (390 MB en fp32 en GPU o en RAM de CPU si se actualiza cada $k$ pasos).
- **LAWA / SWA / PMA (ventana deslizante)**: Promedio simple o ponderado de los últimos $K$ checkpoints guardados cada $s$ pasos durante una duración de fusión $W = K \cdot s$:
  $$\bar{\theta}_{\text{LAWA}} = \frac{1}{K} \sum_{j=0}^{K-1} \theta_{t - j s}$$
  Cero coste en VRAM durante el entrenamiento (solo disco temporal o buffer en RAM). Tian et al. (2025, WSM) demuestran que el hiperparámetro dominante es la **duración total de la ventana $W$**, mientras que la diferencia entre pesos uniformes (SWA/LAWA), lineales (WMA) y exponenciales (EMA) es pequeña cuando $W$ está bien ajustado.

### 3.2 ¿Cuándo gana BPB real y cuándo sobra o perjudica?

| Régimen del schedule | Efecto de EMA / SWA / LAWA | Explicación mecanística (River Valley / Sandler / Hägele / PMA) |
| :--- | :--- | :--- |
| **Fase estable de WSD** (p. ej. `ck_050`, `ck_075` antes del cooldown) o **WSM decay-free** | **Ganancia grande y garantizada** (emula casi todo un cooldown sin gastar pasos en bajar el LR) | Con LR constante alto, $\theta_t$ rebota entre las paredes del valle fluvial. Promediar checkpoints cancela la componente transversal y proyecta $\bar{\theta}$ al fondo del río (Wen et al., 2024; Hägele et al., 2024; PMA 2025; WSM 2025). |
| **Cosine con `floor=0.1`** (como el baseline actual) | **Ganancia moderada y consistente** | Al frenar el decay en 10 % del LR pico, aún queda oscilación térmica al final; EMA/LAWA elimina ese ruido residual. |
| **Decay limpio hasta `floor=0.0`** (Cosine-0, Linear D2Z, WSD `1-sqrt` a 0) — **ventana ancha / EMA lento** (p. ej. $\gamma_{\text{ema}} = 0{,}999$) | **PERJUDICA el BPB final** | Cuando $\eta_t \to 0$, el modelo ya descendió al fondo del valle y los pesos apenas oscilan. Un EMA con vida media larga ($t_{1/2} \approx 693$ pasos) **arrastra $\bar{\theta}_T$ hacia atrás**, mezclándolo con checkpoints ruidosos de pasos anteriores donde el LR era alto. |
| **Decay limpio hasta `floor=0.0`** — **ventana muy estrecha / EMA rápido** (p. ej. $\gamma_{\text{ema}} \in [0{,}95, 0{,}98]$ o LAWA sobre los últimos 5–15 % del decay) | **Neutro o micro-ganancia ($\le 0{,}001\text{–}0{,}003$ BPB)** | Suaviza únicamente el ruido residual de los últimos lotes antes de llegar a 0, sin sesgo de arrastre. |

### 3.3 Calibración concreta para 3.906 pasos (evaluación gratuita dual)
Dado que mantener una copia de pesos EMA/LAWA en paralelo **no altera la trayectoria de entrenamiento** y consume **0 FLOPs de entrenamiento**:
1. **Para WSD + checkpoints intermedios (`ck_050`, `ck_075`)**: guardar un promedio móvil de ventana $W \approx 300\text{–}500$ pasos (p. ej. 10 snapshots cada 40 pasos, o EMA con $\gamma_{\text{ema}} = 0{,}995 \implies t_{1/2} \approx 138$ pasos) produce checkpoints intermedios con BPB comparable o superior a Cosine sin perjudicar la trayectoria principal.
2. **Para `ck_100` con decay a `0.0`**: evaluar **siempre en paralelo** el checkpoint crudo $\theta_{3906}$ frente a un LAWA estrecho sobre la cola del decay (últimos 150–300 pasos, p. ej. 8–10 snapshots cada 20–30 pasos) y/o un EMA rápido ($\gamma_{\text{ema}} \in \{0{,}95, 0{,}98\}$, $t_{1/2} \in \{14, 34\}$ pasos). Conservar la versión con mejor BPB de validación (esperable: el peso crudo o el EMA/LAWA muy estrecho empatarán o ganarán por ~0,001–0,002 BPB; nunca usar $\gamma_{\text{ema}} \ge 0{,}999$ sobre un decay a 0 en 3.906 pasos).
3. **Alternativa experimental WSM (*Warmup-Stable-Merge*)**: Una corrida con LR constante (sin decay) + fusión de los últimos $W \in \{600, 1000, 1500\}$ pasos (Tian et al., 2025, `arXiv:2507.17634`) permite comprobar si el *decay sintético* bate al decay real a 5,1 TPP.

---

## 4. Plan de ablaciones priorizado para EXP-02 (sobre la referencia `NorMuon 1,1317`)

Ordenado por **impacto esperado en `ck_100` BPB / coste de implementación**:

### Tier 1 — Victorias de altísima probabilidad (0 FLOPs extra, cambios pequeños sobre NorMuon)
1. **Quitar el suelo del 10 % (`floor=0.1 → 0.0`) y comparar schedules a cero**:
   - Probar sobre NorMuon: (a) `Cosine floor=0.0`, (b) `WSD 1-sqrt` ($f_{\text{decay}} = 20\%$ y $30\%$ a `0.0`), (c) `Trapezoidal lineal` ($f_{\text{decay}} = 35\%$ a `0.0`), (d) `Linear D2Z` (warmup 2 % + lineal 98 % a `0.0`). Re-ajustar el LR pico (+15 %–30 % al pasar a `floor=0.0`).
2. **Desacoplar hiperparámetros del grupo `emb.weight` (tied) + 1D (AdamW)**:
   - Probar `betas=(0.8, 0.95)` vs `(0.9, 0.95)`, `wd_emb ∈ {0.0, 0.01}` (vs `0.1` actual), y barrido independiente de `lr_emb` (1,5×–4× el LR baseline de AdamW).
3. **Momentum warmup en NorMuon**:
   - Rampa lineal de $\beta_1$: `0.85 → 0.95` en los primeros 250 pasos (y test opcional de cooldown `0.95 → 0.85` en los últimos 150 pasos).
4. **`MARS-NorMuon (approx)`**:
   - Añadir la corrección de varianza reducida $C_t = g_t + \gamma \frac{\beta_1}{1-\beta_1}(g_t - g_{t-1})$ (con clipping de norma 1 y $\gamma \in \{0{,}01,\ 0{,}025,\ 0{,}05\}$) antes del buffer de momentum de NorMuon. Opcionalmente activar `MARS-AdamW-approx` también en `emb.weight`.

### Tier 2 — Competidores estructurales de segundo orden y promediado post-hoc
5. **Evaluación dual de LAWA/EMA en la cola (0 FLOPs extra)**:
   - Guardar ~10 snapshots en los últimos 300 pasos de los mejores runs de Tier 1 y evaluar LAWA estrecho (ventanas de 100, 200 y 300 pasos) vs checkpoint final crudo; y evaluar una copia EMA ($\gamma = 0{,}995$) en `ck_050`/`ck_075` de WSD.
6. **SOAP (`max_precond_dim=1024`, `precondition_frequency=10`, `shampoo_beta=0.95`, `floor=0.0`)**:
   - Corrida de referencia contra el mejor NorMuon/MARS-NorMuon para medir si la base propia de Kronecker aporta algo adicional a 5,1 TPP.
7. **PSGD-Kron (`kron_torch`, `memory_save_mode="one_diag"`, `floor=0.0`)**:
   - Evaluar con `preconditioner_update_probability` ajustado a horizonte corto (p. ej. decay de `1.0 → 0.05` en 1.500 pasos). Especialmente valioso dejarlo validado de cara a la etapa `golfo` (2B tokens = 20,5 TPP), donde Wen et al. (2025) muestran que Kron/SOAP ganan terreno frente a Muon.

### Tier 3 — Baja prioridad / descartados para Minigolfo (5,1 TPP)
- **AdEMAMix** y **Schedule-Free AdamW**: ambos son escalares y están diseñados para horizontes largos o desconocidos; no justifican presupuesto de GPU prioritario en una corrida fija de 3.906 pasos frente a los métodos matriciales anteriores.

---

## 5. Referencias primarias

1. **Vyas et al. (2024)** — *SOAP: Improving and Stabilizing Shampoo using Adam*, [`arXiv:2409.11321`](https://arxiv.org/abs/2409.11321), repo [`nikhilvyas/SOAP`](https://github.com/nikhilvyas/SOAP).
2. **Li, X.-L. (2018)** — *Preconditioner on Matrix Lie Group for SGD*, [`arXiv:1809.10232`](https://arxiv.org/abs/1809.10232).
3. **Li, X.-L. (2024)** — *Stochastic Hessian Fittings with Lie Groups*, [`arXiv:2402.11858`](https://arxiv.org/abs/2402.11858); implementación oficial [`evanatyourservice/kron_torch`](https://github.com/evanatyourservice/kron_torch).
4. **Yuan et al. (2024)** — *MARS: Unleashing the Power of Variance Reduction for Training Large Models*, [`arXiv:2411.10438`](https://arxiv.org/abs/2411.10438) (ICML 2025), repo [`AGI-Arena/MARS`](https://github.com/AGI-Arena/MARS).
5. **Liu, Yuan & Gu (2025)** — *MARS-M: When Variance Reduction Meets Matrices*, [`arXiv:2510.21800`](https://arxiv.org/abs/2510.21800).
6. **Li et al. (2025)** — *NorMuon: Making Muon more efficient and scalable*, [`arXiv:2510.05491`](https://arxiv.org/abs/2510.05491), repo [`zichongli5/NorMuon`](https://github.com/zichongli5/NorMuon).
7. **Liu et al. (2025, Moonshot AI)** — *Muon is Scalable for LLM Training (Moonlight)*, [`arXiv:2502.16982`](https://arxiv.org/abs/2502.16982).
8. **Jordan, K. et al. (2024–2025)** — *Muon optimizer & `modded-nanogpt`*, repo [`KellerJordan/modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt).
9. **Wen et al. (2025)** — *Fantastic Pretraining Optimizers and Where to Find Them*, [`arXiv:2509.02046`](https://arxiv.org/abs/2509.02046).
10. **Semenov, Pagliardini & Jaggi (2025)** — *Benchmarking Optimizers for Large Language Model Pretraining*, [`arXiv:2509.01440`](https://arxiv.org/abs/2509.01440).
11. **Pagliardini, Ablin & Grangier (2024)** — *The AdEMAMix Optimizer: Better, Faster, Older*, [`arXiv:2409.03137`](https://arxiv.org/abs/2409.03137).
12. **Defazio et al. (2024)** — *The Road Less Scheduled (Schedule-Free)*, [`arXiv:2405.15682`](https://arxiv.org/abs/2405.15682) (NeurIPS 2024); seguimiento *ScheduleFree+* ([`arXiv:2605.19095`](https://arxiv.org/abs/2605.19095)).
13. **Bergsma et al. (2025, Cerebras)** — *Straight to Zero: Why Linearly Decaying the Learning Rate to Zero Works Best for LLMs*, [`arXiv:2502.15938`](https://arxiv.org/abs/2502.15938).
14. **Hägele et al. (2024, EPFL)** — *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*, [`arXiv:2405.18392`](https://arxiv.org/abs/2405.18392).
15. **Hu et al. (2024, MiniCPM)** — *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies*, [`arXiv:2404.06395`](https://arxiv.org/abs/2404.06395).
16. **Wen et al. (2024)** — *Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective*, [`arXiv:2410.05192`](https://arxiv.org/abs/2410.05192).
17. **Schaipp et al. (2025)** — *The Surprising Agreement Between Convex Optimization Theory and Learning-Rate Scheduling for Large Model Training*, [`arXiv:2501.18965`](https://arxiv.org/abs/2501.18965).
18. **Sanyal, Kaddour et al. (2023)** — *Early Weight Averaging meets High Learning Rates for LLM Pre-training*, [`arXiv:2306.03241`](https://arxiv.org/abs/2306.03241); **Kaddour (2022)**, [`arXiv:2209.14981`](https://arxiv.org/abs/2209.14981).
19. **Sandler et al. (2023)** — *Training trajectories, mini-batch losses and the curious role of the learning rate*, [`arXiv:2301.07720`](https://arxiv.org/abs/2301.07720).
20. **Busbridge et al. (2023)** — *How to Scale Your EMA*, [`arXiv:2307.13813`](https://arxiv.org/abs/2307.13813) (NeurIPS 2023).
21. **Li et al. (2025, ByteDance Seed)** — *Model Merging in Pre-training of Large Language Models (PMA)*, [`arXiv:2505.12082`](https://arxiv.org/abs/2505.12082).
22. **Tian, Wang, Zhao et al. (2025)** — *WSM: Decay-Free Learning Rate Schedule via Checkpoint Merging for LLM Pre-training*, [`arXiv:2507.17634`](https://arxiv.org/abs/2507.17634).
