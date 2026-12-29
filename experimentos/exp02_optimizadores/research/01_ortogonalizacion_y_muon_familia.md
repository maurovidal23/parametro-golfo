# Investigación 1: Ortogonalización Matricial y Familia Muon / NorMuon (EXP-02)

> **Ámbito**: Optimización sobre el baseline oficial de **Parámetro Golfo** ([baseline/model.py](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/model.py) y [baseline/train.py](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/train.py)): GPT denso estilo GPT-NeoX de **97.638.912 parámetros** (`12L × 768d`, MHA 12 cabezas `head_dim=64`, `qkv` fusionado `2304×768` en orden `[Q|K|V]`, sin QK-Norm, con biases en todas las proyecciones lineales, GELU, `emb.weight` compartido `16384×768`), presupuesto minigolfo de **500M tokens = 3.906 pasos** con lote `128 × 1.000`.
>
> **Referencias conocidas en minigolfo**:
> - Baseline oficial (AdamW): **1,1688 BPB** ponderado.
> - Muon (compañero): **1,1389 BPB** (−2,56 %).
> - NorMuon (compañero): **1,1317 BPB** (−3,17 %).

---

## 1. NorMuon exacto (Li et al. y variantes de implementación)

### 1.1 Motivación geométrica: por qué Muon produce normas de fila desbalanceadas

Dado un parámetro matricial $\mathbf{W}_t \in \mathbb{R}^{m \times n}$ (en PyTorch `nn.Linear(in_features=n, out_features=m)` tiene $m$ filas = neuronas de salida y $n$ columnas = entradas), Muon ortogonaliza el momento $\mathbf{M}_t \in \mathbb{R}^{m \times n}$ aproximando su **factor polar** $\mathbf{O}_t = \mathbf{U}_t \mathbf{V}_t^\top$ (donde $\mathbf{M}_t = \mathbf{U}_t \mathbf{\Sigma}_t \mathbf{V}_t^\top$ es la SVD reducida):

- Si $m = n$ (matriz cuadrada, p. ej. `proj.weight` $768 \times 768$): $\mathbf{O}_t$ es ortogonal, luego **todas sus filas y todas sus columnas tienen norma $\ell_2$ igual a $1$**.
- Si $m > n$ (**matriz alta**, p. ej. `up.weight` $3072 \times 768$ o `qkv.weight` fusionado $2304 \times 768$): $\mathbf{O}_t^\top \mathbf{O}_t = \mathbf{I}_n$ (columnas ortonormales), pero $\mathbf{O}_t \mathbf{O}_t^\top = \mathbf{U}_t \mathbf{U}_t^\top \neq \mathbf{I}_m$. La norma al cuadrado de la fila $i$ es $\|\mathbf{O}_{t, i,:}\|_2^2 = \|\mathbf{U}_{t, i,:}\|_2^2$, es decir, el **leverage score** de la neurona $i$ (con promedio $n/m$, pero rango $[0, 1]$). En entrenamiento de LLMs, Li et al. ([arXiv:2510.05491](https://arxiv.org/abs/2510.05491)) y Dewulf et al. ([arXiv:2606.27715](https://arxiv.org/abs/2606.27715)) muestran que estas normas por fila se vuelven fuertemente heterogéneas: unas pocas neuronas dominan el paso y otras reciben actualizaciones persistentemente diminutas (*neuron death*).
- Si $m < n$ (**matriz ancha**, p. ej. `down.weight` $768 \times 3072$): ocurre lo dual. $\mathbf{O}_t \mathbf{O}_t^\top = \mathbf{I}_m$ (todas las filas ya tienen norma $1$), pero las **columnas** tienen norma al cuadrado $\|\mathbf{O}_{t, :, j}\|_2^2 = \|\mathbf{V}_{t, j,:}\|_2^2 \in [0, 1]$ con media $m/n$.

### 1.2 Algoritmo 1 exacto de NorMuon (Li et al., arXiv:2510.05491)

En **NorMuon: Making Muon more efficient and scalable** (Li et al., oct. 2025, [arXiv:2510.05491](https://arxiv.org/abs/2510.05491); repo oficial [zichongli5/NorMuon](https://github.com/zichongli5/NorMuon)), el **Algoritmo 1** para una matriz $\mathbf{W}_t \in \mathbb{R}^{m \times n}$ con gradiente $\mathbf{G}_t$ es:

1. **Primer momento** (en código suele usarse variante Nesterov, `nesterov=True`, igual que en Muon):
   $$\mathbf{M}_t = \beta_1 \mathbf{M}_{t-1} + (1 - \beta_1)\mathbf{G}_t \qquad (\text{o con Nesterov: } \widetilde{\mathbf{M}}_t = \beta_1 \mathbf{M}_t + (1 - \beta_1)\mathbf{G}_t)$$
2. **Ortogonalización** (5 iteraciones de Newton–Schulz o Polar Express):
   $$\mathbf{O}_t = \operatorname{Orth}_T(\mathbf{M}_t)$$
3. **Segundo momento por neurona — SIEMPRE SOBRE $\mathbf{O}_t$ (DESPUÉS de ortogonalizar)**:
   $$\mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2)\,\operatorname{mean}_{\text{cols}}(\mathbf{O}_t \odot \mathbf{O}_t) \in \mathbb{R}^{m \times 1}$$
   > **¿Por qué después de ortogonalizar y no antes?** Si se normalizaran las filas antes de Newton–Schulz, el operador polar volvería a proyectar la matriz sobre el conjunto de matrices semiorgogonales $\mathbf{U}\mathbf{V}^\top$, reintroduciendo leverage scores desiguales en las filas. Calcular $\mathbf{v}_t$ sobre $\mathbf{O}_t^2$ corrige exactamente la varianza residual por neurona tras el precondicionamiento espectral, y añade solo $O(m)$ de memoria (en vez de $O(mn)$ como AdamW, ahorrando ~50 % de memoria de estado de optimizador).
4. **Expansión y normalización por neurona**:
   $$\mathbf{V}_t = \operatorname{ExpandRows}(\mathbf{v}_t) \in \mathbb{R}^{m \times n}, \qquad \widehat{\mathbf{O}}_t = \mathbf{O}_t \oslash \left(\sqrt{\mathbf{V}_t} + \varepsilon\right)$$
5. **Reescalado global con preservación de RMS (estilo Moonlight)**:
   $$\hat{\eta}_t = 0.2\,\eta_t\,\frac{\sqrt{mn}}{\|\widehat{\mathbf{O}}_t\|_F}$$
   Obsérvese que $\frac{\sqrt{mn}}{\|\widehat{\mathbf{O}}_t\|_F} \widehat{\mathbf{O}}_t$ tiene exactamente $\operatorname{RMS} = 1$, por lo que $\hat{\eta}_t \widehat{\mathbf{O}}_t$ tiene exactamente $\operatorname{RMS} = 0.2\,\eta_t$ (igual que AdamW empíricamente), absorbiendo cualquier deriva de escala causada por $\oslash(\sqrt{\mathbf{V}_t} + \varepsilon)$.
6. **Actualización con weight decay desacoplado**:
   $$\mathbf{W}_{t+1} = \mathbf{W}_t - \eta_t \lambda \mathbf{W}_t - \hat{\eta}_t \widehat{\mathbf{O}}_t$$

### 1.3 Diferencias cruciales de implementación: Paper (`arXiv:2510.05491`) vs `modded-nanogpt` / Karpathy vs `U-NorMuon`

Al revisar las fuentes primarias aparecen **tres variantes concretas** sobre el eje de reducción (`m < n` vs `m > n`) y la preservación de norma. Es fundamental distinguirlas para diseñar ablaciones limpias:

| Aspecto | Paper NorMuon (`arXiv:2510.05491`) | `modded-nanogpt` / Karpathy (`autoresearch`, `nanochat`) | `U-NorMuon` (`arXiv:2606.27715`) |
|---|---|---|---|
| **Eje de reducción (`red_dim`)** | Siempre filas (`dim=-1`, `mean_cols`) → vector `(m, 1)` | **Adaptativo por forma**: `red_dim = -1` si `m >= n` (vector `(m, 1)`), `red_dim = -2` si `m < n` (vector `(1, n)`). Siempre normaliza el **eje largo** (`max(m, n)`), que es el eje no ortonormal de $\mathbf{O}_t$. | **Solo matrices altas ($m > n$)** sobre filas (`dim=-1`); matrices cuadradas y anchas usan Muon puro. |
| **Memoria de estado $v_t$** | EMA con $\beta_2 = 0.95$ | EMA con $\beta_2 = 0.95$ (`second_momentum_buffer.lerp_(v_mean, 1 - beta2)`) | **Sin estado** (stateless): normaliza directamente las filas de $\mathbf{O}_t$ en cada paso a norma objetivo $\sqrt{n/m}$. |
| **Fórmula de preservación de norma** | Fuerza $\operatorname{RMS}(\text{update}) = 0.2\,\eta$ mediante $\hat{\eta} = 0.2\,\eta\,\frac{\sqrt{mn}}{\|\widehat{\mathbf{O}}_t\|_F}$ | **Preserva la norma Frobenius exacta de $\mathbf{O}_t$**: multiplica $\widehat{\mathbf{O}}_t$ por $\frac{\|\mathbf{O}_t\|_F}{\|\widehat{\mathbf{O}}_t\|_F}$, y luego aplica `lr * sqrt(max(1, m/n))` (Keller Jordan). | Por construcción, si cada una de las $m$ filas tiene norma $\sqrt{n/m}$, $\|\widehat{\mathbf{O}}_t\|_F = \sqrt{n} = \|\mathbf{O}_t\|_F$ exactamente. |
| **Estabilidad numérica (`eps`)** | $\sqrt{\mathbf{V}_t} + \varepsilon$ ($\varepsilon = 10^{-8}$) | `step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt_()` y `v_norm_new.clamp_min_(1e-10)` | `row_norm.clamp_min(1e-8)` |

La función exacta de reducción de varianza con preservación de norma usada en `modded-nanogpt` / `nanochat` / `autoresearch` (derivada del repo oficial y fusionada para `torch.compile`) es:

```python
# v_chunk = O_t (post-ortogonalización), red_dim = -1 si m >= n else -2
v_mean = v_chunk.float().square().mean(dim=red_dim, keepdim=True)
red_dim_size = v_chunk.size(red_dim)
v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size).sqrt()

second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()

v_norm_new = ((v_mean * red_dim_size) * step_size.float().square()).sum(dim=(-2, -1), keepdim=True).sqrt()
final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
O_hat = v_chunk * final_scale.type_as(v_chunk)
```

> **Matiz importante en `baseline/model.py`**: en nuestro modelo solo hay **una** matriz ancha por bloque (`down.weight`, $768 \times 3072$). Con `dim=-1` fijo (paper), `down.weight` ya tiene filas casi ortonormales ($\|\mathbf{O}_{t,i,:}\|_2 \approx 1$), por lo que el buffer por fila apenas actúa; con `red_dim=-2` (`modded-nanogpt`), normaliza las **3.072 neuronas de entrada** (columnas de `down.weight`), que son exactamente las mismas 3.072 neuronas ocultas del MLP que las filas de `up.weight`. Probar `red_dim` adaptativo frente a `dim=-1` fijo es una ablación limpia y directa.

### 1.4 Escalado de aspect ratio: comparación matemática exacta en `baseline/model.py`

Para una matriz ortogonalizada exacta $\mathbf{O} \in \mathbb{R}^{m \times n}$:
$$\|\mathbf{O}\|_2 = 1, \qquad \|\mathbf{O}\|_F = \sqrt{\min(m, n)}, \qquad \operatorname{RMS}(\mathbf{O}) = \frac{\|\mathbf{O}\|_F}{\sqrt{mn}} = \frac{1}{\sqrt{\max(m, n)}}$$

Existen **tres convenciones** de escalado $\alpha(m, n)$ en la literatura:

1. **Keller Jordan (`KellerJordan/Muon`, `modded-nanogpt`)**:
   $$\alpha_{\text{KJ}}(m, n) = \sqrt{\max\!\left(1,\; \frac{m}{n}\right)}$$
   Escala las matrices altas para que el cambio en norma de activación no decaiga, evitando reducir el paso en matrices anchas (`max(1, ...)`). Se usa con `lr` propios de Muon ($\eta \approx 0.02\text{--}0.05$).
2. **Moonlight / NorMuon paper (Liu et al., [arXiv:2502.16982](https://arxiv.org/abs/2502.16982); Li et al., [arXiv:2510.05491](https://arxiv.org/abs/2510.05491))**:
   $$\alpha_{\text{ML}}(m, n) = 0.2 \sqrt{\max(m, n)} \quad \Longleftrightarrow \quad \operatorname{RMS}(\alpha_{\text{ML}}\,\mathbf{O}) = 0.2$$
   Iguala el RMS por entrada al de AdamW ($\approx 0.2$), permitiendo **reutilizar el mismo `lr` y `weight_decay` de AdamW** (p. ej. $\eta \in [6\times 10^{-4},\; 3\times 10^{-3}]$). Nota: en NorMuon con $\widehat{\mathbf{O}}_t$, la fórmula $\hat{\eta} = 0.2\,\eta\,\sqrt{mn}/\|\widehat{\mathbf{O}}_t\|_F$ garantiza exactamente este mismo RMS $= 0.2\,\eta$ tras la normalización por fila.
3. **Espectral / $\mu$P-Modular Norm (Bernstein & Newhouse, [arXiv:2410.21265](https://arxiv.org/abs/2410.21265); Scion, [arXiv:2502.07529](https://arxiv.org/abs/2502.07529))**:
   $$\alpha_{\text{spec}}(m, n) = \sqrt{\frac{m}{n}}$$
   Asegura $\|\Delta \mathbf{W}\,\mathbf{x}\|_{\text{RMS}} = \Theta(\eta \|\mathbf{x}\|_{\text{RMS}})$ tanto en capas expansivas (`up`, factor $2.0$) como contractivas (`down`, factor $0.5$).

Evaluación numérica exacta sobre las matrices 2D de [baseline/model.py](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/model.py):

| Capa en `baseline/model.py` | Forma $(m \times n)$ | $\|\mathbf{O}\|_F$ | $\alpha_{\text{KJ}} = \sqrt{\max(1, m/n)}$ | $\alpha_{\text{spec}} = \sqrt{m/n}$ | $\alpha_{\text{ML}} = 0.2\sqrt{\max(m, n)}$ | Ratio $\alpha_{\text{ML}} / \alpha_{\text{KJ}}$ |
|---|---:|---:|---:|---:|---:|---:|
| `qkv.weight` (**fusionada**) | $2304 \times 768$ | $27.71$ | **$1.7321$** ($\sqrt{3}$) | $1.7321$ | **$9.6000$** | $5.5426$ |
| `q`, `k`, `v` (**separadas**) | $3 \times (768 \times 768)$ | $27.71$ | **$1.0000$** | $1.0000$ | **$5.5426$** | $5.5426$ |
| `proj.weight` | $768 \times 768$ | $27.71$ | $1.0000$ | $1.0000$ | $5.5426$ | $5.5426$ |
| `up.weight` | $3072 \times 768$ | $27.71$ | $2.0000$ | $2.0000$ | $11.0851$ | $5.5426$ |
| `down.weight` | $768 \times 3072$ | $27.71$ | $1.0000$ | $0.5000$ | **$11.0851$** | **$11.0851$** |

> **Observación crítica de la tabla**: entre `up.weight` y `down.weight`, el escalado **Moonlight** les asigna **el mismo paso efectivo** ($11.085$), **Keller Jordan** da $2\times$ más paso a `up` que a `down` ($2.0$ vs $1.0$), y **Spectral/$\mu$P** da $4\times$ más paso a `up` que a `down` ($2.0$ vs $0.5$). Además, convertir $\eta_{\text{ML}}$ a $\eta_{\text{KJ}}$ en `d=768` equivale aproximadamente a $\eta_{\text{KJ}} \approx 5.54\,\eta_{\text{ML}}$ (salvo el factor $2\times$ en `down.weight`).

### 1.5 Hiperparámetros y resultados empíricos reportados de NorMuon

Fuentes: Li et al. ([arXiv:2510.05491](https://arxiv.org/abs/2510.05491), Tabla 1 y Apéndice C) y `modded-nanogpt`:

- **Momento**: $\beta_1 = 0.95$ (Nesterov `True`), $\beta_2 = 0.95$. En `modded-nanogpt`, $\beta_1$ hace warmup lineal `0.85 → 0.95` en los primeros ~300 pasos (y cooldown en los últimos pasos).
- **Learning rate**:
  - En escala Moonlight (`0.2 * sqrt(max(m, n))` o `0.2 * sqrt(mn) / ||O_hat||_F`): comparable al LR de AdamW (en [arXiv:2510.05491](https://arxiv.org/abs/2510.05491) en SlimPajama 1.1B/5.4B se reutiliza el régimen de AdamW; en el Apéndice C con `modded-nanogpt` 124M/350M reportan `lr = 3.6e-4` con `beta1 ∈ {0.9, 0.95}`, `beta2 = 0.95`, mientras AdamW usa `3.6e-3`).
  - En escala Keller Jordan (`sqrt(max(1, m/n))`): típicamente $\eta_{\text{Muon}} \in [0.015,\; 0.05]$ (en `modded-nanogpt` 124M: `0.02`–`0.05`), con AdamW aparte para embeddings (`lr ≈ 3e-3`–`6e-3` o `0.6` si desacoplado sin tie) y 1D/LN/biases (`lr ≈ 6e-4`–`3e-3`).
- **Weight decay**: desacoplado $\lambda = 0.1$ (en escala Moonlight) o $\lambda \in [0.01,\; 0.05]$ en escala Keller Jordan (ya que $\eta_{\text{KJ}}$ es ~5–30× mayor, el decaimiento por paso $\eta \lambda$ debe mantenerse razonable: $\eta \lambda \approx 10^{-4}\text{--}10^{-3}$). En `modded-nanogpt` moderno se sustituye por **Cautious Weight Decay** (§4.1).
- **Resultados empíricos del paper** ([arXiv:2510.05491](https://arxiv.org/abs/2510.05491)):
  - **1.1B params (SlimPajama)**: **−21,74 % pasos** para alcanzar la misma loss que AdamW, y **−11,31 % pasos** frente a Muon estándar.
  - **5.4B params (SlimPajama)**: **−13,91 % pasos** vs AdamW, **−7,88 % pasos** vs Muon.
  - **Overhead**: solo **+2,9 %** tiempo por paso frente a AdamW y ~50 % menos memoria de estado de optimizador.
  - Esto encaja notablemente bien con los resultados preliminares de nuestro equipo en minigolfo (AdamW `1,1688` → Muon `1,1389` → NorMuon `1,1317`).

---

## 2. Polar Express (Amsel et al., arXiv:2505.16932)

### 2.1 Por qué los coeficientes clásicos de Newton–Schulz `(3.4445, -4.7750, 2.0315)` son subóptimos

En Muon original, Keller Jordan iteró $T=5$ veces el **mismo** polinomio impar de grado 5:
$$p_{\text{KJ}}(x) = 3.4445\,x - 4.7750\,x^3 + 2.0315\,x^5$$
elegido heurísticamente para maximizar la pendiente en $x = 0$ manteniendo $p_{\text{KJ}}([0, 1]) \subset [0, 1.25]$. Sin embargo:
1. Usar un polinomio **estacionario** (idéntico en las 5 iteraciones) desperdicia los grados de libertad de la composición $p_T \circ \cdots \circ p_1(x)$: en las primeras iteraciones conviene un polinomio muy agresivo cerca de $0$, y en las últimas uno suave que aplane las oscilaciones alrededor de $1$.
2. Como $p_{\text{KJ}}(x)$ no converge asintóticamente a $1$ sino a un intervalo de oscilación alrededor de $\approx 0.90$, tras $T=5$ iteraciones los valores singulares en $[10^{-3}, 1]$ acaban dispersos en $[0.4705,\; 1.2024]$ (error máximo **53 %** en $10^{-3}$, y **32 %** incluso en $[10^{-2}, 1]$).

### 2.2 Formulación minimax de Polar Express y coeficientes exactos

En **The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm** (Amsel, Persson, Musco & Gower, may. 2025, [arXiv:2505.16932](https://arxiv.org/abs/2505.16932)), los autores demuestran que el polinomio óptimo de grado $d$ en cada paso $t=1,\dots,T$ para minimizar el error peor-caso $\max_{\sigma \in [\ell_0, 1]} |p_T \circ \cdots \circ p_1(\sigma) - 1|$ se obtiene resolviendo recursivamente un problema **minimax** (algoritmo de Remez) sobre el intervalo actualizado $[\ell_{t-1}, u_{t-1}]$.

Cada iteración quíntica ejecuta exactamente las **mismas 3 multiplicaciones matriciales** que Newton–Schulz clásico (para $\mathbf{X}$ transpuesta si $m > n$, de modo que $\mathbf{A} = \mathbf{X}\mathbf{X}^\top$ sea siempre la matriz pequeña $\min(m,n) \times \min(m,n)$):
$$\mathbf{A} = \mathbf{X}\mathbf{X}^\top, \qquad \mathbf{B} = b_t \mathbf{A} + c_t (\mathbf{A}\mathbf{A}), \qquad \mathbf{X} \leftarrow a_t \mathbf{X} + \mathbf{B}\mathbf{X}$$

Existen **dos conjuntos oficiales de coeficientes** en fuentes primarias, ambos diseñados para estabilidad en `bfloat16`:

#### Conjunto A: Paper oficial ([arXiv:2505.16932](https://arxiv.org/abs/2505.16932), *Implementation 1*, $\ell_0 = 10^{-3}$)

Coeficientes brutos (exactos en aritmética real):
```python
PE_PAPER_RAW = [
    (8.28721201814563,   -23.595886519098837, 17.300387312530933),  # t = 1
    (4.107059111542203,   -2.9478499167379106, 0.5448431082926601), # t = 2
    (3.9486908534822946,  -2.908902115962949,  0.5518191394370137), # t = 3
    (3.3184196573706015,  -2.488488024314874,  0.51004894012372),   # t = 4
    (2.300652019954817,   -1.6689039845747493, 0.4188073119525673), # t = 5
    (1.891301407787398,   -1.2679958271945868, 0.37680408948524835),# t = 6
    (1.8750014808534479,  -1.2500016453999487, 0.3750001645474248), # t = 7
    (1.875,               -1.25,               0.375),              # t >= 8 (Newton-Schulz asintótico)
]
```
**Regla de safety factor del paper para `bfloat16`** ($s = 1.01$):
1. Normalización inicial: $\mathbf{X}_0 = \mathbf{X} / (\|\mathbf{X}\|_F \cdot 1.01 + 10^{-7})$.
2. Para $T$ iteraciones (p. ej. $T=5$ usando `PE_PAPER_RAW[:5]`), se aplica el safety factor a todos los polinomios **excepto el último**:
   $$(a_t', b_t', c_t') = \left(\frac{a_t}{1.01},\; \frac{b_t}{1.01^3},\; \frac{c_t}{1.01^5}\right) \quad \text{para } t = 1,\dots,T-1, \qquad (a_T', b_T', c_T') = (a_T, b_T, c_T)$$
   Esto contrae los valores singulares en $1.01\times$ tras cada paso intermedio, evitando que errores de redondeo de `bfloat16` (mantisa de 7 bits, $\epsilon_{\text{mach}} \approx 7.8 \times 10^{-3}$) empujen algún valor singular por encima del borde superior del intervalo donde $p_t(x)$ diverge.

#### Conjunto B: `modded-nanogpt` / Karpathy (`T=5` preajustados para `bfloat16`)

Adoptado directamente en [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) y [karpathy/autoresearch](https://github.com/karpathy/autoresearch), con margen de seguridad (`cushion` / safety factor) pre-horneado en los 5 polinomios y normalización inicial $\mathbf{X}_0 = \mathbf{X} / (\|\mathbf{X}\|_F \cdot 1.02 + 10^{-7})$:
```python
PE_MODDED_5 = [
    (8.156554524902461,  -22.48329292557795,   15.878769915207462),
    (4.042929935166739,   -2.808917465908714,   0.5000178451051316),
    (3.8916678022926607,  -2.772484153217685,   0.5060648178503393),
    (3.285753657755655,   -2.3681294933425376,  0.46449024233003106),
    (2.3465413258596377,  -1.7097828382687081,  0.42323551169305323),
]
```

### 2.3 Comparación numérica verificada (NS5 vs Polar Express $T=5$ y $T=6$)

Evaluación directa de la composición polinómica escalar sobre los valores singulares $\sigma \in [10^{-3}, 1]$ (verificada numéricamente en Python):

| Método | Iteraciones $T$ | Rango de salida en $[10^{-3}, 1]$ | Error máx. $\max|\sigma'-1|$ en $[10^{-3}, 1]$ | Rango de salida en $[10^{-2}, 1]$ | Valor en $\sigma = 10^{-3}$ | Valor en $\sigma = 1.0$ |
|---|---:|---|---:|---|---:|---:|
| **Newton–Schulz clásico** `(3.4445, -4.7750, 2.0315)` | 5 | $[0.4705,\; 1.2024]$ | **0,5295** (53,0 %) | $[0.6818,\; 1.1344]$ | 0,4705 | 0,6964 |
| **Polar Express Paper** (bruto) | 5 | $[0.8764,\; 1.1236]$ | **0,1236** (12,4 %) | $[0.8764,\; 1.1236]$ | 0,8764 | 0,8764 |
| **Polar Express Paper** (`sf=1.01`, BF16) | 5 | $[0.8463,\; 1.1236]$ | **0,1537** (15,4 %) | $[0.8764,\; 1.1236]$ | 0,8463 | 0,8764 |
| **Polar Express `modded-nanogpt`** (`/1.02`, BF16) | 5 | $[0.8466,\; 1.1411]$ | **0,1534** (15,3 %) | $[0.8589,\; 1.1411]$ | 0,8466 | 0,9035 |
| **Polar Express Paper** (`sf=1.01`, BF16) | 6 | $[0.9948,\; 1.0012]$ | **0,0053** (0,53 %) | $[0.9948,\; 1.0012]$ | 0,9948 | 0,9988 |

**Conclusiones clave**:
1. **A igualdad exacta de FLOPs ($T=5$, 15 matmuls)**, Polar Express reduce el error de ortogonalización peor-caso en $[10^{-3}, 1]$ en un factor **3,5×** (del 53 % al ~15 %) y centra el espectro simétricamente en $1.0$ (en vez de sesgarlo a $\approx 0.90$ como NS5).
2. Con solo **1 iteración adicional ($T=6$, +20 % de tiempo de NS ≈ +0,5 % de tiempo total de paso)**, el error cae a **0,53 %** (prácticamente el factor polar exacto en `bfloat16`).
3. **Mejora real en LLMs**: Amsel et al. ([arXiv:2505.16932](https://arxiv.org/abs/2505.16932)) evalúan Polar Express dentro de Muon entrenando GPT-2 sobre 1B–10B tokens de FineWeb y reportan mejoras consistentes de *validation loss* frente a Newton–Schulz heurístico `(3.4445, -4.7750, 2.0315)` en todo el barrido de learning rates, sin coste computacional extra. En `modded-nanogpt` (124M GPT-2 en FineWeb), Polar Express $T=5$ reemplazó permanentemente a NS5 en el récord oficial junto a NorMuon y Cautious Weight Decay.
4. **CANS (Chebyshev-Accelerated Newton–Schulz)**: Grishina, Smirnov & Rakhuba ([arXiv:2506.10935](https://arxiv.org/abs/2506.10935)) desarrollan un enfoque estrechamente emparentado mediante el teorema de alternancia de Chebyshev y Remez. Polar Express ya integra tanto la optimización minimax como los safety factors validados en `bfloat16`, por lo que es la elección directa recomendada.

---

## 3. El problema del `qkv` fusionado (`2304 × 768`)

### 3.1 Geometría exacta en `baseline/model.py`

En [baseline/model.py](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/model.py#L24-L30):
```python
self.qkv = nn.Linear(width, 3 * width)  # weight: (2304, 768)
q, k, v = (y.view(b, t, self.heads, c // self.heads).transpose(1, 2)
           for y in self.qkv(self.ln1(x)).chunk(3, -1))
```
Por tanto, `blocks.{i}.qkv.weight` tiene forma `(2304, 768)` y está **apilado contiguamente por filas como `[W_Q; W_K; W_V]`**, donde cada bloque `W_Q`, `W_K`, `W_V` es una matriz cuadrada de **`768 × 768`** (y `save_hf` en [baseline/train.py](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/train.py#L85-L88) reordena ese layout `[3, heads, head_dim, ...]` al formato intercalado de GPT-NeoX).

### 3.2 Qué dicen la literatura y los repos oficiales

Keller Jordan lo advirtió explícitamente en la entrada fundacional de Muon ([kellerjordan.github.io/posts/muon/](https://kellerjordan.github.io/posts/muon/)):
> *"Muon works better for optimizing transformers if it is applied to their Q, K, V parameters **separately**, rather than together as would be the default for transformer implementations that parametrize QKV as a single linear layer whose outputs are split."*

Esta recomendación se convirtió en estándar en `KellerJordan/Muon`, `modded-nanogpt` (que almacena `q, k, v` separados o los particiona en el optimizador), `nanochat` y el entrenamiento de Moonlight / Kimi ([arXiv:2502.16982](https://arxiv.org/abs/2502.16982)).

### 3.3 Análisis matemático: 3 patologías del `qkv` fusionado

Cuando ortogonalizamos la matriz apilada $\mathbf{M}_{QKV} = [\mathbf{M}_Q;\; \mathbf{M}_K;\; \mathbf{M}_V] \in \mathbb{R}^{2304 \times 768}$ como un único bloque:

1. **Acoplamiento de los espectros en la matriz de Gram**:
   Al ser una matriz alta ($2304 > 768$), Newton–Schulz / Polar Express transpuesta opera sobre la matriz de Gram $768 \times 768$:
   $$\mathbf{A} = \mathbf{M}_{QKV}^\top \mathbf{M}_{QKV} = \mathbf{M}_Q^\top \mathbf{M}_Q + \mathbf{M}_K^\top \mathbf{M}_K + \mathbf{M}_V^\top \mathbf{M}_V$$
   El precondicionador $(\mathbf{M}_{QKV}^\top \mathbf{M}_{QKV})^{-1/2}$ mezcla las tres proyecciones, cuyas dinámicas de gradiente son semánticamente muy distintas ($Q$ y $K$ controlan el producto escalar pre-softmax y tienen normas de gradiente muy diferentes a $V$, que proyecta valores al flujo residual). El bloque con mayor norma de gradiente domina $\mathbf{A}$ y **comprime la norma efectiva de los otros dos bloques** (si $\|\mathbf{M}_V\|_F \gg \|\mathbf{M}_K\|_F$, el paso en $W_K$ queda subescalado en la matriz fusionada, mientras que al separar $Q, K, V$ los tres reciben pasos con norma espectral $1$).
2. **Distorsión del aspect ratio ($\sqrt{3}\times$ de sobreescalado)**:
   - Fusionada ($2304 \times 768$): tiene aspect ratio $m/n = 3$, lo que dispara el factor de escalado tanto en Keller Jordan ($\sqrt{3} \approx 1.7321$ vs $1.0$) como en Moonlight ($0.2\sqrt{2304} = 9.60$ vs $0.2\sqrt{768} = 5.54$). Es decir, **un `qkv` fusionado recibe un paso efectivo $1.732\times$ mayor que `proj` o que `Q, K, V` separados**, agravando además el riesgo de explosión de logits de atención en un modelo **sin QK-Norm** como el nuestro.
   - Separada en 3 matrices de $768 \times 768$: cada proyección es **cuadrada ($1:1$)**, con factor de aspect ratio $1.0$ y **filas y columnas simultáneamente ortonormales** (eliminando el problema de leverage scores desiguales que afectaba a la matriz alta $2304 \times 768$).
3. **Más allá de separar Q/K/V — Granularidad por cabeza (*Muon Split* y *Group Muon*)**:
   - En modelos frontera de 2025–2026 (GLM-5, Kimi K3) se popularizó *Muon Split* (ortogonalización por cabeza individual).
   - **Zhang et al. (may. 2026, [arXiv:2605.08933](https://arxiv.org/abs/2605.08933), *"When and Why Grouping Attention Heads Accelerates Muon Optimization"*)** demuestran que existe un compromiso teórico y empírico entre:
     - **Ganancia de blanqueo por grupo (*group-wise whitening gain*)**: impide que las cabezas con gradientes grandes dominen el factor polar de cabezas más pequeñas.
     - **Coste de norma inducido por la partición (*grouping-induced norm cost*)**: dividir demasiado fino aumenta la norma espectral agregada del operador y produce matrices extremadamente anchas.
   - En nuestro modelo (`width=768`, `heads=12`, `head_dim=64`), separar por cabeza daría 36 matrices de `64 × 768` (aspect ratio `1:12`, muy sesgado). En cambio:
     - **Nivel 1 (imprescindible)**: separar `[Q, K, V]` en **3 matrices cuadradas de `768 × 768`** (`qkv.view(3, 768, 768)`).
     - **Nivel 2 (ablación de *Group Muon*)**: agrupar en bloques de $g \in \{2, 4, 6\}$ cabezas por proyección (p. ej. 3 grupos de 4 cabezas → `(9, 256, 768)` o 2 grupos de 6 cabezas → `(6, 384, 768)`), manteniendo `proj.weight` cuadrado o también agrupado por columnas.

> **Ventaja de implementación en Parámetro Golfo**: dado que `qkv.weight` está en orden contiguo `[Q; K; V]`, **NO hace falta modificar `baseline/model.py` ni `save_hf`** para ortogonalizar $Q, K, V$ por separado. Basta con hacer `.view(3, 768, 768)` dentro de `optimizer.step()` y ejecutar Polar Express en batch 3D `(3, 768, 768)` en una sola llamada GPU.

---

## 4. Frontera post-NorMuon (2025–2026): análisis crítico para ~100M params en 1–4 GPUs

A continuación se analizan las principales innovaciones de la familia de ortogonalización/geometría matricial publicadas entre 2025 y 2026, evaluando su mecanismo exacto y su viabilidad real en nuestro régimen (97,6M params, 3.906 pasos, 1–4 GPUs DDP).

### 4.1 Cautious Weight Decay — CWD (Chen et al., oct. 2025, arXiv:2510.12402)
- **Fuente**: *Cautious Weight Decay* ([arXiv:2510.12402](https://arxiv.org/abs/2510.12402), ICLR 2026); integrado por defecto en `modded-nanogpt` sobre NorMuon.
- **Innovación exacta**: en lugar de decaer todas las coordenadas del peso uniformemente, aplica weight decay **solo en las coordenadas cuyo signo coincide con la dirección de actualización $\mathbf{u}_t$** (evitando frenar pesos que el optimizador está haciendo crecer activamente):
  $$\mathbf{W}_{t+1} = \mathbf{W}_t - \eta_t \Big(\mathbf{u}_t + \lambda\,\mathbb{I}[\mathbf{u}_t \odot \mathbf{W}_t \ge 0] \odot \mathbf{W}_t\Big)$$
  *(Nota de signo: con descenso $\mathbf{W}_{t+1} = \mathbf{W}_t - \eta_t \mathbf{u}_t$, cuando $u_{ij} W_{ij} > 0$, la actualización $-\eta u_{ij}$ ya apunta hacia $0$, en la misma dirección que el weight decay $-\eta \lambda W_{ij}$).*
- **Coste y viabilidad**: 2 líneas de PyTorch, **0 memoria extra, 0 hiperparámetros nuevos**, ganancia consistente en *validation loss* y estabilidad en `modded-nanogpt` sobre AdamW, Muon y NorMuon. **Prioridad: MÁXIMA.**

### 4.2 U-NorMuon y Aurora (Dewulf et al. / Tilde Research, jun. 2026, arXiv:2606.27715)
- **Fuente**: *Aurora: A Leverage-Aware Spectral Optimizer* ([arXiv:2606.27715](https://arxiv.org/abs/2606.27715)).
- **Innovación exacta**:
  1. Demuestra que en matrices altas ($m > n$, como nuestro `up.weight` $3072 \times 768$), la heterogeneidad de leverage scores de $\mathbf{O}_t$ induce un bucle de retroalimentación de **muerte neuronal**.
  2. **U-NorMuon** (stateless): aplica normalización de filas **solo** a matrices altas ($m > n$) con norma objetivo exacta $\sqrt{n/m}$ por fila (preservando $\|\widehat{\mathbf{O}}_t\|_F = \sqrt{n}$ sin distorsionar matrices cuadradas o anchas y sin buffer $v_t$).
  3. **Aurora**: observa que la normalización post-hoc de NorMuon/U-NorMuon aleja ligeramente la matriz del factor polar exacto ($\mathbf{O}_t^\top \mathbf{O}_t \neq \mathbf{I}_n$). Aurora usa un pequeño bucle interno ($K$ pasos) de **proyección alterna amortiguada** entre la variedad de matrices con filas uniformes (norma $\sqrt{n/m}$) y la variedad polar (vía Polar Express / NS), logrando **simultáneamente** uniformidad de leverage scores y geometría espectral ortogonal. Reporta SOTA entre optimizadores espectrales en `modded-nanogpt` (124M GPT-2), especialmente en capas MLP con factor de expansión $4\times$ (exactamente nuestro `768 → 3072`).
- **Viabilidad en 97,6M**: altísima. `U-NorMuon` se implementa en ~5 líneas; `Aurora` solo añade $K$ iteraciones ligeras sobre `up.weight` (las únicas 12 matrices altas una vez separado `qkv`). **Prioridad: ALTA.**

### 4.3 AdaMuon (Si, Zhang & Shen, jul. 2025, arXiv:2507.11005, ICLR 2026)
- **Fuente**: *AdaMuon: Adaptive Muon Optimizer* ([arXiv:2507.11005](https://arxiv.org/abs/2507.11005)).
- **Innovación exacta (Algoritmo 1)**:
  1. $\mathbf{M}_t = \beta_1 \mathbf{M}_{t-1} + \mathbf{G}_t$
  2. **Estabilización por signo previa a la ortogonalización**: $\mathbf{O}_t = \operatorname{NS}_T(\operatorname{sign}(\mathbf{M}_t))$
  3. **Segundo momento elemento a elemento** (no por fila): $\mathbf{V}_t = \beta_2 \mathbf{V}_{t-1} + (1 - \beta_2)(\mathbf{O}_t \odot \mathbf{O}_t)$
  4. **Modulación + RMS-alignment**:
     $$\widehat{\mathbf{O}}_t = \mathbf{O}_t \oslash (\sqrt{\mathbf{V}_t} + \varepsilon), \qquad \gamma_t = 0.2\,\frac{\sqrt{mn}}{\|\widehat{\mathbf{O}}_t\|_F}, \qquad \mathbf{W}_{t+1} = \mathbf{W}_t - \eta_t(\gamma_t \widehat{\mathbf{O}}_t + \lambda \mathbf{W}_t)$$
- **Evidencia empírica**: evaluado en nanoGPT (GPT-2 125M, 355M, 770M, 1.5B en OpenWebText), supera tanto a AdamW (>40 % ahorro en tokens) como a Muon estándar.
- **Análisis crítico vs NorMuon**:
  - A diferencia de NorMuon (que guarda $\mathbf{v}_t \in \mathbb{R}^m$), AdaMuon guarda $\mathbf{V}_t \in \mathbb{R}^{m \times n}$ completo. En un modelo de 70B eso importa mucho, pero en **97,6M params** los 84,9M de parámetros 2D solo añaden **~340 MB en FP32** (irrelevante en cualquier GPU moderna).
  - Dos piezas separables para ablación: (a) $\mathbf{V}_t$ elemento a elemento vs por neurona, y (b) $\operatorname{sign}(\mathbf{M}_t)$ antes de Polar Express (conviene probarlo con y sin `sign`, pues `sign` destruye información de magnitud entre coordenadas antes de la ortogonalización y podría ayudar o perjudicar dependiendo del ruido de lote).
- **Prioridad: ALTA (ablación directa frente a NorMuon).**

### 4.4 PolarGrad / PolarMuon (Lau, Long & Su, may. 2025, arXiv:2505.21799)
- **Fuente**: *PolarGrad: A Class of Matrix-Gradient Optimizers from a Unifying Preconditioning Perspective* ([arXiv:2505.21799](https://arxiv.org/abs/2505.21799)).
- **Innovación exacta**: en descenso más pronunciado bajo norma espectral, la dirección óptima es el factor polar $\mathbf{U}_t$, pero su **magnitud natural** debe ser la norma dual (norma nuclear) $\|\mathbf{M}_t\|_* = \operatorname{tr}(\mathbf{H}_t) = \langle \mathbf{U}_t, \mathbf{M}_t \rangle_F$:
  $$\mathbf{U}_t \mathbf{H}_t = \operatorname{polar}(\mathbf{M}_t), \qquad \mathbf{W}_{t+1} = (1 - \lambda \eta_t)\mathbf{W}_t - \eta_t\,\langle \mathbf{U}_t, \mathbf{M}_t \rangle_F\,\mathbf{U}_t$$
  Esto dota al algoritmo de **consistencia de gradiente nulo** (cuando $\mathbf{M}_t \to 0$, el paso se desvanece suavemente, a diferencia de Muon cuyo paso mantiene norma espectral constante hasta el último paso, lo cual puede introducir ruido en el tramo final de entrenamiento).
- **Viabilidad en 97,6M**: trivial de implementar (`nuc = (O_t * M_t).sum()` cuesta ~0 FLOPs), aunque cambia la escala de $\eta_t$ drásticamente (requiere retuning de `lr` y/o normalización respecto a la escala inicial del gradiente). **Prioridad: MEDIA.**

### 4.5 MuonClip / QK-Clip (Kimi K2, jul. 2025, arXiv:2507.20534)
- **Fuente**: *Kimi K2: Open Agentic Intelligence* ([arXiv:2507.20534](https://arxiv.org/abs/2507.20534)).
- **Innovación exacta**: en arquitecturas **sin QK-Norm** (como `baseline/model.py`), los optimizadores espectrales pueden hacer crecer los pesos $W_Q, W_K$ hasta disparar los logits de atención $S_{\max} = \max_{b,t} (Q K^\top / \sqrt{d_k})$, saturando el softmax y provocando picos de pérdida. Tras cada paso del optimizador, si $S_{\max}^{(h)} > \tau$ (en Kimi K2, $\tau = 100$) para la cabeza $h$, QK-Clip reescala los pesos de esa cabeza directamente:
  $$W_Q^{(h)} \leftarrow \left(\frac{\tau}{S_{\max}^{(h)}}\right)^{\alpha} W_Q^{(h)}, \qquad W_K^{(h)} \leftarrow \left(\frac{\tau}{S_{\max}^{(h)}}\right)^{1-\alpha} W_K^{(h)} \quad (\alpha = 0.5)$$
- **Viabilidad en 97,6M**: en 500M tokens puede no activarse si `lr` es moderado, pero si se empuja un `lr` agresivo con NorMuon + Polar Express (o al escalar a `golfo`, 2B tokens), **monitorizar `max_attn_logit`** y tener QK-Clip listo es una red de seguridad sin modificar la arquitectura (preserva 100 % la compatibilidad con `GPTNeoXForCausalLM`). **Prioridad: BAJA-MEDIA (preventiva / diagnóstico).**

### 4.6 Scion (Pethick et al., feb. 2025, arXiv:2502.07529) y GLUON (Riabinin et al., may. 2025, arXiv:2505.13416)
- **Scion** ([arXiv:2502.07529](https://arxiv.org/abs/2502.07529)): formula el entrenamiento con *Linear Minimization Oracles* (LMO) sobre bolas de norma por capa: norma espectral para matrices ocultas (equivalente a Muon con escalado $\sqrt{m/n}$) y norma $\ell_\infty$/`Sign` o RMS para embeddings/salidas. Su versión restringida (`unconstrained=False`) reemplaza weight decay mediante una combinación convexa $\mathbf{W}_{t+1} = (1 - \eta_t)\mathbf{W}_t + \eta_t\,R_\ell\,\operatorname{LMO}(\mathbf{M}_t)$ con radio $R_\ell$ por capa, logrando transferencia cero-disparo de hiperparámetros en anchura.
- **GLUON** ([arXiv:2505.13416](https://arxiv.org/abs/2505.13416), ICML 2026): unifica Muon y Scion bajo un modelo de $(L_0, L_1)$-suavidad por capa y verifica en NanoGPT 124M sobre FineWeb que sus pasos óptimos teóricos coinciden de cerca con los afinados empíricamente (p. ej. $\eta \approx 0.014\text{--}0.018$ en bloques Transformer frente a pasos mucho mayores en embeddings/salida).
- **Viabilidad en 97,6M**: muy útil como **guía teórica para desacoplar el `lr` de `emb.weight` respecto a las matrices ocultas** y probar escalado $\sqrt{m/n}$ en `down.weight`. Como sustituto completo (reemplazar AdamW en embeddings por LMO `Sign`/columna), en 97,6M con embeddings compartidos suele ser menos robusto que AdamW afinado. **Prioridad: MEDIA (ideas de escalado por capa).**

### 4.7 COSMOS (Liu et al., feb. 2025, arXiv:2502.17410) y Dion (Ahn et al., abr. 2025, arXiv:2504.05295)
- **COSMOS** ([arXiv:2502.17410](https://arxiv.org/abs/2502.17410)): optimizador híbrido que aplica SOAP en el subespacio propio líder (rango $r \ll \min(m,n)$) y Muon en el subespacio residual. Probado en LLaMA 130M/350M/1B con ahorro de memoria frente a SOAP completo. En 97,6M params, implementar y afinar la descomposición de subespacio líder + SOAP + Muon en PyTorch puro tiene mucho más coste de ingeniería y latencia por paso que NorMuon/AdaMuon, con ganancia incierta frente a NorMuon + Polar Express + CWD. **Prioridad: BAJA.**
- **Dion** ([arXiv:2504.05295](https://arxiv.org/abs/2504.05295)): sustituye Newton–Schulz de rango completo por iteración de potencias amortizada de bajo rango con *error feedback* para evitar `all-gather` de matrices completas en FSDP/TP multinodo (160M–3B). En nuestro entorno (97,6M params, 1–4 GPUs con DDP puro donde cada GPU ya tiene los gradientes completos), el cuello de botella de comunicación distribuida de Dion **no existe**, y la ortogonalización de rango completo con Polar Express es más exacta y más rápida. **Prioridad: DESCARTAR para 1–4 GPUs DDP.**

### 4.8 Tabla comparativa maestra (familia de ortogonalización en ~97,6M params)

| Método / Pieza | Referencia primaria | Qué innova | Memoria extra (84,9M 2D) | Overhead paso (1–4 GPUs) | Apto para EXP-02 |
|---|---|---|---:|---:|---|
| **Polar Express ($T=5$ o $6$)** | [arXiv:2505.16932](https://arxiv.org/abs/2505.16932) | Polinomios minimax óptimos por paso en BF16 | 0 MB | **0 %** ($T=5$) / +0,5 % ($T=6$) | **Sí — reemplazo base de NS5** |
| **Split QKV (`3×768×768`)** | [Jordan 2024](https://kellerjordan.github.io/posts/muon/) | Desacopla Gram y aspect ratio de $Q, K, V$ | 0 MB | **−15 % en NS de QKV** (matrices más pequeñas) | **Sí — imprescindible** |
| **Cautious Weight Decay** | [arXiv:2510.12402](https://arxiv.org/abs/2510.12402) | WD solo donde $\mathbf{u}_t \odot \mathbf{W}_t \ge 0$ | 0 MB | ~0 % | **Sí — drop-in directo** |
| **NorMuon** (`red_dim` adaptativo + norm-preserving) | [arXiv:2510.05491](https://arxiv.org/abs/2510.05491) + `modded-nanogpt` | 2.º momento por neurona post-NS + preservación de norma | ~0,5 MB | ~2–3 % | **Sí — pilar principal** |
| **U-NorMuon / Aurora** | [arXiv:2606.27715](https://arxiv.org/abs/2606.27715) | Uniformidad leverage-aware en `up.weight` ($m>n$) preservando factor polar | 0 MB | ~1–4 % | **Sí — ablación prioritaria** |
| **AdaMuon** | [arXiv:2507.11005](https://arxiv.org/abs/2507.11005) | $\operatorname{sign}(\mathbf{M}_t)$ + $V_t$ elemento a elemento + RMS $0.2$ | ~340 MB (FP32) | ~3 % | **Sí — ablación prioritaria** |
| **Group Muon** | [arXiv:2605.08933](https://arxiv.org/abs/2605.08933) | Ortogonalización por grupos de cabezas de atención | 0 MB | ~0–1 % | **Sí — ablación secundaria** |
| **PolarGrad / PolarMuon** | [arXiv:2505.21799](https://arxiv.org/abs/2505.21799) | Escalado por norma nuclear $\langle \mathbf{U}_t, \mathbf{M}_t \rangle_F$ | 0 MB | ~0 % | **Ablación opcional** |
| **MuonClip / QK-Clip** | [arXiv:2507.20534](https://arxiv.org/abs/2507.20534) | Reescalado de $W_Q, W_K$ si $\max(\text{logits}) > \tau$ | 0 MB | ~1 % (solo diagnóstico) | **Red de seguridad (sin QK-Norm)** |
| **Scion / GLUON** | [arXiv:2502.07529](https://arxiv.org/abs/2502.07529) / [2505.13416](https://arxiv.org/abs/2505.13416) | LMO con radios por capa y $(L_0, L_1)$-stepsize | 0 MB | ~0 % | **Guía de LR por capa / $\sqrt{m/n}$** |
| **COSMOS** | [arXiv:2502.17410](https://arxiv.org/abs/2502.17410) | Híbrido SOAP (subespacio líder) + Muon (residual) | ~100 MB | +10–25 % | **Baja prioridad** |
| **Dion** | [arXiv:2504.05295](https://arxiv.org/abs/2504.05295) | Ortonormalización low-rank para FSDP/TP masivo | ~50 MB | Menos preciso en DDP | **No recomendado aquí** |

---

## 5. Recomendaciones concretas para implementar en PyTorch puro sobre `baseline/model.py`

### 5.1 Partición exacta de los 97.638.912 parámetros de `baseline/model.py`

| Grupo de parámetros | Nombres en `model.named_parameters()` | Formas | Total params | % | Optimizador recomendado |
|---|---|---|---:|---:|---|
| **QKV atención (separados en el optimizador)** | `blocks.{0..11}.qkv.weight` | `12 × (2304, 768)` → vista `(3, 768, 768)` | 21.233.664 | 21,75 % | **NorMuon + Polar Express + CWD** (por bloque `Q, K, V`) |
| **Proyección salida atención** | `blocks.{0..11}.proj.weight` | `12 × (768, 768)` | 7.077.888 | 7,25 % | **NorMuon + Polar Express + CWD** |
| **MLP subida (alta 4:1)** | `blocks.{0..11}.up.weight` | `12 × (3072, 768)` | 28.311.552 | 29,00 % | **NorMuon (o Aurora/U-NorMuon) + Polar Express + CWD** |
| **MLP bajada (ancha 1:4)** | `blocks.{0..11}.down.weight` | `12 × (768, 3072)` | 28.311.552 | 29,00 % | **NorMuon + Polar Express + CWD** |
| **Embeddings compartidos (tie `lm_head`)** | `emb.weight` | `(16384, 768)` | 12.582.912 | 12,89 % | **AdamW** (¡nunca Muon!; `wd=0.0` o `0.01`–`0.1` a ablar) |
| **LayerNorms y biases 1D** | `*.ln*.weight`, `*.ln*.bias`, `*.bias` | 1D (`768`, `2304`, `3072`) | 121.344 | 0,12 % | **AdamW** (`wd=0.0`) |

> **Aviso crítico sobre [baseline/train.py](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/train.py#L196-L197)**:
> El entrenador base hace `for g in opt.param_groups: g["lr"] = lr_at(step, total)`. Si usamos grupos con distintos LRs base (p. ej. `lr_normuon = 0.02` con escala Keller Jordan y `lr_adamw = 3e-3` para `emb.weight` / 1D), **ese bucle sobrescribiría todos los grupos al mismo LR**. Hay que cambiarlo por un multiplicador de calendario `mult = schedule_mult(step, total)` y actualizar `g["lr"] = g["base_lr"] * mult`.

### 5.2 Implementación de referencia en PyTorch puro (sin dependencias exóticas)

El diseño siguiente es 100 % compatible con `torch.compile`, `bfloat16` autocast, DDP y `torch.load(..., weights_only=True)` en `resume.pt`, **sin tocar `baseline/model.py` ni `save_hf`**:

```python
import torch

# Coeficientes Polar Express T=5 (modded-nanogpt / Amsel et al. arXiv:2505.16932, preajustados para BF16)
POLAR_EXPRESS_5 = (
    (8.156554524902461, -22.48329292557795,  15.878769915207462),
    (4.042929935166739,  -2.808917465908714,  0.5000178451051316),
    (3.8916678022926607, -2.772484153217685,  0.5060648178503393),
    (3.285753657755655,  -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)

# Alternativa exacta del paper para T=5 o T=6 con safety_factor=1.01
POLAR_EXPRESS_PAPER = (
    (8.28721201814563,   -23.595886519098837, 17.300387312530933),
    (4.107059111542203,   -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946,  -2.908902115962949,  0.5518191394370137),
    (3.3184196573706015,  -2.488488024314874,  0.51004894012372),
    (2.300652019954817,   -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398,   -1.2679958271945868, 0.37680408948524835),
)


@torch.compile(fullgraph=True)
def polar_express(G: torch.Tensor, coeffs=POLAR_EXPRESS_5, norm_safety: float = 1.02) -> torch.Tensor:
    """Ortogonalización Polar Express en BF16. Soporta tensores 2D (m, n) y batched 3D (B, m, n)."""
    X = G.bfloat16()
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


@torch.compile(fullgraph=True)
def normuon_variance_reduction(
    O: torch.Tensor,
    v_buf: torch.Tensor,
    beta2: float,
    red_dim: int,
) -> torch.Tensor:
    """Normalización neuronal post-ortogonalización con preservación exacta de norma Frobenius."""
    v_mean = O.float().square().mean(dim=red_dim, keepdim=True)
    red_size = O.size(red_dim)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_size).sqrt()

    v_buf.lerp_(v_mean.to(dtype=v_buf.dtype), 1.0 - beta2)
    step_scale = v_buf.float().clamp_min(1e-10).rsqrt()

    v_norm_new = ((v_mean * red_size) * step_scale.square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_scale * (v_norm / v_norm_new.clamp_min(1e-10))
    return O.float() * final_scale


class NorMuon(torch.optim.Optimizer):
    """
    NorMuon en PyTorch puro con:
      - Polar Express (T=5 o T=6)
      - Split QKV automático vía reshape (3, d, d) sin tocar baseline/model.py
      - Varianza neuronal adaptativa (red_dim adaptativo o siempre filas)
      - Cautious Weight Decay opcional
      - Escalado seleccionable: 'keller' (sqrt(max(1, m/n))), 'moonlight' (0.2*sqrt(max(m, n))), 'spectral' (sqrt(m/n))
    """
    def __init__(
        self,
        params,
        lr: float = 0.02,
        beta1: float = 0.95,
        beta2: float = 0.95,
        weight_decay: float = 0.01,
        nesterov: bool = True,
        cautious_wd: bool = True,
        adaptive_red_dim: bool = True,
        scale_mode: str = "keller",
    ):
        defaults = dict(
            lr=lr, base_lr=lr, beta1=beta1, beta2=beta2, weight_decay=weight_decay,
            nesterov=nesterov, cautious_wd=cautious_wd, adaptive_red_dim=adaptive_red_dim,
            scale_mode=scale_mode, split_chunks=1,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            lr, b1, b2, wd = g["lr"], g["beta1"], g["beta2"], g["weight_decay"]
            chunks = g["split_chunks"]  # 3 para qkv.weight -> (3, 768, 768); 1 para el resto
            for p in g["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                st = self.state[p]
                if len(st) == 0:
                    st["m"] = torch.zeros_like(p)
                    m_eff, n_eff = p.size(0) // chunks, p.size(1)
                    red_dim = (-1 if m_eff >= n_eff else -2) if g["adaptive_red_dim"] else -1
                    v_shape = (chunks, m_eff, 1) if red_dim == -1 else (chunks, 1, n_eff)
                    st["v"] = torch.zeros(v_shape, device=p.device, dtype=torch.float32)
                    st["red_dim"] = red_dim

                m_buf = st["m"]
                m_buf.lerp_(grad, 1.0 - b1)
                u = grad.lerp(m_buf, b1) if g["nesterov"] else m_buf

                # Vista batched (chunks, m_eff, n_eff): Q, K, V se ortogonalizan por separado en 1 kernel
                u_3d = u.view(chunks, p.size(0) // chunks, p.size(1))
                O = polar_express(u_3d)
                O = normuon_variance_reduction(O, st["v"], b2, st["red_dim"])

                m_eff, n_eff = O.size(-2), O.size(-1)
                if g["scale_mode"] == "keller":
                    scale = max(1.0, m_eff / n_eff) ** 0.5
                elif g["scale_mode"] == "moonlight":
                    scale = 0.2 * (max(m_eff, n_eff) ** 0.5)
                elif g["scale_mode"] == "spectral":
                    scale = (m_eff / n_eff) ** 0.5
                else:
                    raise ValueError(g["scale_mode"])

                upd = (O * scale).view_as(p)

                if wd != 0.0:
                    if g["cautious_wd"]:
                        mask = (upd * p) >= 0
                        p.addcmul_(p, mask.to(p.dtype), value=-lr * wd)
                    else:
                        p.mul_(1.0 - lr * wd)
                p.add_(upd.to(p.dtype), alpha=-lr)
```

> **Nota sobre `clip_grad_norm_` en [baseline/train.py](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/train.py#L209)**: mantener `clip_grad_norm_(net.parameters(), 1.0)` es compatible con NorMuon (estabiliza la escala del buffer de momento $\mathbf{M}_t$ ante lotes anómalos y protege al grupo AdamW de `emb.weight` y LayerNorms).

### 5.3 Plan priorizado de experimentos / ablaciones para EXP-02

Partiendo de la referencia ya lograda por el equipo (**NorMuon: 1,1317 BPB** frente a AdamW **1,1688 BPB**), este es el orden de mayor retorno esperado por coste de cómputo en minigolfo (3.906 pasos):

1. **Bloque A — Mejoras "gratuitas" sobre NorMuon (0 % overhead, máxima evidencia)**:
   - **A1**: **Split QKV (`split_chunks=3`)** + **Polar Express $T=5$** (`POLAR_EXPRESS_5`, `/1.02`) + **Cautious Weight Decay** (`cautious_wd=True`) sobre `NorMuon` con `adaptive_red_dim=True`.
   - **A2**: Comparar **escalado de aspect ratio** (`keller` vs `moonlight` vs `spectral`) y desacoplar el `lr` de `emb.weight` (AdamW `lr ≈ 1.5e-3–3e-3`) frente al de LayerNorm/biases (`lr ≈ 6e-4–1.5e-3`) y matrices 2D (`lr_keller ≈ 0.015–0.035` o `lr_moonlight ≈ 2e-3–6e-3`).
   - **A3**: **Warmup de $\beta_1$** (`0.85 → 0.95` en los primeros ~200–300 pasos) y probar **Polar Express $T=6$** (`POLAR_EXPRESS_PAPER[:6]`, `sf=1.01`, error $0.53\%$).
2. **Bloque B — Geometría de matrices altas y atención (post-NorMuon 2025–2026)**:
   - **B1**: **U-NorMuon y Aurora** ([arXiv:2606.27715](https://arxiv.org/abs/2606.27715)) sobre `up.weight` (`3072×768`) frente a NorMuon EMA (`beta2=0.95`).
   - **B2**: **AdaMuon** ([arXiv:2507.11005](https://arxiv.org/abs/2507.11005)) con $V_t$ elemento a elemento (comparando con y sin `sign(M_t)` antes de Polar Express).
   - **B3**: **Group Muon** ([arXiv:2605.08933](https://arxiv.org/abs/2605.08933)) sobre `qkv.weight`: comparar `3 × (768×768)` (por proyección) vs `6 × (384×768)` (2 grupos de 6 cabezas) vs `9 × (256×768)` (3 grupos de 4 cabezas).
3. **Bloque C — Diagnóstico y red de seguridad**:
   - Registrar `max_attn_logit` cada 100 pasos (sin QK-Norm, `baseline/model.py` es susceptible a crecimiento de logits si se sube el LR de Muon/NorMuon). Si supera $\tau \in [80, 100]$, activar **QK-Clip** ([arXiv:2507.20534](https://arxiv.org/abs/2507.20534)).

---

## 6. Referencias primarias

1. **Keller Jordan et al. (2024)**. *Muon: An optimizer for hidden layers in neural networks*. Blog técnico y repositorio oficial: [kellerjordan.github.io/posts/muon/](https://kellerjordan.github.io/posts/muon/), [github.com/KellerJordan/Muon](https://github.com/KellerJordan/Muon), [github.com/KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt).
2. **Zichong Li et al. (2025)**. *NorMuon: Making Muon more efficient and scalable*. [arXiv:2510.05491](https://arxiv.org/abs/2510.05491), repo oficial: [github.com/zichongli5/NorMuon](https://github.com/zichongli5/NorMuon).
3. **Noah Amsel, David Persson, Christopher Musco, Robert M. Gower (2025)**. *The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm*. [arXiv:2505.16932](https://arxiv.org/abs/2505.16932).
4. **Jingyuan Liu et al. — Moonshot AI & UCLA (2025)**. *Muon is Scalable for LLM Training* (Moonlight). [arXiv:2502.16982](https://arxiv.org/abs/2502.16982).
5. **Lizhang Chen et al. (2025)**. *Cautious Weight Decay*. [arXiv:2510.12402](https://arxiv.org/abs/2510.12402) (ICLR 2026).
6. **Chongjie Si, Debing Zhang, Wei Shen (2025)**. *AdaMuon: Adaptive Muon Optimizer*. [arXiv:2507.11005](https://arxiv.org/abs/2507.11005) (ICLR 2026).
7. **Alec Dewulf, Dhruv Pai, Li Yang, Ashley Zhang, Ben Keigwin — Tilde Research (2026)**. *Aurora: A Leverage-Aware Spectral Optimizer* (incluye U-NorMuon). [arXiv:2606.27715](https://arxiv.org/abs/2606.27715).
8. **Zhang et al. (2026)**. *When and Why Grouping Attention Heads Accelerates Muon Optimization* (Group Muon / Muon Split). [arXiv:2605.08933](https://arxiv.org/abs/2605.08933).
9. **Tim Tsz-Kit Lau, Qi Long, Weijie Su (2025)**. *PolarGrad: A Class of Matrix-Gradient Optimizers from a Unifying Preconditioning Perspective*. [arXiv:2505.21799](https://arxiv.org/abs/2505.21799).
10. **Thomas Pethick et al. (2025)**. *Training Deep Learning Models with Norm-Constrained LMOs* (Scion). [arXiv:2502.07529](https://arxiv.org/abs/2502.07529).
11. **Artem Riabinin, Egor Shulgin, Kaja Gruntkowska, Peter Richtárik (2025/2026)**. *Gluon: Making Muon & Scion Great Again! (Bridging Theory and Practice of LMO-based Optimizers for LLMs)*. [arXiv:2505.13416](https://arxiv.org/abs/2505.13416) (ICML 2026).
12. **Kimi Team — Moonshot AI (2025)**. *Kimi K2: Open Agentic Intelligence* (MuonClip / QK-Clip). [arXiv:2507.20534](https://arxiv.org/abs/2507.20534).
13. **Ekaterina Grishina, Maxim Smirnov, Mikhail Rakhuba (2025)**. *Accelerating Newton-Schulz Iteration for Orthogonalization via Chebyshev-type Polynomials* (CANS). [arXiv:2506.10935](https://arxiv.org/abs/2506.10935).
14. **Liming Liu et al. (2025)**. *COSMOS: A Hybrid Adaptive Optimizer for Memory-Efficient Training of LLMs*. [arXiv:2502.17410](https://arxiv.org/abs/2502.17410).
15. **Kwangjun Ahn et al. (2025)**. *Dion: Distributed Orthonormalized Updates*. [arXiv:2504.05295](https://arxiv.org/abs/2504.05295).
16. **Jeremy Bernstein & Laker Newhouse (2024)**. *Modular Duality in Deep Learning*. [arXiv:2410.21265](https://arxiv.org/abs/2410.21265).
