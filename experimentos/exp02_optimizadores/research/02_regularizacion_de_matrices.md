# EXP-02 — Deep Research 02: Regularización de Matrices, Restricciones Espectrales y Estabilización sin Modificar la Arquitectura

> **Alcance y restricción dura de EXP-02:** Todo método propuesto en este informe vive estrictamente en el **optimizador, el bucle de entrenamiento o la pérdida auxiliar**. No se modifica [baseline/model.py](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/model.py) ni el formato exportado `GPTNeoXForCausalLM` en [baseline/train.py](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/train.py).

---

## 0. Anatomía del baseline y diagnóstico del régimen de EXP-02

Antes de evaluar técnicas de regularización matricial, conviene fijar los hechos estructurales del modelo oficial ([baseline/model.py](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/model.py)) y del bucle de entrenamiento ([baseline/train.py](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/train.py)):

| Componente en `baseline/model.py` | Forma | # Tensores | Parámetros | % Total | Particularidades críticas |
|---|---|---:|---:|---:|---|
| `blocks.{i}.qkv.weight` | `[2304, 768]` | 12 | 21.233.664 | 21,75 % | Fusionado `[Q \| K \| V]` (3 × 768), **sin QK-Norm**, 12 cabezas ($d_h = 64$), RoPE ($\theta = 10^4$) |
| `blocks.{i}.proj.weight` | `[768, 768]` | 12 | 7.077.888 | 7,25 % | Init residual $\sigma = 0{,}02/\sqrt{24}$ |
| `blocks.{i}.up.weight` | `[3072, 768]` | 12 | 28.311.552 | 29,00 % | MLP GELU ($4\times$ expansión) |
| `blocks.{i}.down.weight` | `[768, 3072]` | 12 | 28.311.552 | 29,00 % | Init residual $\sigma = 0{,}02/\sqrt{24}$ |
| **Subtotal matrices ocultas 2D** | — | **48** | **84.934.656** | **87,00 %** | Objetivo natural de Muon / NorMuon y regularización matricial |
| `emb.weight` (tied LM head) | `[16384, 768]` | 1 | 12.582.912 | 12,89 % | Compartido entrada/salida (`F.linear(self.ln(x), self.emb.weight)`). En baseline recibe `wd=0.1` |
| Parámetros 1D (`ln1/2/ln`, `*.bias`) | `[768]` / `[2304]` / `[3072]` | 122 | 102.912 | 0,11 % | Incluye `qkv.bias`, `proj.bias`, `up.bias`, `down.bias`, `ln*.weight/bias`. En baseline `wd=0.0` |
| **Total** | — | **171** | **97.620.480** | **100,0 %** | Exportado a `GPTNeoXForCausalLM` con pesos exactos |

**Tres características del régimen que gobiernan qué regularizadores ganan y cuáles estorban:**
1. **Régimen sub-Chinchilla en minigolfo (y muy temprano en pilotos de 100M):** En minigolfo ($D = 500\text{M}$ tokens, 3.906 pasos con `BATCH=128`, `CTX=1000`), la razón es $D/N \approx 5{,}12$ tokens/parámetro (y apenas $1{,}02$ en pilotos de 100M tokens; solo en golfo con 2B tokens se alcanza $D/N \approx 20{,}5$). En $D/N \approx 5$, el modelo está **limitado por optimización y velocidad de convergencia**, no por sobreajuste clásico: cualquier regularizador excesivamente agresivo (weight decay alto no selectivo, penalizaciones de ortogonalidad dura en la pérdida) frenará el aprendizaje y empeorará el BPB.
2. **Ausencia de QK-Norm + presencia de sesgos (`qkv.bias`)**: Cuando se pasa de AdamW (`lr=6e-4`) a optimizadores espectrales (Muon/NorMuon) con LRs más agresivos, el fallo principal en Transformers sin QK-Norm es la **explosión de logits de atención** ($S_{\max}^{(h)} = \max Q_h K_h^\top / \sqrt{d_h}$), documentada en Wortsman et al. (2023) y resuelta en el optimizador mediante QK-Clip en Kimi K2 (2025).
3. **Embeddings compartidos (`emb.weight`) acoplados al `clip_grad_norm_(1.0)` global**: En [baseline/train.py](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/train.py#L61-L65) y [L209](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/train.py#L209), `emb.weight` sufre `wd=0.1` y comparte el mismo clipping global de gradiente que las 48 matrices ocultas. Al introducir un optimizador híbrido (Muon/NorMuon en matrices ocultas + AdamW en `emb.weight` y 1D), esto crea dos fricciones reales: deriva de logits de salida y acoplamiento espurio del recorte de gradiente.

---

## 1. Cautious Weight Decay (CWD) y Cautious Optimizers (C-AdamW / C-Muon)

Aunque comparten el adjetivo *cautious* y el mismo grupo de autores (UT Austin, Qiang Liu et al.), **Cautious Weight Decay (CWD)** y **Cautious Optimizers (C-AdamW / C-Lion / C-Muon)** actúan sobre términos completamente distintos de la regla de actualización y tienen propiedades geométricas muy diferentes al combinarse con Muon/NorMuon.

### 1.1 Fórmulas exactas

Sea $X_t$ un tensor de parámetros en el paso $t$, $G_t = \nabla_X \mathcal{L}(X_t)$ el gradiente estocástico, $U_t$ la dirección de actualización producida por el optimizador base (p. ej. $\hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon)$ en AdamW, o la matriz ortogonalizada escalada $s \cdot O_t$ en Muon/NorMuon), $\eta_t > 0$ el learning rate y $\lambda \ge 0$ el coeficiente de weight decay desacoplado.

#### (A) Weight Decay Desacoplado Estándar (Loshchilov & Hutter, 2019; Moonlight, 2025)
$$X_{t+1} = X_t - \eta_t \left( U_t + \lambda X_t \right)$$
En este esquema, el término $-\eta_t \lambda X_t$ empuja *todas* las coordenadas hacia cero en cada paso, incluso cuando $-\eta_t U_t$ está intentando alejar esa coordenada de cero. Por tanto, el optimizador converge a un punto estacionario desplazado ($\nabla \mathcal{L}(X^*) + \lambda_{\text{ef}} X^* \approx 0$), no a un punto estacionario de la pérdida original $\mathcal{L}$.

#### (B) Cautious Weight Decay — CWD (Chen et al., 2025, `arXiv:2510.12402`)
$$X_{t+1} = X_t - \eta_t \left( U_t + \lambda \, \mathbb{I}\!\left(U_t \odot X_t \ge 0\right) \odot X_t \right)$$
donde $\odot$ es el producto elemento a elemento (Hadamard) y $\mathbb{I}(\cdot) \in \{0, 1\}$ es la función indicadora por coordenada:
- Si $U_{t,ij} \cdot X_{t,ij} \ge 0$: el paso del optimizador ($-\eta_t U_{t,ij}$) y el decaimiento ($-\eta_t \lambda X_{t,ij}$) **tienen el mismo signo** (ambos encogen $|X_{t,ij}|$ hacia cero). Se aplica weight decay.
- Si $U_{t,ij} \cdot X_{t,ij} < 0$: el paso del optimizador quiere hacer crecer $|X_{t,ij}|$ en magnitud mientras que el weight decay lo frena. CWD **desactiva** el weight decay en esa coordenada durante ese paso.

**Interpretación teórica (optimización bilevel / modo deslizante):** Chen et al. demuestran que CWD no altera el conjunto de puntos estacionarios de $\mathcal{L}(X)$ (a diferencia del WD estándar, que resuelve $\min \mathcal{L}(X) + \frac{\lambda}{2}\|X\|^2$ o una bola restringida). En su lugar, cuando la trayectoria se acerca a la variedad estacionaria $\nabla \mathcal{L}(X) = 0$, la conmutación de signo induce una dinámica en *sliding mode* que minimiza $\|X\|_2^2$ **sobre** la variedad de soluciones de pérdida mínima, buscando puntos localmente Pareto-óptimos entre $\mathcal{L}(X)$ y $\|X\|_2^2$.

#### (C) Cautious Optimizers — C-AdamW / C-Lion / C-Muon (Liang et al., 2024/ICLR 2025, `arXiv:2411.16085`)
Aquí la máscara se aplica sobre la **actualización del optimizador $U_t$** comparando su signo con el del **gradiente instantáneo $G_t$**, y renormalizando por la fracción de coordenadas activas:
$$M_t = \mathbb{I}\!\left(U_t \odot G_t > 0\right), \qquad \tilde{U}_t = \frac{M_t}{\operatorname{mean}(M_t) + \epsilon} \odot U_t$$
$$X_{t+1} = X_t - \eta_t \left( \tilde{U}_t + \lambda X_t \right)$$
Si el momento (o la matriz ortogonalizada) apunta en sentido contrario al gradiente instantáneo en una coordenada ($U_{t,ij} G_{t,ij} \le 0$), esa coordenada se anula en ese paso; el factor $1/(\operatorname{mean}(M_t) + \epsilon)$ (típicamente $\approx 2$ en régimen estocástico) preserva la escala media del paso. Por construcción, garantiza $\langle \tilde{U}_t, G_t \rangle \ge 0$ (descenso garantizado respecto a la función de Lyapunov hamiltoniana del optimizador).

### 1.2 Diferencia crítica: enmascarar el Weight Decay (CWD) vs enmascarar la Actualización (C-Opt) en Muon/NorMuon

| Dimensión | Cautious Weight Decay (CWD) | Cautious Optimizers (C-AdamW / C-Muon) |
|---|---|---|
| **Qué enmascara** | El término de regularización $\lambda X_t$ | El paso principal del optimizador $U_t$ |
| **Condición de máscara** | $\mathbb{I}(U_t \odot X_t \ge 0)$ (actualización vs peso) | $\mathbb{I}(U_t \odot G_t > 0)$ (actualización vs gradiente actual) |
| **¿Preserva ortogonalidad de Muon/NorMuon?** | **Sí (casi íntegramente):** $O_t$ no se modifica; la máscara solo modula el término menor $\lambda X_t$ | **No si se aplica post-NS:** anular ~35–50 % de entradas de $O_t$ destruye la condición espectral $\sigma_i(O_t) \approx 1$ recién calculada por Newton-Schulz |
| **Interacción con sub-Chinchilla ($D/N \approx 5$)** | **Muy positiva:** deja de frenar pesos en crecimiento temprano mientras sigue acotando la norma en direcciones que decrecen | **Mixta en Muon / positiva en AdamW:** en AdamW (`emb.weight`) reduce oscilaciones de momento; en Muon puede aumentar varianza si se aplica tras NS |
| **Hiperparámetros nuevos** | **0** (drop-in; a veces permite subir ligeramente $\lambda$ un $1{,}5\times$–$2\times$ sin perjudicar pérdida) | **0** ($\epsilon = 10^{-3}$ fijo en denominador de la media) |
| **Coste en VRAM y `tok/s`** | **0 VRAM extra**, $<0{,}3\%$ overhead (1 op fusionada) | Necesita conservar $G_t$ hasta después de NS (sin buffer extra si no se sobreescribe in-place), $<0{,}5\%$ overhead |

> **Matiz técnico importante para EXP-02 sobre C-Muon y SA-CWD:**
> 1. En **C-AdamW** (aplicado a `emb.weight` y parámetros 1D), Liang et al. (`arXiv:2411.16085`) reportan aceleraciones de hasta $1{,}47\times$ en preentrenamiento de LLaMA respecto a AdamW estándar. Como `emb.weight` supone el 12,9 % de los parámetros de `baseline/model.py` y se entrena con AdamW en cualquier receta híbrida con Muon, **C-AdamW en el grupo auxiliar + CWD** es una combinación de muy bajo riesgo.
> 2. En **Muon/NorMuon**, aplicar la máscara de Liang et al. **después** de Newton-Schulz rompe la ortogonalidad de $O_t$ (el espectro deja de ser plano). Si se quisiera probar el principio *cautious* sobre el momento en Muon, la variante geométricamente consistente es aplicarlo **antes** de Newton-Schulz (sobre el momento $B_t$ frente a $G_t$, antes de proyectar al factor polar), o bien usar **CWD** tras el paso polar.
> 3. En la práctica empírica de 2025–2026: **CWD + NorMuon** se ha consolidado como combinación ganadora en los récords de `modded-nanogpt` (donde se combina NorMuon con CWD ligado al schedule de LR) y en las tablas de preentrenamiento LLM de Chen et al. (`arXiv:2510.12402`, desde decenas de millones hasta miles de millones de parámetros), mejorando sistemáticamente la pérdida de validación y la perplejidad frente a Muon + WD estándar sin coste de tuning.
> 4. Trabajos muy recientes (*Spectral-Aware Cautious Weight Decay*, SA-CWD) han señalado que incluso CWD aplica una máscara *entrywise* que podría tener fricción menor con la geometría espectral de Muon, proponiendo proyecciones espectrales vía autodescomposición simétrica. Sin embargo, para EXP-02 a 97,6M parámetros, ese coste extra de `eigh` por capa y paso difícilmente compensa el margen frente a CWD estándar en 2 líneas de código:
> ```python
> # CWD drop-in sobre actualización u (de Muon, NorMuon o AdamW)
> mask = (u * p >= 0).to(p.dtype)
> p.addcmul_(p, mask, value=-lr * wd)
> p.add_(u, alpha=-lr)
> ```

---

## 2. Restricciones espectrales y de norma en el espacio de pesos (sin cambiar la arquitectura)

El atractivo de las restricciones en el espacio de pesos es que **no alteran el grafo de cómputo del `forward`**, mantienen `baseline/model.py` intacto y exportan tensores estándar a `GPTNeoXForCausalLM`.

### 2.1 MuonClip / QK-Clip (Kimi K2, `arXiv:2507.20534`)

#### Motivación específica para `baseline/model.py`
En [baseline/model.py](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/model.py#L29-L32), la atención calcula:
$$S^{(h)} = \frac{1}{\sqrt{d_h}} \left(\operatorname{RoPE}(Q_h)\right)\left(\operatorname{RoPE}(K_h)\right)^\top, \qquad d_h = 64$$
**sin QK-Norm** y **con sesgos** (`qkv.bias`). En Kimi K2 (*Kimi K2: Open Agentic Intelligence*, Moonshot AI, `arXiv:2507.20534`), el equipo mostró que el principal modo de fallo al escalar Muon con LRs altos es el **problema MaxLogit**: los valores singulares principales de $W_q^{(h)}$ y $W_k^{(h)}$ pueden alinearse y crecer simultáneamente, haciendo que $S_{\max}^{(h)}$ supere $\sim 100$–$1000$, saturando el softmax de atención y provocando picos de pérdida (*loss spikes*) o colapso de entropía de atención.

#### Fórmulas exactas de QK-Clip
En cada paso de optimización, tras aplicar la actualización de Muon/NorMuon a los pesos, se evalúa por capa y por cabeza $h \in \{1, \dots, H\}$ el logit máximo pre-softmax observado en el lote $\mathcal{B}$:
$$S_{\max}^{(h)} = \frac{1}{\sqrt{d_h}} \max_{x \in \mathcal{B}} \max_{i \ge j} \left\langle \operatorname{RoPE}_i(q_i^{(h)}),\, \operatorname{RoPE}_j(k_j^{(h)}) \right\rangle$$
Se calcula un factor de contracción por cabeza respecto a un umbral de seguridad $\tau$ (en Kimi K2, $\tau = 100$; en modelos pequeños puede calibrarse en $\tau \in [50, 100]$):
$$\gamma_h = \min\!\left(1,\; \frac{\tau}{S_{\max}^{(h)}}\right)$$
Solo en las cabezas donde $S_{\max}^{(h)} > \tau$ (es decir, $\gamma_h < 1$), se reescalan directamente los pesos de Query y Key con un exponente de reparto $\alpha \in [0, 1]$ (por defecto $\alpha = 0{,}5$, reparto simétrico):
$$W_q^{(h)} \leftarrow \gamma_h^{\alpha}\, W_q^{(h)}, \qquad W_k^{(h)} \leftarrow \gamma_h^{1-\alpha}\, W_k^{(h)}$$

**Adaptación crítica para `baseline/model.py` (sesgos + `qkv` fusionado + prohibición de editar `model.py`):**
1. **Reescalar también `qkv.bias`:** A diferencia de Kimi K2 (sin sesgos en proyecciones QKV), `baseline/model.py` tiene `nn.Linear(768, 2304, bias=True)`. Como $q_i^{(h)} = x_i (W_q^{(h)})^\top + b_q^{(h)}$, para que el logit $q_i^{(h)} \cdot k_j^{(h)}$ se escale exactamente por $\gamma_h = \gamma_h^\alpha \gamma_h^{1-\alpha}$ sin distorsionar el desplazamiento del sesgo, se debe aplicar simultáneamente:
   $$b_q^{(h)} \leftarrow \gamma_h^{\alpha}\, b_q^{(h)}, \qquad b_k^{(h)} \leftarrow \gamma_h^{1-\alpha}\, b_k^{(h)}$$
   Recordar el layout exacto de `qkv` en [baseline/model.py](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/model.py#L30) y [baseline/train.py](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/train.py#L85-L88): los primeros 768 canales son $Q$ (cabeza $h$: filas `[64*h : 64*(h+1)]`), los siguientes 768 son $K$ (filas `[768 + 64*h : 768 + 64*(h+1)]`), y los últimos 768 son $V$ (intactos).
2. **Cómo medir $S_{\max}^{(h)}$ sin tocar `baseline/model.py` y sin destruir `tok/s`:**
   `Block.forward` llama directamente a `F.scaled_dot_product_attention`, que no expone la matriz de logits $T \times T$ (`1000 × 1000`). Sin embargo, podemos instalar un `register_forward_hook` en cada `block.qkv` (bajo `torch.no_grad()`):
   - **Compuerta rápida de coste $O(BTd_h)$ usando la invarianza ortogonal de RoPE:** Dado que $\operatorname{RoPE}_i$ es una matriz ortogonal, $\|\operatorname{RoPE}_i(q)\|_2 = \|q\|_2$ y $\|\operatorname{RoPE}_j(k)\|_2 = \|k\|_2$. Por desigualdad de Cauchy-Schwarz:
     $$S_{\max}^{(h)} \le \widehat{S}_{\max}^{(h)} := \frac{1}{\sqrt{d_h}} \left(\max_{b,i} \|q_{b,i}^{(h)}\|_2\right)\left(\max_{b,j} \|k_{b,j}^{(h)}\|_2\right)$$
     Esta cota superior cuesta microsegundos (dos normas vectoriales sin construir nunca una matriz $1000\times 1000$) y es **exacta como filtro de seguridad**: si $\widehat{S}_{\max}^{(h)} \le \tau$, está matemáticamente garantizado que $S_{\max}^{(h)} \le \tau$ y no hace falta hacer nada.
   - **Cálculo exacto solo bajo disparo:** Únicamente en las cabezas/pasos donde $\widehat{S}_{\max}^{(h)} > \tau$, el hook rota $q, k$ con `net.cos[:t], net.sin[:t]` y calcula el máximo causal exacto (p. ej. por bloques de 256 tokens para no gastar VRAM), seguido de `dist.all_reduce(..., op=dist.ReduceOp.MAX)` entre GPUs antes de `opt.step()`.
   - **Nota con `torch.compile`:** Un hook dinámico con ramas dependientes de datos puede provocar *graph breaks* en `torch.compile`. La solución limpia es: (a) registrar solo los tensores o estadísticas de norma dentro del grafo (o solo en el último microbatch fuera de `torch.compile`, o en un forward ligero sin gradiente cada $K$ pasos si se prefiere 0 *graph breaks*), o (b) calcular una cota de norma espectral pura en el optimizador $\sigma_1(W_q^{(h)})\sigma_1(W_k^{(h)}) \cdot \|x_{\text{LN}}\|^2 / \sqrt{d_h}$ (donde $\|x_{\text{LN}}\|_2 \approx \sqrt{d} = \sqrt{768}$ tras `LayerNorm`, aunque los parámetros afines $\gamma_{\text{ln1}}$ pueden escalarlo).
3. **Bono sin tocar `model.py` — Ortogonalización separada de $Q, K, V$:** En Muon/NorMuon, `qkv.weight` tiene forma `[2304, 768]`. Varios trabajos y experimentos recientes muestran que ortogonalizar `[Q; K; V]` como una única matriz `[2304, 768]` acopla los vectores singulares de $Q$, $K$ y $V$. Dentro del optimizador es trivial partir `grad_or_mom.chunk(3, dim=0)` en tres matrices `[768, 768]`, aplicar Newton-Schulz a cada una por separado (o en batch `[3, 768, 768]`) y volver a concatenar, sin cambiar ni una línea de `baseline/model.py`.

**Pros y contras de QK-Clip en EXP-02:**
- **Pros:** En régimen estable es completamente inactivo ($\gamma_h = 1$, 0 degradación de BPB); actúa como cinturón de seguridad que permite explorar LRs agresivos en Muon/NorMuon sin QK-Norm; 100 % compatible con `GPTNeoXForCausalLM`.
- **Contras:** A 97,6M parámetros y 500M tokens, si el LR está bien calibrado puede no dispararse nunca (ganancia directa en BPB = 0 por sí solo; su valor es **habilitar LRs mayores** o estabilizar golfo a 2B tokens).

---

### 2.2 Bola espectral implícita, Spectral Sphere Optimizer (SSO), Manifold Muon (Stiefel) y proyecciones de norma

La conexión profunda entre Muon y las restricciones espectrales fue formalizada entre 2025 y 2026 en tres líneas de trabajo:

#### (A) Teorema base: Muon + WD es Frank-Wolfe implícito en la bola espectral (Chen, Li & Liu, 2025, `arXiv:2506.15054`, TMLR)
En *"Muon Optimizes Under Spectral Norm Constraints"*, Chen et al. enmarcan Muon dentro de la familia $\text{Lion}-\mathcal{K}$ con la norma nuclear $\|\cdot\|_*$ y demuestran que **Muon con weight decay desacoplado resuelve implícitamente el problema restringido**:
$$\min_{W}\; \mathcal{L}(W) \qquad \text{sujeto a} \qquad \|W\|_2 \le \frac{1}{\lambda}$$
(más precisamente, cuando la actualización se escala por un factor $s$, el radio de equilibrio espectral es $R = s / \lambda$, ya que $\|W_{t+1}\|_2 \le (1 - \eta_t \lambda)\|W_t\|_2 + \eta_t s \|O_t\|_2$ con $\|O_t\|_2 \approx 1$, lo que implica que la bola $\|W\|_2 \le s/\lambda$ es invariante hacia adelante).
**Consecuencia directa para EXP-02:** Muon + WD **ya** impone una restricción suave de bola espectral sin añadir proyecciones explícitas; sin embargo, como se controla solo el *límite asintótico* $s/\lambda$ y no el radio exacto paso a paso, los pesos pueden derivar lentamente durante el entrenamiento (especialmente si $\lambda$ es pequeño o con CWD).

#### (B) Spectral Sphere Optimizer — SSO (`arXiv:2601.08393`, ICML 2026 Oral)
En *"Controlled LLM Training on Spectral Sphere"* (Microsoft Research Asia et al.), los autores señalan que Muon solo está "medio alineado" con $\mu\text{P}$: acota la norma espectral de la actualización $\|\Delta W\|_2$, pero deja libre la norma espectral del peso $\|W\|_2$. SSO fuerza a cada matriz $W$ a permanecer sobre la **esfera espectral** $\|W\|_2 = R$ (donde $R$ viene fijado por las reglas de escala $\mu\text{P}$ del módulo):
1. Estima el par singular dominante $(u_1, v_1)$ de $W$ (vía iteración de potencia).
2. Resuelve el descenso más pronunciado sobre el espacio tangente $\langle u_1 v_1^\top, \xi \rangle = 0$ sujeto a $\|\xi\|_2 \le 1$:
   $$\xi^*(\lambda) = \operatorname{Ortho}\!\left(M_t + \lambda\, u_1 v_1^\top\right)$$
   buscando el multiplicador de Lagrange $\lambda^*$ tal que:
   $$h(\lambda) := \left\langle u_1 v_1^\top,\; \operatorname{Ortho}\!\left(M_t + \lambda\, u_1 v_1^\top\right) \right\rangle = 0$$
   Como $h(\lambda)$ es estrictamente monótona en $\lambda$, se resuelve por **bisección** en 5–7 iteraciones (cada una evaluando $\operatorname{Ortho}(\cdot)$, es decir, Newton-Schulz).
3. Actualiza $W \leftarrow W - \eta_t \xi^*(\lambda^*)$ y aplica **retracción** de vuelta a la esfera espectral:
   $$W \leftarrow R \cdot \frac{W}{\|W\|_2}$$
- **Pros:** Evidencia fuerte en modelos densos 1.7B, MoE 8B-A1B y redes de 200 capas; suprime outliers de activación y supera a Muon en estabilidad y pérdida en escalas medianas/grandes.
- **Contras críticos para EXP-02:** La bisección multiplica por $5\times$–$7\times$ el número de llamadas a Newton-Schulz por paso (en 48 matrices de 97,6M parámetros, esto impacta visiblemente el `tok/s` porque el paso del optimizador no se amortiza tanto como en modelos de varios miles de millones con lotes enormes); además requiere calibrar el radio $R$ por tipo de matriz (`qkv`, `proj`, `up`, `down`).

#### (C) Manifold Muon / Stiefel (`Skewon`, `SPEL`, Modular Manifolds — Bernstein 2025; Solonko et al. 2026)
Jeremy Bernstein (*Modular Manifolds*, Thinking Machines Lab, 2025) propuso restringir matrices de pesos directamente a la **variedad de Stiefel** ($W^\top W = I$, o $W W^\top = I$ si $m < n$), donde *todos* los valores singulares valen $1$. En 2026, trabajos como **Skewon** (*"Muon on the Stiefel Manifold Admits an Exact Closed-Form Update"*, Solonko et al., 2026) y **SPEL / MCSD** (Yang & Lai, 2026) derivaron actualizaciones exactas o casi cerradas en el espacio tangente antisimétrico sin bucles duales costosos.
- **Evaluación crítica para EXP-02:** Forzar $W^\top W = I$ en **todas** las matrices de un Transformer de 97,6M parámetros es demasiado rígido: en `baseline/model.py`, las proyecciones residuales `proj` y `down` se inicializan a escala $0{,}02/\sqrt{24} \approx 0{,}004$ precisamente para empezar cerca de la identidad en la rama residual; forzarles norma espectral $=1$ (o todos sus valores singulares a $1$) rompe la escala residual y exige escalas aprendibles externas — lo cual violaría la restricción de no cambiar `baseline/model.py`! Incluso con un escalar fijo $R$, obligar a matrices rectangulares `[3072, 768]` de un MLP a tener espectro plano empobrece la capacidad en $D/N \approx 5$.

#### (D) Proyecciones ligeras en el espacio de pesos (alternativas pragmáticas a SSO/Stiefel)
Si se busca controlar la norma de pesos con un coste casi nulo y 100 % compatible con `baseline/model.py`, existen tres variantes simples post-paso:
1. **Spectral Norm Clipping duro (techo espectral):** Mantener un vector singular $v_1$ persistente por matriz (1 iteración de potencia por paso: $u_1 \leftarrow W v_1 / \|W v_1\|_2$, $v_1 \leftarrow W^\top u_1 / \|W^\top u_1\|_2$, $\sigma_1 \approx u_1^\top W v_1$) y proyectar solo si $\sigma_1 > R_{\max}$:
   $$W \leftarrow W \cdot \min\!\left(1,\; \frac{R_{\max}}{\sigma_1(W)}\right)$$
   Coste: 2 productos matriz-vector por matriz ($\approx 0{,}1\%$ del paso). Mucho más barato que SSO y sin deformar matrices que están por debajo de $R_{\max}$.
2. **Control de norma por fila / proyección hiperesférica (estilo Weight-Norm / Muown / MuonGS):**
   - **MuonGS (proyección tangencial / Gram-Schmidt):** elimina la componente radial de la actualización respecto al peso actual ($U_t^{\perp} = U_t - \frac{\langle U_t, W_t \rangle}{\|W_t\|_F^2} W_t$), desacoplando rotación y crecimiento de norma.
   - **Proyección de filas (o Frobenius):** tras `opt.step()`, proyectar cada fila $w_i$ de `up`/`qkv` (o la matriz completa) si excede un radio máximo $\|w_i\|_2 \le r_{\max}$, o mantener $\|w_i\|_2$ constante en capas precedidas de `LayerNorm`.
   - **Cuidado con `baseline/model.py`:** En `proj` y `down`, la salida entra directamente a la suma residual (`x = x + proj(...)`, `x = x + down(...)`) sin LayerNorm posterior inmediata, por lo que **no** son invariantes a escala; nunca se debe proyectar `proj` o `down` a norma fija $1$. En cambio, `qkv` y `up` sí reciben entradas de `ln1`/`ln2` y `up` alimenta GELU (no estrictamente homogénea, aunque casi lineal para $z \gg 0$). Por eso el **clipping suave o CWD** es mucho más seguro que una proyección rígida a la esfera unidad.

---

### 2.3 Decoupled Weight Decay en Muon/NorMuon: escala RMS, WD independiente del LR y grupos de parámetros

Este es uno de los puntos con mayor retorno empírico inmediato para EXP-02:

1. **Emparejamiento de RMS de actualización y por qué Muon necesita WD — Moonlight (Liu et al., 2025, `arXiv:2502.16982`):**
   - En Muon puro sin escalado por forma, el factor polar $O_t \in \mathbb{R}^{A \times B}$ (con valores singulares $= 1$) tiene $\|O_t\|_F = \sqrt{\min(A, B)}$, luego su RMS por entrada es:
     $$\operatorname{RMS}(O_t) = \sqrt{\frac{\min(A, B)}{A \cdot B}} = \frac{1}{\sqrt{\max(A, B)}}$$
   - En `baseline/model.py`, esto significa que sin corrección, `proj` (`768×768`) tendría un RMS $2\times$ mayor que `up`/`down` (`3072×768`) y $1{,}73\times$ mayor que `qkv` (`2304×768`)!
   - Moonlight introduce el factor de escala para emparejar el RMS típico de AdamW ($\approx 0{,}2$):
     $$W_t = W_{t-1} - \eta_t \left( 0{,}2 \sqrt{\max(A, B)}\, O_t + \lambda W_{t-1} \right)$$
     *(Nota: la convención original de Keller Jordan usa $\sqrt{\max(1, A/B)}$ para mantener la norma de operador $\Delta W x$ estable bajo $\mu\text{P}$, lo que difiere por un factor constante $\sqrt{B}$ cuando $A \ge B$. En EXP-02 conviene distinguir claramente qué escalado se usa porque cambia el LR óptimo y el radio $s/\lambda$!)*
   - Moonlight también demostró que **sin weight decay**, la norma RMS de los pesos y de las activaciones en Muon crece monótonamente durante entrenamientos largos hasta degradar la precisión en `bf16` y perder ventaja frente a AdamW.

2. **Equilibrio rotacional, escala temporal y WD independiente del LR:**
   - **Equilibrio Rotacional (Kosson et al., ICML 2024, `arXiv:2305.17212`):** En capas aproximadamente invariantes a escala, el balance entre el paso de actualización $\eta_t$ y el decaimiento $\eta_t \lambda$ determina la norma de equilibrio $\|W\|_\text{eq} \propto \sqrt{\eta / \lambda}$ (en AdamW) o $s/\lambda$ (en Muon), y la tasa de rotación efectiva (LR angular) $\Delta \theta \propto \sqrt{\eta \lambda}$ (AdamW) o $\eta \lambda$ (Muon).
   - **Escala temporal óptima según $D/N$ — Wang & Aitchison (`arXiv:2405.13698`) y *Power Lines* (Bergsma et al., 2025, `arXiv:2505.13738`):** La escala temporal de memoria del decaimiento es $\tau_{\text{WD}} = \frac{1}{\eta \lambda T_{\text{pasos}}}$ (o en tokens, $B / (\eta \lambda D)$). Cuando $D/N$ es pequeño (minigolfo, $D/N \approx 5{,}1$, $T = 3.906$ pasos), el producto acumulado $\sum_{t=1}^T \eta_t \lambda$ con $\eta_{\text{max}} = 6\times 10^{-4}$ y $\lambda = 0{,}1$ en el baseline de AdamW es apenas $\approx 0{,}13$ (los pesos apenas decaen un $12\%$ en todo el entrenamiento!). **Pero al pasar a Muon con $\eta_{\text{max}} \sim 0{,}01\text{–}0{,}03$**, mantener $\lambda = 0{,}1$ dispara $\sum \eta_t \lambda \approx 2{,}1\text{–}6{,}3$, contrayendo los pesos en exceso ($e^{-2} \dots e^{-6}$)!
   - **Weight Decay independiente del LR ($\lambda_{\text{ind}}$):** Precisamente por eso, muchos equipos parametrizan el decaimiento de forma desacoplada del LR pico:
     $$W_t = (1 - \tilde{\lambda}_t)\, W_{t-1} - \eta_t U_t, \qquad \text{con } \tilde{\lambda}_t = \lambda_{\text{ind}} \cdot \frac{\eta_t}{\eta_{\max}} \text{ (o } \lambda = \lambda_{\text{base}} \cdot \frac{\eta_{\text{AdamW}}}{\eta_{\text{Muon}}}\text{)}$$
     De este modo, al barrer $\eta_{\text{Muon}}$ entre $0{,}005$ y $0{,}05$, la fuerza de regularización total $\sum \tilde{\lambda}_t$ permanece constante y no colapsa la norma de los pesos al subir el LR. También permite **annealing de WD a 0** al final (como hace `modded-nanogpt` acoplando CWD al schedule lineal/coseno de LR).

3. **Política de WD por grupo de parámetros (específica para `baseline/model.py`):**
   - **Matrices ocultas 2D (`qkv`, `proj`, `up`, `down` — 87,0 % params):** Muon/NorMuon + **CWD** con $\lambda$ calibrado al LR de Muon (p. ej. si se usa escalado Moonlight $0{,}2\sqrt{\max(A,B)}$ y $\eta \sim 2\times 10^{-3}$–$4\times 10^{-3}$, $\lambda \sim 0{,}05$–$0{,}1$; si se usa escalado Jordan $\sqrt{\max(1, A/B)}$ con $\eta \sim 0{,}02$, $\lambda \sim 0{,}005$–$0{,}02$ para mantener $\eta \lambda$ en rango saludable).
   - **`emb.weight` (tied — 12,9 % params):** AdamW (o C-AdamW) con **`wd = 0.0` (o muy bajo, `0.01`)**. Razón: `emb.weight` recibe gradientes muy dispersos por la entrada (tokens poco frecuentes apenas se actualizan, por lo que `wd=0.1` los encoge hacia cero sin señal) y gradientes densos por la cabeza de salida. En prácticamente todas las recetas modernas híbridas de Muon (Moonlight, `modded-nanogpt`, AF-Muon), `emb.weight` usa `wd = 0.0` o $10\times$ menor que las matrices ocultas.
   - **Parámetros 1D (`ln1/ln2/ln` weight/bias y `qkv/proj/up/down` bias — 0,11 % params):** AdamW con `wd = 0.0` (tal como ya hace `baseline/train.py`). *(Nota: Moonlight menciona que aplicar un WD pequeño sobre `RMSNorm.gamma` ayuda a evitar crecimiento de activaciones en modelos de miles de millones y billones de tokens; en `baseline/model.py` con `LayerNorm` + bias y solo 3.906 pasos, mantener `wd = 0.0` en `ln` y sesgos es el estándar seguro, aunque puede auditarse si `ln.weight` crece).*

---

## 3. Regularización matricial innovadora en pérdida o gradiente (100 % compatible con `GPTNeoX`)

### 3.1 Soft Orthogonality, Parseval y SRIP: ¿ayudan o estorban con Muon/NorMuon?

#### Fórmulas primarias
1. **Soft Orthogonality (SO) / Parseval (Cissé et al., ICML 2017, `arXiv:1704.08847`):**
   $$\mathcal{R}_{\text{SO}}(W) = \frac{\beta}{2} \|W^\top W - I\|_F^2 \quad (\text{o } \|W W^\top - I\|_F^2 \text{ si } m < n)$$
   En Parseval Networks, el paso de proyección aproximado de primer orden tras el gradiente es:
   $$W \leftarrow (1 + \beta)\, W - \beta\, W W^\top W$$
   (nótese que esta iteración polinómica $p(W) = (1+\beta)W - \beta W W^\top W$ es formalmente análoga a un paso de Newton-Schulz, pero aplicada sobre el **peso $W$** en lugar del **momento $M$**!).
2. **Spectral Norm Regularization (Yoshida & Miyato, 2017, `arXiv:1705.10941`):**
   $$\mathcal{R}_{\text{SN}}(W) = \frac{\beta}{2}\, \|W\|_2^2 = \frac{\beta}{2}\, \sigma_1(W)^2, \qquad \nabla_W \mathcal{R}_{\text{SN}}(W) = \beta\, \sigma_1(W)\, u_1 v_1^\top$$
   Aproximado con 1 paso de iteración de potencia por iteración. Solo penaliza el mayor valor singular, no el resto del espectro.
3. **SRIP — Spectral Restricted Isometry Property (Bansal, Chen & Wang, NeurIPS 2018, `arXiv:1810.09102`):**
   $$\mathcal{R}_{\text{SRIP}}(W) = \beta\, \|W^\top W - I\|_2$$
   Reemplaza la norma Frobenius de SO por la norma espectral (aproximada mediante iteración de potencia truncada sobre $W^\top W - I$), forzando que **todos** los valores singulares de $W$ permanezcan concentrados cerca de $1$.

#### Análisis crítico: ¿ayuda o estorba si ya usamos Muon/NorMuon?
**Veredicto claro: Soft Orthogonality, Parseval y SRIP generalmente ESTORBAN con Muon/NorMuon en LLMs.** Las razones son tanto matemáticas como empíricas:
1. **Confusión entre ortogonalizar la *actualización* y ortogonalizar el *peso*:** Muon/NorMuon ortogonaliza $\Delta W$ para que el optimizador explore todas las direcciones del subespacio matricial por igual (precondicionamiento espectral), *no* porque la matriz final óptima de un LLM deba ser ortogonal. Al contrario, las matrices aprendidas en atención y MLP de LLMs convergen naturalmente a espectros no planos (con direcciones dominantes de alta señal semántica). Imponer $W^\top W \approx I$ mediante SO/Parseval/SRIP **penaliza activamente el espectro aprendido** y provoca subajuste, especialmente en 500M tokens.
2. **Incompatibilidad con la escala residual de `baseline/model.py`:** `proj` y `down` arrancan con $\|W\|_2 \ll 1$ ($\sigma = 0{,}02/\sqrt{24}$). Un término $\|W^\top W - I\|$ empujaría artificialmente sus valores singulares hacia $1$, rompiendo la inicialización residual del baseline.
3. **Coste computacional:** Calcular $W^\top W$ y retropropagarlo en las 48 matrices cada paso añade matmuls adicionales (de tamaño $768\times 3072\times 768$) que degradan `tok/s`.
4. **Única excepción razonable — Spectral Norm Regularization suave (Yoshida & Miyato) solo en $W_q, W_k$:** A diferencia de SRIP/Parseval, penalizar (o acotar) *únicamente* $\sigma_1(W_q^{(h)})$ y $\sigma_1(W_k^{(h)})$ no colapsa el resto del espectro y ataca el mismo fenómeno que QK-Clip. Aun así, **QK-Clip es estrictamente superior** porque solo actúa cuando $S_{\max}^{(h)} > \tau$ y no introduce sesgo permanente en la pérdida.

---

### 3.2 Z-loss sobre logits de salida (PaLM / Wortsman et al. / Chameleon)

#### Fórmula exacta
Dados los logits de salida $z \in \mathbb{R}^{B \times T \times V}$ producidos por `F.linear(self.ln(x), self.emb.weight)` (con $V = 16.384$), sea $Z_{b,t} = \sum_{v=1}^{V} \exp(z_{b,t,v})$ la función de partición del softmax. La pérdida auxiliar **Z-loss** (PaLM, Chowdhery et al., 2022, `arXiv:2204.02311`; analizada en escala pequeña en Wortsman et al., ICLR 2024, `arXiv:2309.14322`; adoptada en Chameleon, Meta 2024, `arXiv:2405.09818`) se define como:
$$\mathcal{L}_z = \frac{c_z}{BT} \sum_{b=1}^{B} \sum_{t=1}^{T} \left(\log Z_{b,t}\right)^2 = \frac{c_z}{BT} \sum_{b,t} \left(\operatorname{logsumexp}(z_{b,t})\right)^2$$
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \mathcal{L}_z$$
donde los valores canónicos son $c_z = 10^{-4}$ (PaLM, Wortsman et al.) o $c_z = 10^{-5}$ (Chameleon).

#### Por qué es especialmente relevante en `baseline/model.py` con Muon/NorMuon
- Debido a la invarianza a traslación del softmax ($\operatorname{softmax}(z + c\mathbf{1}) = \operatorname{softmax}(z)$), los logits pueden derivar hacia valores grandes en magnitud sin que $\mathcal{L}_{\text{CE}}$ lo impida directamente, provocando pérdida de precisión en `bf16` y picos de gradiente.
- En `baseline/model.py`, los logits salen de `emb.weight` **compartido** (`tie_word_embeddings=True`). Cuando las 48 matrices ocultas se aceleran con Muon/NorMuon a LRs altos y bajamos el weight decay de `emb.weight` a `0.0` (recomendado en §2.3), `emb.weight` pierde el freno de norma en la capa de salida. Z-loss fija $\log Z \approx 0$ de forma suave, estabilizando tanto la capa de salida como los gradientes que retropropagan hacia el último `LayerNorm` y el cuerpo de la red, **sin añadir ningún parámetro ni alterar `model.py`**.
- **Implementación exacta y coste en `baseline/train.py`:** En [baseline/train.py](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/train.py#L206), `logits_f32 = logits.float().flatten(0, 1)` **ya se materializa en FP32** para `F.cross_entropy`. Calcular:
  ```python
  logits_f32 = logits.float().flatten(0, 1)
  ce_loss = F.cross_entropy(logits_f32, targets)
  lse = torch.logsumexp(logits_f32, dim=-1)
  z_loss = 1e-4 * lse.square().mean()
  loss = ce_loss + z_loss
  ```
  (y loguear **únicamente** `ce_loss.detach()` en `window` para comparabilidad justa de pérdida/BPB) tiene un coste estimado de **< 0,5–1 % en `tok/s`** (y casi 0 % si se fusiona la `logsumexp` con la cross-entropy en Triton o `torch.compile`).
- **Riesgo / cautela:** Un $c_z$ demasiado grande ($> 10^{-3}$) sesga los logits y degrada ligeramente el BPB; con $c_z \in [10^{-5}, 10^{-4}]$ el sesgo sobre BPB en convergencia es despreciable ($\sim 10^{-4}$ nats) y Wortsman et al. muestran que ensancha drásticamente la ventana de LRs estables.

---

### 3.3 Gradient Centralization (GC), Adaptive Gradient Clipping (AGC) y Clipping Desacoplado frente a `clip_grad_norm_(1.0)`

En [baseline/train.py](file:///home/usuario/.t3/worktrees/parametro-golfo/t3-ab46de5a-594be6b12332b478/baseline/train.py#L209) se ejecuta actualmente:
```python
torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)  # CLIP = 1.0 global
```

#### (A) ¿Frena o distorsiona el clipping global a Muon/NorMuon?
**Sí, hay un problema sutil pero real al mezclar Muon/NorMuon y AdamW bajo un único `clip_grad_norm_(1.0)` global:**
1. **Acoplamiento entre grupos incompatibles:** La norma global es $\|g_{\text{global}}\|_2 = \sqrt{\|g_{\text{Muon}}\|_2^2 + \|g_{\text{emb}}\|_2^2 + \|g_{\text{1D}}\|_2^2}$. Un pico en `emb.weight` o en los `LayerNorm` recorta los gradientes de las 48 matrices ocultas (y viceversa).
2. **Invarianza a escala de Muon vs acumulación de momento:**
   - Si se aplicara clipping **después** de Newton-Schulz (error frecuente en wrappers de ZeRO/DeepSpeed), se destruiría el escalado espectral de Muon y el rendimiento colapsaría.
   - Aplicado **antes** del optimizador (como en `train.py` L209), el paso de Newton-Schulz es invariante a la escala global de $M_t$, **pero** el acumulador de momento $M_t = \beta M_{t-1} + (1-\beta) G_t$ (o $M_t = \beta M_{t-1} + G_t$) **no** lo es: recortar $G_t$ en un paso atípico reduce el peso relativo de ese lote ruidoso frente al historial $M_{t-1}$, lo cual es *útil* contra lotes corruptos/spikes, siempre que el recorte responda a la propia norma del grupo Muon y no a `emb.weight`.
   - En los primeros pasos o con LRs altos, un techo global rígido de `1.0` puede estar activo casi constantemente, reduciendo artificialmente la razón señal/memoria del momento en Muon y amortiguando el paso efectivo en `emb.weight`.
3. **Solución recomendada — Per-group clipping (o per-layer/AGC suave):**
   - Separar explícitamente el clipping: `clip_grad_norm_(adamw_params, 1.0)` por un lado, y para `muon_params` probar: (i) `clip_grad_norm_(muon_params, 1.0)` separado, (ii) sin clipping en Muon (o umbral más holgado `2.0`–`5.0`, aprovechando la ortogonalización), o (iii) **AGC por tensor/fila**.

#### (B) Adaptive Gradient Clipping — AGC (Brock et al., NFNets, ICML 2021, `arXiv:2102.06171`)
Fórmula exacta por unidad (fila $i$ de una matriz $W$, o matriz completa):
$$G_i^{\text{clip}} = \begin{cases} \lambda_{\text{AGC}}\, \dfrac{\|W_i\|_F^*}{\|G_i\|_F}\, G_i & \text{si } \dfrac{\|G_i\|_F}{\|W_i\|_F^*} > \lambda_{\text{AGC}} \\[6pt] G_i & \text{en otro caso} \end{cases}, \qquad \|W_i\|_F^* = \max\!\left(\|W_i\|_F,\, \epsilon_{\text{min}}\right)$$
con valores típicos $\epsilon_{\text{min}} = 10^{-3}$ y $\lambda_{\text{AGC}} \in [0{,}01, 0{,}1]$ (en Transformers con AdamW/Muon, suele requerirse $\lambda_{\text{AGC}}$ más holgado, p. ej. $0{,}1$–$0{,}5$, sobre todo al inicio porque `proj`/`down` tienen $\|W\|_F$ pequeña).
- **Interacción con Muon/NorMuon:** En NorMuon (`arXiv:2510.05491`), la normalización adaptativa por neurona (fila) *después* de Newton-Schulz ya controla la varianza por fila. Aplicar AGC por fila **antes** del momento puede actuar como un protector local contra filas con gradientes explosivos (p. ej. cabezas de atención o neuronas GELU muertas/saturadas) sin frenar el resto de la matriz. Sin embargo, añade sensibilidad a $\lambda_{\text{AGC}}$ respecto a la escala de inicialización `0.02 / sqrt(24)` de `proj` y `down`.

#### (C) Gradient Centralization — GC (Yong et al., ECCV 2020, `arXiv:2004.01461`)
Fórmula exacta para una matriz de pesos $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$:
$$\Phi_{\text{GC}}(G) = G - \frac{1}{d_{\text{in}}} \left(G \mathbf{1}_{d_{\text{in}}}\right) \mathbf{1}_{d_{\text{in}}}^\top = G \left(I - \frac{1}{d_{\text{in}}}\mathbf{1}\mathbf{1}^\top\right)$$
es decir, restar la media de cada fila a lo largo de la dimensión de entrada (`g = g - g.mean(dim=-1, keepdim=True)`).
- **Evaluación crítica para `baseline/model.py` + Muon/NorMuon:**
  - En `qkv` y `up`, la entrada proviene de `LayerNorm` (`ln1`, `ln2`), cuyas activaciones ya tienen media cero (salvo el sesgo afín de LN); por tanto, proyectar fuera la dirección $\mathbf{1}$ en el espacio de entrada aporta poco.
  - En `proj` y `down`, la entrada proviene de la atención o de GELU (que no tiene media cero, especialmente GELU $\ge -0{,}17$); centrar las filas de $G_{\text{down}}$ impide ajustar la componente DC de la salida de GELU hacia la rama residual (forzando a que todo recaiga en `down.bias`).
  - Además, multiplicar por el proyector $(I - \frac{1}{d_{\text{in}}}\mathbf{1}\mathbf{1}^\top)$ reduce en 1 el rango del gradiente antes de Newton-Schulz.
  - **Evidencia empírica en LLMs:** GC se validó en CNNs/ViTs de visión; en preentrenamiento de LLMs modernos con Pre-LN + Muon no hay evidencia sólida de mejora en BPB. Prioridad baja.

---

## 4. Tabla de innovación clasificada para EXP-02

Todas las entradas respetan estrictamente la restricción de **no tocar `baseline/model.py` ni el formato `GPTNeoXForCausalLM`**.

| Técnica / Innovación | (a) Impacto esperado en BPB (100M / 500M tokens) | (b) Rigor y evidencia empírica | (c) Complejidad de impl. y coste en `tok/s` | (d) Riesgo de inestabilidad | Prioridad EXP-02 |
|---|---|---|---|---|---|
| **1. Cautious Weight Decay (CWD)** en Muon/NorMuon (y opcionalmente AdamW) (`arXiv:2510.12402`) | **Alto (positivo):** mejora consistente en pérdida/PPL sin frenar crecimiento temprano en $D/N \approx 5$ | **Muy alto:** teoría bilevel/sliding-mode + resultados LLM 100M–multi-B + récords `modded-nanogpt` | **Trivial** (2 líneas en `step()`), **< 0,3 %** overhead, 0 VRAM | **Muy bajo** (drop-in, 0 HPs nuevos) | **Tier 1 (Imprescindible)** |
| **2. WD desacoplado por grupo + escala RMS Moonlight + WD independiente del LR** (`emb.weight` `wd=0`, matrices con CWD escalado a $\eta_{\text{Muon}}$) | **Alto (positivo):** evita sobre-decaimiento al subir LR de Muon y evita dañar tokens raros en `emb.weight` | **Muy alto:** Moonlight (`arXiv:2502.16982`), Kosson et al. (`2305.17212`), Power Lines (`2505.13738`) | **Trivial** (grupos de params + fórmula de $\lambda$), **0 %** overhead | **Muy bajo** (reduce riesgo de colapso de norma) | **Tier 1 (Imprescindible)** |
| **3. Separar `qkv` en 3 bloques `[768, 768]` dentro de Muon/NorMuon** (sin tocar `model.py`) | **Medio-Alto (positivo):** evita acoplamiento espectral espurio entre $Q, K, V$ en Newton-Schulz | **Alto:** práctica consolidada en implementaciones de Muon/NorMuon en Transformers con QKV fusionado | **Baja** (`.chunk(3, dim=0)` o NS batched `[3,768,768]`), **~0 %** (incluso más rápido que NS en `[2304,768]`) | **Muy bajo** | **Tier 1 (Probar pronto)** |
| **4. Clipping desacoplado por grupo** (`adamw` separado de `muon`, probar relajar/quitar clip en `muon`) | **Bajo-Medio (positivo):** elimina acoplamiento `emb` $\leftrightarrow$ matrices ocultas y permite mejor dinámica de momento | **Medio-Alto:** análisis de invarianza espectral de Muon y prácticas en híbridos Muon+AdamW | **Trivial** (2 llamadas a `clip_grad_norm_`), **0 %** overhead | **Bajo** (monitorear grad norm por grupo) | **Tier 1 (Fácil y limpio)** |
| **5. Z-loss en logits de salida** ($c_z \in [10^{-5}, 10^{-4}]$) (`arXiv:2204.02311`, `2309.14322`, `2405.09818`) | **Neutro directo / Medio indirecto:** permite `wd=0` en `emb.weight` y LRs mayores sin deriva de logits | **Muy alto:** PaLM, Wortsman et al. (ICLR 2024), Chameleon | **Trivial** (2 líneas sobre `logits.float()` ya existente), **0,5–1 %** overhead | **Muy bajo** (si $c_z \le 10^{-4}$) | **Tier 2 (Seguro de estabilidad)** |
| **6. QK-Clip / MuonClip adaptado vía hook + compuerta Cauchy-Schwarz** (escalando `qkv.weight` y `qkv.bias` por cabeza) (`arXiv:2507.20534`) | **Neutro directo / Medio-Alto indirecto:** desbloquea LRs agresivos sin QK-Norm; crucial si aparecen spikes o al escalar a golfo (2B) | **Muy alto:** Kimi K2 (15,5T tokens sin un solo loss spike) | **Media** (hook en `block.qkv` + cuidado con `torch.compile` + `all_reduce` + sesgos), **< 1–2 %** con compuerta CS | **Bajo** (inactivo mientras $S_{\max}^{(h)} \le \tau$) | **Tier 2 (Seguro si hay spikes / LR alto)** |
| **7. C-AdamW (Cautious Optimizer)** solo en grupo auxiliar (`emb.weight` + 1D) (`arXiv:2411.16085`) | **Bajo-Medio (positivo):** acelera convergencia de `emb.weight` (12,9 % de params) sin romper NS de Muon | **Alto:** ICLR 2025, hasta $1{,}47\times$ en LLaMA con C-AdamW | **Trivial** (2 líneas en AdamW auxiliar), **< 0,3 %** overhead | **Bajo** | **Tier 2 (Ablación limpia)** |
| **8. Spectral Norm Clipping duro ligero** (1 power-iter/paso, techo $R_{\max}$ en $\|W\|_2$) | **Bajo / Neutro:** evita deriva tardía si CWD deja crecer demasiado $\|W\|_2$, pero redundante si WD/CWD está bien ajustado | **Medio:** corolario práctico de `arXiv:2506.15054` y `2601.08393` | **Baja-Media** (estado $v_1$ por matriz + 2 matvecs/paso), **~0,5–1 %** overhead | **Medio** (requiere elegir $R_{\max}$ por tipo de capa para no subajustar) | **Tier 3 (Exploratorio)** |
| **9. Spectral Sphere Optimizer (SSO)** (`arXiv:2601.08393`) | **Incierto / Medio en escalas mayores:** buena ganancia en 1.7B+, pero en 97,6M/500M puede no compensar coste ni sensibilidad a $R$ | **Alto (ICML Oral 2026):** probado en 1.7B denso y 8B MoE | **Alta** (power-iter + 5–7 bisecciones de NS por paso + retracción + radios $R$ por capa), **10–25 %** overhead en `tok/s` a 97M | **Medio** (sensible a elección de radios $R$ en `proj`/`down`) | **Tier 3 (Solo si sobra presupuesto)** |
| **10. C-Muon (máscara de Liang et al. aplicada a Muon)** | **Neutro o Negativo post-NS** (rompe ortogonalidad); **Bajo** si se aplica pre-NS sobre el momento | **Bajo en Muon:** evidencia fuerte solo en C-AdamW/C-Lion; mención preliminar en Muon | **Baja**, **< 0,5 %** overhead | **Medio** (degrada espectro si es post-NS) | **Tier 3/4 (Solo variante pre-NS)** |
| **11. Adaptive Gradient Clipping (AGC)** (`arXiv:2102.06171`) | **Neutro / Bajo:** NorMuon ya normaliza por fila; riesgo de frenar `proj`/`down` por su init pequeña | **Alto en visión (NFNets), Bajo en LLMs con Muon** | **Baja**, **~0,5 %** overhead | **Medio** (sensible a $\lambda_{\text{AGC}}$ vs init $0{,}02/\sqrt{24}$) | **Tier 3/4 (Secundario)** |
| **12. Manifold Muon en Stiefel (`Skewon` / `SPEL`)** | **Negativo o Neutro en 97,6M sin cambiar `model.py`:** espectro plano forzado y conflicto con escala residual de `proj`/`down` | **Medio-Alto teórico (2025–2026),** evidencia limitada frente a NorMuon+CWD en LLMs pequeños sin factores de escala | **Alta**, **5–15 %** overhead | **Alto** (choca con init residual de `model.py`) | **Tier 4 (Descartar en EXP-02)** |
| **13. Soft Orthogonality / Parseval / SRIP en la pérdida** (`1704.08847`, `1810.09102`) | **Negativo:** lucha contra el espectro aprendido y es redundante/contradictorio con Muon/NorMuon | **Alto en CNNs (2017–2018), Nulo/negativo en LLMs con Muon** | **Media** (matmuls extra en backward), **3–8 %** overhead | **Medio-Alto** (subajuste en $D/N \approx 5$) | **Tier 4 (Descartar)** |
| **14. Gradient Centralization (GC)** (`arXiv:2004.01461`) | **Neutro o Negativo:** redundante tras Pre-LN y perjudica componente DC en `down`/`proj` | **Medio en CNNs, Bajo/nulo en LLMs Pre-LN + Muon** | **Trivial**, **< 0,3 %** overhead | **Bajo-Medio** | **Tier 4 (Descartar)** |

---

## 5. Hoja de ruta práctica recomendada para EXP-02

Para maximizar la probabilidad de batir con margen la referencia oficial de minigolfo (**1,1688 BPB ponderado**) con experimentos limpios a 100M tokens (piloto rápido) y validación completa a 500M tokens:

1. **Bloque base de regularización matricial (Tier 1 — incluir desde la primera ablación de Muon/NorMuon):**
   - **Cautious Weight Decay (CWD)** sobre las 48 matrices ocultas 2D con $\lambda$ parametrizado de forma independiente del LR (o ajustado al escalado RMS de Moonlight $0{,}2\sqrt{\max(A,B)}$).
   - **Separación de grupos de WD:** `emb.weight` con `wd = 0.0` (o `0.01`), parámetros 1D con `wd = 0.0`.
   - **Ortogonalización por bloques de `qkv` (`3 × [768, 768]`)** dentro del optimizador (comparar frente a `qkv` monolítico `[2304, 768]`).
   - **Clipping desacoplado por grupo:** separar `adamw_params` (`clip=1.0`) de `muon_params` (probar `clip=1.0` separado vs sin clip).
2. **Bloque de estabilización para empujar el LR más allá de la frontera estable (Tier 2 — ablación controlada):**
   - Añadir **Z-loss** ($c_z = 10^{-4}$ y $10^{-5}$) si se observa crecimiento en `logsumexp(logits)` o en `emb.weight.norm()` al poner `wd_emb = 0.0` y subir el LR.
   - Añadir **QK-Clip con compuerta Cauchy-Schwarz** ($\tau = 100$, $\alpha = 0{,}5$, escalando `qkv.weight` y `qkv.bias` por cabeza) si se observan picos de pérdida o crecimiento de $S_{\max}^{(h)}$ al explorar LRs altos (y como seguro obligatorio si la receta ganadora se lleva después a **golfo / 2B tokens**).
   - Probar **C-AdamW** exclusivamente en el grupo auxiliar (`emb.weight` + 1D) junto con NorMuon + CWD en el tronco.
3. **Métricas de diagnóstico recomendadas en `log.jsonl` (coste mínimo cada 25 pasos):**
   - Norma RMS media y norma espectral aproximada (1 power-iter) de `qkv`, `proj`, `up`, `down`, más norma RMS de `emb.weight`.
   - Cota rápida Cauchy-Schwarz $\max_h \widehat{S}_{\max}^{(h)}$ de logits de atención y media de `logsumexp(logits)` de salida.
   - Normas de gradiente separadas: `grad_norm_muon` y `grad_norm_adamw`.
   Estas métricas permiten diagnosticar en minutos (en un piloto de 100M tokens) si la receta está limitada por deriva espectral, explosión de atención sin QK-Norm o deriva de logits de salida.

---

## 6. Referencias primarias

1. **Cautious Weight Decay (CWD):** Chen, L., Li, J., Liang, K., Su, B., Xie, C., Pierse, N. W., Liang, C., Lao, N., & Liu, Q. (2025). *Cautious Weight Decay*. `arXiv:2510.12402`.
2. **Cautious Optimizers (C-AdamW, C-Lion, C-Muon):** Liang, K., Chen, L., Liu, B., & Liu, Q. (2024/2025). *Cautious Optimizers: Improving Training with One Line of Code*. ICLR 2025. `arXiv:2411.16085`.
3. **Moonlight / Muon escalable:** Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., Qin, Y., Xu, W., Lu, E., Yan, J., Chen, Y., Zheng, H., Liu, Y., Liu, S., Yin, B., He, W., Zhu, H., Wang, Y., Wang, J., Dong, M., Zhang, Z., Kang, Y., Zhang, H., Xu, X., Zhang, Y., Wu, Y., Zhou, X., & Yang, Z. (2025). *Muon is Scalable for LLM Training*. `arXiv:2502.16982`.
4. **NorMuon:** Li, Z., Liu, L., Liang, C., Chen, W., & Zhao, T. (2025). *NorMuon: Making Muon more efficient and scalable*. `arXiv:2510.05491`.
5. **Kimi K2 / MuonClip / QK-Clip:** Kimi Team / Moonshot AI (2025). *Kimi K2: Open Agentic Intelligence*. `arXiv:2507.20534`.
6. **Muon como optimización bajo restricción de norma espectral (Frank-Wolfe / Lion-$\mathcal{K}$):** Chen, L., Li, J., & Liu, Q. (2025). *Muon Optimizes Under Spectral Norm Constraints*. TMLR. `arXiv:2506.15054`.
7. **Spectral Sphere Optimizer (SSO):** *Controlled LLM Training on Spectral Sphere* (2026). ICML 2026 (Oral). `arXiv:2601.08393`.
8. **Manifold Muon / Stiefel:** Bernstein, J. (2025). *Modular Manifolds*. Thinking Machines Lab. / Solonko, M., Molozhavenko, A., & Rakhuba, M. (2026). *Muon on the Stiefel Manifold Admits an Exact Closed-Form Update* (Skewon).
9. **Equilibrio rotacional y leyes de escala de Weight Decay:** Kosson, A., Messmer, B., & Jaggi, M. (2024). *Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks*. ICML 2024. `arXiv:2305.17212`. / Wang, X., & Aitchison, L. (2024). *How to set AdamW's weight decay as you scale model and dataset size*. `arXiv:2405.13698`. / Bergsma, S., Dey, N., Gosal, G., Gray, G., Soboleva, D., & Hestness, J. (2025). *Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training*. `arXiv:2505.13738`.
10. **Z-loss e inestabilidades en escala pequeña:** Chowdhery, A. et al. (2022). *PaLM: Scaling Language Modeling with Pathways*. `arXiv:2204.02311`. / Wortsman, M., Liu, P. J., Xiao, L. et al. (2023/2024). *Small-scale proxies for large-scale Transformer training instabilities*. ICLR 2024. `arXiv:2309.14322`. / Chameleon Team, Meta FAIR (2024). *Chameleon: Mixed-Modal Early-Fusion Foundation Models*. `arXiv:2405.09818`.
11. **Regularización de ortogonalidad y norma espectral:** Cissé, M., Bojanowski, P., Grave, E., Dauphin, Y., & Usunier, N. (2017). *Parseval Networks: Improving Robustness to Adversarial Examples*. ICML 2017. `arXiv:1704.08847`. / Yoshida, Y., & Miyato, T. (2017). *Spectral Norm Regularization for Improving the Generalizability of Deep Learning*. `arXiv:1705.10941`. / Bansal, N., Chen, X., & Wang, Z. (2018). *Can We Gain More from Orthogonality Regularizations in Training Deep CNNs?* NeurIPS 2018. `arXiv:1810.09102`.
12. **Gradient Centralization y Adaptive Gradient Clipping:** Yong, H., Huang, J., Hua, X., & Zhang, L. (2020). *Gradient Centralization: A New Optimization Technique for Deep Neural Networks*. ECCV 2020. `arXiv:2004.01461`. / Brock, A., De, S., Smith, S. L., & Simonyan, K. (2021). *High-Performance Large-Scale Image Recognition Without Normalization* (NFNets / AGC). ICML 2021. `arXiv:2102.06171`.
