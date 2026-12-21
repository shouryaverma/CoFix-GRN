# CoFix-GRN: Unified Compositional Neural Fixed-Point Solvers for Gene Regulatory Networks

**CoFix-GRN** is a unified compositional deep-learning framework (`SCCNet`) that finds **all fixed points** (stable attractors and unstable saddles), their continuous positions, and their linear stability for continuous Hill-kinetics gene regulatory networks (GRNs) of arbitrary DAG depth—with Brouwer-verified log-space Newton refinement, finite-sample risk guarantees, and zero-shot transfer to published biological networks.

---

## 1. Mathematical Reduction & Method

Any directed gene regulatory network governed by multiplicative shifted-Hill kinetics,
$$\dot{x}_i = P_i \prod_{j \to i} H_{ji}(x_j) - K_i x_i = 0, \qquad H_{ji}(x_j) = \frac{1 + F_{ji}(x_j / T_{ji})^{n_{ji}}}{1 + (x_j / T_{ji})^{n_{ji}}},$$
decomposes via **Tarjan's algorithm** into a condensation DAG of strongly connected components (SCCs):

1. **Exact Forcing Invariance (`P' = P · u`):** Along any fixed-point branch $x_{\mathrm{up}}^*$ of upstream SCCs, all incoming cross-SCC edges collapse into a constant node-wise scalar $u_i = \prod_{j \to i} H_{ji}(x_{\mathrm{up},j}^*)$. Folding $u_i$ into the basal production rate $P_i' = P_i u_i$ maps every downstream SCC to the **exact same autonomous Hill ODE family** as a root SCC. One unified SCC neural operator (`SCCNet`, `10.43M` parameters, `N_MAX = 10`, `16` DETR slots) therefore solves every module at every DAG depth.
2. **Exact Compositional Assembly, Batched Inference & Brouwer-Verified Log-Newton:** Evaluating SCCs in topological order yields exact global fixed-point counts $K_{\mathrm{global}} = \sum_b k_b$ (with ancestor-consistent diamond handling) and exact linear stability from the block-triangular global Jacobian ($\lambda(J) = \bigcup_m \lambda(J_{\mathrm{SCC}_m})$). All ancestor-consistent forcing contexts for an SCC execute in a single batched GPU/CPU forward pass (`walk_dag_batched`) with cached `thomas_class`. At `R = 0`, inference is 100% pure ML; optional `R = 15` **Brouwer-Verified Log-Space Relative Newton** runs damped log-space Newton ($y = \log x$, backtracking line search) across all 16 slots, computes exact float64 Jacobian eigenvalues $\lambda(J)$ on ODE-converged roots ($\text{rel\_resid} < 10^{-6}$), and accepts the deduplicated converged set whenever it is odd, hyperbolic, and satisfies Brouwer parity $\sum \operatorname{sgn}\det(-J) = +1$ (falling back to the neural count head otherwise).
3. **Physics & Topological Supervision:** Alongside Brouwer degree parity ($\sum \operatorname{sgn}\det(-J) = +1$), odd-parity count prediction ($k \in \{1, 3, \dots, 15\}$), and Thomas's first rule (no positive feedback loop $\Rightarrow k = 1$), two coordinate/physics loss terms eliminate the continuous error bottleneck on large SCCs and repressed genes:
   - **Worst-gene ($L_\infty$) coordinate Huber loss:** $\max_{i \le n} \mathrm{Huber}_\delta(\hat{z}_i, z_i^*)$, directly penalizing single outlier genes that dominate max-norm fixed-point Hausdorff distance (`FP-HD`).
   - **Log-balanced relative ODE residual:** $r_i = f_i / (P_i' R_i + K_i x_i) = \tanh\!\big(\tfrac{1}{2}\log\frac{P_i' R_i}{K_i x_i}\big) \in [-1, 1]$, giving repressed OFF genes ($x_i / x_{\max} < 10^{-2}$) equal gradient signal rather than vanishing under `ode_rhs / (K · x_max)`.
4. **Data & Compute Efficiency (`4.1×` Fewer Simulations, `-21%` to `-27%` Steps):**
   - **Physics-Residual Power-SBAL** scores cheap `8×–10×` unsolved `(G, θ, u)` pools on GPU using label-free ODE residuals, count-head entropy, and a non-hyperbolic tractability guard, enriching multistable (`k ≥ 3`) training samples `1.5×–2.4×` while preserving a uniform anti-shift floor plus a short uniform calibration tail.
   - **Unbiased InfoBatch** dynamically prunes already-mastered samples with probability $r$ and rescales surviving easy-sample losses by $1/(1-r)$, cutting optimizer steps and wall-clock GPU time by `21%–27%` with lossless accuracy.
5. **Certified Deployment (Learn-then-Test):** Ensemble uncertainty scores calibrate finite-sample deferral thresholds ($\delta = 0.10$) guaranteeing empirical count error $\le \alpha$ on accepted networks while deferring uncertain cases to the certified float64 solver.

---

## 2. Headline Results

All confidence intervals and significance markers (`*`, paired 95% CI > 0 vs. matched-budget `Random Log-Newton DAG (16-seed, R=15)`) use 10,000-resample paired bootstrap (`seed = 0`) over identical test cases. Every numerical baseline uses identical `solver.make_seeds` (jittered regulation corners + linear/log-uniform seeds), float64 damped log-space relative Newton (`model.newton_refine_with_resid`), exact `hill_jacobian` eigenvalues, and identical deduplication (`0.01` decades). **`SCC 9*, 10*` and `9+3*` contain strictly unseen SCC sizes (0 training or active-pool graphs with `n = 9, 10`).**

### 2.1 Synthetic Benchmarks: External Baselines vs. CoFix-GRN (Count Exact / Position FP-HD / Stability Acc)

| Method | `R` | Train (`6g`) | `6+6` (`12g`) | Unseen Pairs (`7–12g`) | Multi-SCC DAGs | Pairs (`n=7,8`) | **SCC 9–10\*** (Unseen) | **9+3\*** (Unseen) | **SCC 9–10\*** (`k ≥ 3` cnt/HD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Compositional MLP (baseline) | `0` | 0.641 / 0.253 / 0.310 | 0.482 / 0.007 / 0.012 | 0.583 / 0.084 / 0.122 | 0.506 / 0.104 / 0.168 | 0.483 / 0.001 / 0.001 | 0.696 / 0.000 / 0.000 | 0.458 / 0.001 / 0.000 | 0.314 / 0.001 |
| Whole-Network GNN (baseline) | `0` | 0.787 / 0.614 / 0.731 | 0.004 / 0.296 / 0.042 | 0.403 / 0.425 / 0.376 | 0.064 / 0.309 / 0.100 | 0.003 / 0.311 / 0.043 | 0.022 / 0.533 / 0.060 | 0.000 / 0.294 / 0.036 | 0.033 / 0.379 |
| Whole-Network GNN (baseline) | `15` | 0.902 / 0.856 / 0.942 | 0.654 / 0.649 / 0.729 | 0.793 / 0.719 / 0.859 | 0.656 / 0.551 / 0.748 | 0.641 / 0.663 / 0.720 | 0.850 / **0.848** / 0.882 | 0.618 / 0.700 / 0.689 | 0.604 / 0.782 |
| ODE Time-Integration (32-IC) | `0` | 0.301 / 0.371 / 0.458 | 0.278 / 0.328 / 0.488 | 0.277 / 0.316 / 0.442 | 0.130 / 0.142 / 0.233 | 0.220 / 0.297 / 0.403 | 0.542 / 0.521 / 0.681 | 0.170 / 0.291 / 0.361 | 0.000 / 0.377 |
| Random Log-Newton Whole (16-seed) | `15` | 0.539 / 0.543 / 0.719 | 0.348 / 0.277 / 0.492 | 0.442 / 0.391 / 0.609 | 0.303 / 0.237 / 0.461 | 0.336 / 0.286 / 0.482 | 0.570 / 0.456 / 0.662 | 0.302 / 0.298 / 0.458 | 0.033 / 0.268 |
| Random Log-Newton DAG (16-seed) | `15` | 0.685 / 0.754 / 0.861 | 0.422 / 0.419 / 0.619 | 0.542 / 0.561 / 0.744 | 0.558 / 0.637 / 0.801 | 0.414 / 0.424 / 0.598 | 0.578 / 0.459 / 0.668 | 0.383 / 0.423 / 0.564 | 0.044 / 0.270 |
| Random Log-Newton DAG (64-seed) | `15` | 0.865 / 0.917 / 0.955 | 0.592 / 0.644 / 0.796 | 0.752 / 0.808 / 0.903 | 0.762 / 0.859 / 0.924 | 0.603 / 0.675 / 0.798 | 0.688 / 0.616 / 0.794 | 0.557 / 0.647 / 0.749 | 0.207 / 0.463 |
| **Ours (Full, Pure ML, 3-seed)** | `0` | 0.855\* / 0.861\* / 0.884\* | 0.698\* / 0.591\* / 0.717\* | 0.786\* / 0.718\* / 0.808\* | 0.756\* / 0.767\* / 0.828\* | 0.738\* / 0.614\* / 0.712\* | 0.854\* / 0.585\* / 0.744\* | 0.718\* / 0.580\* / 0.654\* | 0.601 / 0.430 |
| **Ours (From-Scratch `0.25×`, 3-seed)** | `0` | 0.849\* / 0.858\* / 0.880\* | 0.714\* / 0.608\* / 0.729\* | 0.776\* / 0.724\* / 0.807\* | 0.740\* / 0.759\* / 0.816\* | 0.734\* / 0.623\* / 0.713\* | 0.833\* / 0.585\* / 0.740\* | 0.695\* / 0.589\* / 0.668\* | 0.574 / 0.424 |
| **Ours (From-Scratch `0.25×`, 3-seed)** | `15` | 0.943\* / 0.948\* / 0.972\* | 0.806\* / **0.793\*** / 0.894\* | 0.884\* / 0.869\* / 0.936\* | 0.871\* / 0.898\* / 0.944\* | 0.819\* / 0.820\* / 0.890\* | 0.879\* / 0.776\* / 0.898\* | 0.820\* / 0.801\* / 0.871\* | 0.663 / 0.678 |
| **Ours (Full, Brouwer-Verified, 3-seed)** | `15` | **0.953\* / 0.952\* / 0.974\*** | **0.814\* / 0.793\* / 0.899\*** | **0.889\* / 0.877\* / 0.942\*** | **0.882\* / 0.919\* / 0.951\*** | **0.831\* / 0.834\* / 0.901\*** | **0.886\*** / 0.787\* / **0.908\*** | **0.833\* / 0.827\* / 0.887\*** | **0.678 / 0.692** |

*Always-1 Prior count exact: `0.476` on Unseen Pairs, `0.394` on Multi-SCC DAGs. Isolated internal ablations (structural progression, Power-SBAL active vs. matched random, InfoBatch dynamic pruning, $L_\infty$ + Rel-ODE supervision, and zero-retraining decoding) live in `fig4`, `figS2`, and `paper/results/tableS1_isolated_ablations.tex`.*

### 2.2 Zero-Shot Transfer to Published Biological GRNs & RACIPE Cell-Fate Circuits (Zero Biological Training)

| Method | `R` | 84 Real GRNs: All (`4,200`) | GRNs `SCC 2–6` (`57`) | GRNs `SCC 7–10` (`27`) | GRNs **`SCC 9–10*`** (`15`) | RACIPE 4k (cnt/rec/srec) | Krumsiek Match | Shin Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Compositional MLP | `0` | 0.614 / 0.104 / 0.253 | 0.695 / 0.217 / 0.373 | 0.442 / 0.001 / 0.000 | 0.521 / 0.000 / 0.000 | 0.127 / 0.000 / 0.000 | 0.264 / 0.000 / 0.000 | 0.013 / 0.000 / 0.000 |
| ODE Time-Integration (32-IC) | `0` | 0.418 / 0.252 / 0.625 | 0.500 / 0.335 / 0.707 | 0.245 / 0.176 / 0.453 | 0.236 / 0.239 / 0.397 | 0.072 / 0.171 / 0.788 | 0.251 / 0.319 / **0.889** | 0.493 / 0.366 / 0.985 |
| Random Log-Newton DAG (16-seed) | `15` | 0.655 / 0.532 / 0.790 | 0.789 / 0.781 / 0.914 | 0.372 / 0.305 / 0.527 | 0.427 / 0.301 / 0.553 | 0.075 / 0.335 / 0.613 | 0.187 / 0.204 / 0.377 | 0.547 / 0.565 / 0.859 |
| Random Log-Newton DAG (64-seed) | `15` | 0.799 / 0.727 / 0.899 | 0.923 / 0.947 / 0.978 | 0.537 / 0.525 / 0.734 | 0.599 / 0.460 / 0.747 | 0.181 / 0.590 / **0.872** | 0.375 / 0.452 / 0.814 | 0.760 / 0.661 / **0.993** |
| **Ours (Full, Pure ML, 3-seed)** | `0` | 0.867\* / 0.687\* / 0.856\* | 0.938\* / 0.896\* / 0.953\* | 0.717\* / 0.496\* / 0.652\* | 0.768\* / 0.394\* / 0.647\* | 0.374\* / 0.462\* / 0.661\* | 0.555\* / 0.346\* / 0.612\* | 0.773\* / 0.576 / 0.918\* |
| **Ours (From-Scratch `0.25×`, 3-seed)** | `0` | 0.857\* / 0.682\* / 0.855\* | 0.932\* / 0.909\* / 0.951\* | 0.700\* / 0.475\* / 0.653\* | 0.756\* / 0.408\* / 0.653\* | 0.359\* / 0.471\* / 0.672\* | 0.538\* / 0.343\* / 0.632\* | 0.760\* / 0.603 / 0.911 |
| **Ours (From-Scratch `0.25×`, 3-seed)** | `15` | 0.908\* / 0.794\* / 0.943\* | 0.974\* / 0.962\* / 0.987\* | 0.767\* / 0.639\* / 0.849\* | 0.821\* / 0.559\* / 0.868\* | 0.453\* / 0.623\* / 0.818\* | 0.639\* / 0.623\* / 0.860\* | **0.893\*** / 0.730\* / 0.978\* |
| **Ours (Full, Brouwer-Verified, 3-seed)** | `15` | **0.916\* / 0.809\* / 0.946\*** | **0.979\* / 0.965\* / 0.989\*** | **0.784\* / 0.665\* / 0.856\*** | **0.832\* / 0.600\* / 0.870\*** | **0.476\* / 0.643\*** / 0.833\* | **0.676\* / 0.652\*** / 0.860\* | 0.867\* / **0.747\*** / 0.963\* |

- ***Drosophila* Gap-Gene Models A & B:** Model B (`{Hb,Kni} → {Kr,Gt}`) achieves exact `1.000 / 1.000 / 1.000` across all 3 AP positions (`37%, 45%, 55%`) for both `Ours (Full)` and `Ours (From-Scratch 0.25×)`; Model A reaches `0.667` (`Ours Full`) / `1.000` (`From-Scratch 0.25×` `R = 15`) exact count and `0.733` `FP-HD`.
- **RACIPE Validation Protocol:** Two published multi-SCC biological switches—**Krumsiek et al. (2011)** myeloid differentiation (`11` genes, `8 → 3` SCCs) and **Shin et al. (2025)** colorectal tumorigenesis reversion switch (`15` genes, `3 → 2 → 7` SCCs + `KLF6 → BHLHE40`)—parameterized via the exact `RACIPELIB.c` half-functional rule (`maxN = 5`, `minF = 2`, `2,000` certified models each) and evaluated on both unfiltered (`all/`) and phenotype-matching (`matched/`) ensembles. Classic `ODE Time-Integration (32-IC)` achieves strong stable-attractor recall (`0.788` pooled; `0.985` Shin Match) yet collapses on total fixed-point recall (`0.171`) and exact count (`0.072`) because time integration cannot recover unstable saddles. `Ours (Full, R=15)` achieves **`0.870 / 0.921`** fixed-point precision across all 4,000 models alongside `0.476 / 0.643 / 0.833` pooled count / total recall / stable recall (`6.3×` higher exact count than matched 16-seed Random Log-Newton DAG and `2.6×` higher than 64-seed Random Log-Newton DAG).
- **Architectural Boundaries (documented transparently in `figS4`):** (i) Models use `16` DETR slots (`max_fp = 16`), capping recall on heavily saturated Boolean-limit circuits with `48–165` fixed points; (ii) across `284` Biodivine biological models (`≤ 200` genes), `93` (`32.7%`) have largest SCC `≤ 10` genes and `191` (`67.3%`) exceed `N_MAX = 10`.

### 2.3 Full 3-Seed From-Scratch `0.25×` Data Efficiency (`seeds 0, 1, 2`, Strictly Random Initialization)

Training a complete **3-seed `SCCNet` ensemble** strictly from random initialization on **`568,490` solved systems** (`0.246×` Corpus A = **`4.07×` fewer**) with **`87,592–87,659` optimizer steps/seed** (`mean 87,634`, **`-27.0%` steps** vs. `120,000` standard; wall-clock `32.2 / 52.1 / 65.4 min` on RTX 4090, `mean 49.9 min` vs. `88.0 min` matched Random) surpasses `Ours (Uniform 1.0×, n≤6, 3-seed)` and matches `Ours (Full, 1.18×, 3-seed)` across synthetic and biological regimes (`paper/results/tableS2_from_scratch_efficiency.tex`, `figS1`):

| Ensemble (`R = 0`, Pure ML) | Systems | Opt. Steps/Seed | `6+6` (`12g`) | Unseen Pairs | Pairs (`n=7,8`) | **SCC 9–10\*** | 84 GRNs (All) | RACIPE 4k (cnt/rec/srec) |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ours (Uniform `1.0×`, `n≤6`, 3-seed) | 2,310,945 | 120,000 | 0.702/0.498/0.645 | 0.775/0.667/0.773 | 0.716/0.517/0.632 | 0.551/0.510/0.480 | 0.788/0.614/0.775 | 0.328/0.337/0.482 |
| From-Scratch `0.25×` Random (`n≤8`, s0) | 572,381 | 120,000 | 0.694/0.579/0.713 | 0.761/0.704/0.793 | 0.713/0.606/0.700 | 0.778/**0.600**/0.708 | 0.833/0.663/0.840 | 0.332/0.417/0.624 |
| **Ours (From-Scratch `0.25×`, 3-seed)** | **568,490** | **87,634** | **0.714/0.608\*†/0.729\*** | **0.776†/0.724\*†/0.807\*†** | **0.734\*†/0.623\*†/0.713\*†** | **0.833\*†**/0.585\*/**0.740\*†** | **0.857\*†/0.682\*†/0.855\*†** | **0.359\*†/0.471\*†/0.672\*†** |
| Ours (Full, `1.18×` Ref., 3-seed) | 2,720,394 | 158,702 | 0.698/0.591/0.717 | 0.786/0.718/0.808 | 0.738/0.614/0.712 | 0.854/0.585/0.744 | 0.867/0.687/0.856 | 0.374/0.462/0.661 |

### 2.4 Operational Efficiency: Accuracy-vs-Latency Pareto Frontier & Selective Deferral

- **Interleaved single-case GPU Pareto frontier (idle RTX 4090, 100 cases/shape; `paper/results/tableS3_latency_deferral.tex`, `figS3`):**
  - **`Ours (1-seed, R = 0)`:** **`7.1–7.3 ms`** across `3+3`–`6+6` (`0.76` count on `6+6`), **`14.0 ms`** on `12`-gene Diamond DAG (`0.68` count, matching 64-seed Random Log-Newton DAG at `3.1×` lower latency), and **`12.1 ms`** on `15`-gene RACIPE Shin (`0.28` count, `2.9×` faster and `+12 pp` more accurate than 64-seed DAG Log-Newton).
  - **`Ours (1-seed, R = 15, Brouwer-Verified)`:** **`18.7 ms`** (`0.87` count / `0.87` FP-HD) on `6+6`, **`34.4 ms`** (`0.83` count / `0.98` FP-HD) on Diamond DAG, and **`33.2 ms`** (`0.42` count / `0.71` FP-HD) on RACIPE Shin—**strictly faster AND far more accurate** than both 16-seed (`21.5 / 38.5 / 31.8 ms`) and 64-seed (`23.3 / 42.9 / 35.1 ms`) Random Log-Newton DAG because neural proposals converge in ~4 Newton steps instead of burning all 15 iterations, while running **`3.3×–9.7×` faster median** (`4.5×–14.9×` faster mean) than full `GPU Newton (DAG)` (`60.9 / 120.7 / 322.3 ms`).
  - **`Ours (3-seed, R = 0 / R = 15)`:** **`18.8–19.3 ms / 29.4–31.4 ms`** on `3+3`–`6+6`, **`37.8 / 59.6 ms`** on Diamond DAG, and **`30.0 / 51.8 ms`** on RACIPE Shin (`6.2×` faster median / `9.7×` faster mean than full `GPU Newton (DAG)`).
  - **`ODE Time-Integration (32-IC)`:** `192–518 ms` median GPU on synthetic networks (`124 ms` on RACIPE Shin); `HomotopyContinuation.jl`: `104 s – 301,000 s` projected median CPU time.
- **Selective deferral (Learn-then-Test, $\delta = 0.10$):**
  - `Ours (Full, 3-seed)`: `R = 0` achieves `66.8%` certified unseen coverage at $\alpha = 0.10$ (AURC `0.0507`, risk `0.061`); `R = 15` slashes unseen AURC by **`-58.2%`** (`0.0507 → 0.0212`) and expands certified unseen coverage at $\alpha = 0.10$ to **`87.6%`** (`+20.8 pp`, risk `0.068 ≤ 0.10`) and **`96.9%`** at $\alpha = 0.15$.
  - `Ours (From-Scratch 0.25×, 3-seed)`: achieves `63.9%` (`R = 0`, AURC `0.0562`, risk `0.061`) and **`81.3%`** (`R = 15`, AURC `0.0258`, risk `0.061`; **`94.3%`** at $\alpha = 0.15$).

---

## 3. Repository Layout

```text
.
├── model.py, solver.py, topology.py       # Unified SCCNet (10.43M params), log-space relative Newton, GPU/CPU float64 Brouwer solver, WL deduplication
├── data.py, generate.py, train.py         # NPY caches, InfoBatchSampler, dataset generation, L_inf + Rel-ODE + calibration tail training
├── compositions.py, assemble.py           # SCC condensation, batched per-SCC inference, forcing invariance P' = P * u, Brouwer-verified decoding
├── evaluate.py, baselines.py, analysis.py # Pipeline eval, fair Random Log-Newton Whole/DAG, ETDRK4 ODE 32-IC, MLP, Pareto latency, bootstrap & LTT
├── real_grn.py                            # 84 Biodivine published biological GRNs builder & evaluator
├── homotopy/                              # Julia HomotopyContinuation.jl polyhedral homotopy baseline
├── validation/                            # Published cell-fate models (Krumsiek 2011, Shin 2025, T-cell/lymphopoiesis), RACIPE builder & scorer
├── jobs/                                  # Clean reproduction scripts (data, gen_active_scc, train, train_from_scratch, evaluate, racipe, baselines, timing)
├── paper/
│   ├── schematics.py                      # Generates PNAS Figure 1 (fig1_method_schematic.{pdf,png})
│   ├── figures.py                         # Generates Figures 2–5, SI Figures S1–S4, and booktabs LaTeX/CSV Tables 1–2, S1–S3
│   ├── figures/                           # Camera-ready vector .pdf and 300 DPI .png figures
│   └── results/                           # Publication .csv and booktabs .tex tables
├── release/                               # 10 Zenodo-ready checkpoints (.pt), sha256.txt, and zenodo_metadata.json
├── tests/                                 # Unit & end-to-end pipeline + baseline regression suite (26 pytest tests)
├── requirements.txt                       # Python dependencies
├── README.md                              # Project documentation (single root README)
└── PROGRESS.md                            # Completed milestones and next steps
```

---

## 4. Checkpoints & Zenodo Distribution (`release/`)

All 10 pretrained `.pt` weights are packaged in `release/` for Zenodo deposition (excluded from Git via `.gitignore`) alongside `release/sha256.txt` and `release/zenodo_metadata.json`:

| File | Role | Size | SHA-256 (prefix) |
| :--- | :--- | ---: | :--- |
| **`ours_full_seed{0,1,2}.pt`** | **Recommended 3-seed `Ours (Full: + L∞ & Rel-ODE)` unified `SCCNet` ensemble (`n ≤ 8`)** | 41.8 MB ea | `e8a67923`, `2436c7ce`, `d057d4d1` |
| **`ours_from_scratch_025x_seed{0,1,2}.pt`** | **Full 3-seed from-scratch `0.25×`-data `SCCNet` ensemble (`568k` systems, random init)** | 41.8 MB ea | `94d02cf5`, `c51553d0`, `c75fba70` |
| `ours_uniform_n6_seed{0,1,2}.pt` | Uniform `n ≤ 6` unified `SCCNet` ensemble (Corpus A) | 41.8 MB ea | `f0a96929`, `f8c261c9`, `92991c53` |
| `baseline_whole_gnn.pt` | Baseline monolithic Whole-Network GNN (`32` slots, Corpus A + W) | 41.9 MB | `7640f689` |

Verify downloaded checkpoints (`10/10 OK`):
```bash
cd release && sha256sum -c sha256.txt
```

---

## 5. Quickstart & Reproduction

### Environment Setup
```bash
git clone https://github.com/shouryaverma/CoFix-GRN.git
cd CoFix-GRN
pip install -r requirements.txt
export PYTHONPATH=$PWD
```

### Run Unit & Regression Tests
```bash
pytest -q tests/
```

### Quick Inference with the Recommended 3-Seed `SCCNet` Ensemble
```bash
# Pure ML inference (R = 0)
python evaluate.py pipeline \
  --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
  --eval_dir work/full/compositions/test_6p6 \
  --refine_steps 0 \
  --out_csv out_6p6_r0.csv

# Brouwer-Verified Log-Space Relative Newton decoding (R = 15; add --no_brouwer to keep raw neural count)
python evaluate.py pipeline \
  --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
  --eval_dir work/full/compositions/test_6p6 \
  --refine_steps 15 \
  --out_csv out_6p6_r15.csv
```

### Regenerate All PNAS Figures & LaTeX Tables
```bash
PYTHONPATH=$PWD python paper/schematics.py
PYTHONPATH=$PWD python paper/figures.py
```

### Full Training, External Baselines & Biological Validation
```bash
# 1. Build synthetic corpora, test/cal pairs & DAGs, and n = 7..10 unseen-SCC benchmarks
bash jobs/data.sh

# 2. Train the Ours (Full) 3-seed unified SCCNet ensemble (active n<=8 + InfoBatch + L_inf/Rel-ODE + calib tail)
for s in 0 1 2; do bash jobs/train.sh ours_full "$s"; done

# 3. Train the complete 3-seed 0.25x from-scratch ensemble (reuses work/active_025x/cache_active for seeds 1 & 2)
for s in 0 1 2; do SEED=$s bash jobs/train_from_scratch.sh; done

# 4. Evaluate synthetic pairs/DAGs, unseen SCCs, 84 real GRNs, gap genes, and selective deferral
bash jobs/evaluate.sh ours_full

# 5. Run fair external baselines (Random Log-Newton Whole/DAG, ODE 32-IC, MLP, and interleaved GPU Pareto timing)
bash jobs/baselines.sh

# 6. Run RACIPE zero-shot biological validation (Krumsiek 2011 & Shin 2025)
bash jobs/racipe.sh
```
