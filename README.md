# CoFix-GRN: Compositional Neural Solvers for Gene Regulatory Equilibria

**CoFix-GRN** is a compositional neural fixed-point solver (`SCCNet`) that enumerates **all fixed points** (stable attractors and unstable transition saddles), their continuous coordinates, and their exact Jacobian stability for continuous Hill-kinetics gene regulatory networks (GRNs) across multi-module DAGs—combining exact SCC forcing invariance, damped log-space relative Newton refinement with a necessary Brouwer parity check, finite-sample Learn-then-Test selective deferral, and zero-shot transfer to published biological networks and unseen feedback cores up to 14 genes.

---

## 1. Mathematical Reduction & Method

Any directed gene regulatory network governed by multiplicative shifted-Hill kinetics,
$$\dot{x}_i = P_i \prod_{j \to i} H_{ji}(x_j) - K_i x_i = 0, \qquad H_{ji}(x_j) = \frac{1 + F_{ji}(x_j / T_{ji})^{n_{ji}}}{1 + (x_j / T_{ji})^{n_{ji}}},$$
decomposes via **Tarjan's algorithm** into a condensation DAG of strongly connected components (SCCs):

1. **Exact Forcing Invariance (`P' = P · u`):** Along any fixed-point branch $x_{\mathrm{up}}^*$ of upstream SCCs, all incoming cross-SCC edges collapse into a constant node-wise scalar $u_i = \prod_{j \to i} H_{ji}(x_{\mathrm{up},j}^*)$. Rescaling basal production rates via $P_i' = P_i u_i$ maps every downstream SCC to the **exact same autonomous shifted-Hill ODE family** as a root SCC. One unified, size-agnostic neural operator (`SCCNet`, `10.43M` parameters, `16` decoder slots, nominal normalization width `N_MAX = 10` for the training-only characteristic polynomial head) solves every module along the DAG without downstream adapter networks.
2. **Exact Compositional Assembly & Zero-Retraining Log-Space Newton Decoding:** Evaluating SCCs in topological order yields exact global fixed-point counts $K_{\mathrm{global}} = \sum_b k_b$ (preserving ancestor consistency across diamond DAGs) and exact linear stability from the block-triangular global Jacobian ($\lambda(\mathbf{J}) = \bigcup_m \lambda(\mathbf{J}_{\mathrm{SCC}_m})$). All ancestor-consistent forcing contexts for an SCC run in one batched GPU/CPU forward pass (`walk_dag_batched`) with cached `thomas_class`. At `R = 0`, inference is pure ML; at default `R = 15`, batched float64 **damped log-space relative Newton** ($y = \log x$, row-scaled $f / (|P'R| + Kx)$, monotone backtracking) refines all 16 slots, computes exact analytical Jacobian eigenvalues $\lambda(\mathbf{J})$ on converged roots ($\max_i |f_{s,i}| < 10^{-6}$), and applies a **necessary Brouwer parity check** ($\sum \operatorname{sgn}\det(-\mathbf{J}) = +1$ over odd hyperbolic sets, falling back to count-head slots otherwise). Note that index sum $+1$ is a necessary parity condition rather than a sufficient completeness certificate; all benchmark scores below are evaluated against **GPU interval branch-and-prune Krawczyk certified ground truth** (`validation/scripts/validate.py`).
3. **Physics & Topological Supervision:** Alongside odd-parity count prediction ($k \in \{1, 3, \dots, 15\}$) and Thomas's first rule (no positive feedback loop $\Rightarrow k = 1$), two coordinate/physics losses eliminate repressed-gene coordinate bottlenecks:
   - **Worst-gene ($L_\infty$) coordinate Huber loss:** $\max_{i \le n} \mathrm{Huber}_\delta(\hat{z}_i, z_i^*)$, directly penalizing single outlier genes that trigger `81.0%–86.2%` of max-norm failures.
   - **Log-balanced relative ODE residual:** $r_i = f_i / (P_i' R_i + K_i x_i) = \tanh\!\big(\tfrac{1}{2}\log\frac{P_i' R_i}{K_i x_i}\big) \in [-1, 1]$, giving repressed OFF genes ($x_i / x_{\max} < 10^{-2}$) equal gradient magnitude near equilibrium.
4. **Data & Compute Efficiency (`4.1×` Fewer Simulations, `-21%` to `-27%` Steps):**
   - **Physics-Residual Power-SBAL** scores `8×–10×` larger unsolved `(G, θ, u)` pools on GPU using label-free ODE residuals, odd-count entropy, epistemic disagreement, and a tractability guard, enriching multistable (`k >= 3`) training samples `1.5×–1.8×` while retaining a uniform anti-shift floor plus calibration tail.
   - **Unbiased InfoBatch** dynamically prunes below-mean-loss samples with probability $r = 0.5$ and rescales surviving easy-sample losses by $1/(1-r)$, cutting optimizer steps by `20.5%–21.1%` on fine-tuning and `27.0%` from scratch.
5. **Selective Deployment (Learn-then-Test):** Ensemble confidence scores calibrate finite-sample deferral thresholds ($\delta = 0.10$) guaranteeing empirical count error $\le \alpha$ on accepted networks while routing uncertain cases to the exhaustive solver.

---

## 2. Headline Results (Interval-Certified Krawczyk Ground Truth)

All synthetic benchmarks (**23,800 circuits** across 49 calibration and test suites: 45 standard suites totaling 21,800 circuits plus 4 strictly unseen `SCC 11*–14*` suites totaling 2,000 circuits), all **4,000 RACIPE circuits**, and all **7,800 controlled size-sweep calls** are certified via GPU interval branch-and-prune Krawczyk verification (**0 uncertified cases**). All CIs and significance markers (`*`, paired 95% CI > 0 vs. matched-budget `Rnd Log-Newton DAG (16s, R=15)`) use 10,000-resample paired bootstrap (`seed = 0`). Every numerical baseline uses identical `solver.make_seeds` (corner + random seeds), float64 damped log-space relative Newton, exact `hill_jacobian` eigenvalues, and `0.01`-decade deduplication. **`SCC 9*–14*` and `9+3*` contain strictly unseen SCC sizes (0 training or active-pool graphs with `n >= 9`).**

### 2.1 Standard Compositions & Strictly Unseen `SCC 9*–10*` (Count Exact / Pos Recall FP-HD / Stability Acc)

| Method | `R` | Train (`6g`) | `6+6` (`12g`) | Unseen Pairs (`7–12g`) | Multi-SCC DAGs | Pairs (`n=7,8`) | **SCC 9–10\*** (Unseen) | **9+3\*** (Unseen) | **SCC 9–10\*** (`k >= 3` cnt/HD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Compositional MLP (baseline) | `0` | 0.639 / 0.250 / 0.310 | 0.474 / 0.006 / 0.012 | 0.578 / 0.081 / 0.122 | 0.502 / 0.098 / 0.167 | 0.478 / 0.001 / 0.001 | 0.685 / 0.001 / 0.000 | 0.460 / 0.001 / 0.000 | 0.287 / 0.001 |
| Whole-Network GNN (baseline) | `0` | 0.785 / 0.607 / 0.731 | 0.002 / 0.281 / 0.042 | 0.400 / 0.413 / 0.376 | 0.064 / 0.294 / 0.100 | 0.006 / 0.292 / 0.044 | 0.017 / 0.512 / 0.060 | 0.002 / 0.275 / 0.037 | 0.017 / 0.357 |
| Whole-Network GNN (32-slot, +decoder) | `15` | 0.909 / 0.851 / 0.945 | 0.658 / 0.622 / 0.733 | 0.789 / 0.703 / 0.859 | 0.654 / 0.525 / 0.750 | 0.638 / 0.632 / 0.722 | 0.839 / **0.824** / 0.879 | 0.605 / 0.666 / 0.688 | 0.571 / **0.752** |
| ODE Time-Integration (32-IC) | `0` | 0.299 / 0.364 / 0.456 | 0.274 / 0.306 / 0.480 | 0.276 / 0.305 / 0.438 | 0.128 / 0.133 / 0.230 | 0.215 / 0.275 / 0.394 | 0.534 / 0.499 / 0.674 | 0.165 / 0.266 / 0.350 | 0.000 / 0.356 |
| Rnd Log-Newton Whole (16-seed) | `15` | 0.538 / 0.533 / 0.716 | 0.346 / 0.258 / 0.489 | 0.441 / 0.377 / 0.606 | 0.301 / 0.221 / 0.457 | 0.334 / 0.263 / 0.477 | 0.567 / 0.435 / 0.659 | 0.300 / 0.271 / 0.453 | 0.031 / 0.250 |
| Rnd Log-Newton DAG (16-seed) | `15` | 0.682 / 0.743 / 0.858 | 0.420 / 0.391 / 0.614 | 0.541 / 0.542 / 0.741 | 0.554 / 0.604 / 0.797 | 0.408 / 0.393 / 0.591 | 0.575 / 0.438 / 0.664 | 0.378 / 0.386 / 0.554 | 0.043 / 0.252 |
| Rnd Log-Newton DAG (64-seed) | `15` | 0.867 / 0.909 / 0.956 | 0.594 / 0.611 / 0.792 | 0.750 / 0.790 / 0.901 | 0.776 / 0.832 / 0.931 | 0.591 / 0.636 / 0.790 | 0.682 / 0.589 / 0.787 | 0.550 / 0.602 / 0.740 | 0.199 / 0.433 |
| **Ours (Full, Pure ML, 3-seed)** | `0` | 0.859\* / 0.855\* / 0.886\* | 0.712\* / 0.565\* / 0.720\* | 0.792\* / 0.706\* / 0.810\* | 0.783\* / 0.745\* / 0.838\* | 0.742\* / 0.581\* / 0.712\* | 0.831\* / 0.561\* / 0.739\* | 0.708\* / 0.545\* / 0.649\* | 0.543 / 0.406 |
| **Ours (From-Scratch `0.25×`, 3-seed)** | `0` | 0.855\* / 0.853\* / 0.881\* | 0.726\* / 0.580\* / 0.731\* | 0.785\* / 0.710\* / 0.809\* | 0.764\* / 0.737\* / 0.825\* | 0.742\* / 0.591\* / 0.713\* | 0.810\* / 0.561\* / 0.734\* | 0.688\* / 0.551\* / 0.662\* | 0.514 / 0.401 |
| **Ours (From-Scratch `0.25×`, 3-seed)** | `15` | 0.955\* / 0.946\* / 0.978\* | 0.828\* / **0.772\*** / 0.903\* | 0.898\* / 0.860\* / 0.942\* | 0.921\* / 0.881\* / 0.960\* | 0.842\* / 0.794\* / 0.898\* | 0.860\* / 0.753\* / 0.893\* | 0.825\* / 0.758\* / 0.871\* | 0.605 / 0.652 |
| **Ours (Full, 3-seed)** | `15` | **0.963\* / 0.950\* / 0.980\*** | **0.832\*** / 0.769\* / **0.906\*** | **0.904\* / 0.867\* / 0.948\*** | **0.936\* / 0.903\* / 0.968\*** | **0.845\* / 0.808\* / 0.909\*** | **0.867\*** / 0.760\* / **0.902\*** | **0.832\* / 0.789\* / 0.888\*** | **0.622** / 0.660 |

*Always-1 prior count exact: `0.474` on Unseen Pairs, `0.386` on Multi-SCC DAGs. Sweeping 16- and 64-seed random log-space Newton from 15 to 200 steps (`paper/results/step_sweep.csv`) adds at most `+1.8 pp` and `+3.6 pp` on standard compositions (`43.2% / 63.0%` on `6+6`, `54.9% / 75.9%` on Unseen Pairs, `55.5% / 77.7%` on DAGs). Full 5-rung decoding ladder (`paper/results/tableS1_decoding_ablations.csv`) separates linear Newton, log-Newton + exact $\lambda(\mathbf{J})$, keeping all converged roots (`All Conv.`, `80.0%` count & `80.2%` pos recall on `6+6`; `99.5%/100.0%` RACIPE precision), and Brouwer parity selection (`83.2%` count on `6+6`; `+10.1/+8.4 pp` count on RACIPE).*

### 2.2 Zero-Shot Extrapolation Beyond `N_MAX = 10`: Strictly Unseen `SCC 11*–14*` (`2,000` Interval-Certified Circuits)

Because every inference layer of `SCCNet` is size-agnostic in $n$, checkpoints trained solely on `n <= 8` extrapolate zero-shot to `n = 11*, 12*, 13*, 14*` (`500` interval-certified circuits/size, `100.0%` certified, `715` multistable `k >= 3` circuits; `paper/results/table_scc11_14.csv`, `fig3`):

| Method (`0.5`-dec tol; `0.1`-dec in parens) | `R` | `SCC 11–12*` (cnt / pos / stab) | `SCC 13–14*` (cnt / pos / stab) | **Pooled `SCC 11–14*`** (cnt / set / pos / stab) | **Multistable `k >= 3`** (cnt / pos) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ODE Time-Integration (32-IC) | `0` | 0.523 / 0.470 / 0.657 | 0.511 / 0.427 / 0.637 | 0.517 / 0.517 / 0.448 / 0.647 | 0.000 / 0.308 |
| Rnd Log-Newton DAG (16-seed) | `15` | 0.560 / 0.386 / 0.629 | 0.536 / 0.333 / 0.594 | 0.548 / 0.548 / 0.358 / 0.612 | 0.045 / 0.174 |
| Rnd Log-Newton DAG (16-seed) | `200` | 0.570 / 0.411 / 0.649 | 0.559 / 0.359 / 0.626 | 0.565 / 0.565 / 0.384 / 0.638 | 0.046 / 0.201 |
| Rnd Log-Newton DAG (64-seed) | `15` | 0.659 / 0.543 / 0.756 | 0.626 / 0.451 / 0.715 | 0.642 / 0.642 / 0.495 / 0.736 | 0.136 / 0.327 |
| Rnd Log-Newton DAG (64-seed) | `200` | 0.682 / 0.591 / 0.794 | 0.651 / 0.495 / 0.755 | 0.666 / 0.666 / 0.541 / 0.775 | 0.148 / 0.379 |
| Whole-Network GNN (baseline) | `0` | 0.000 / 0.395 / 0.038 | 0.000 / 0.256 / 0.021 | 0.000 / 0.000 / 0.323 (0.039) / 0.029 | 0.000 / 0.175 |
| Whole-Network GNN (32-slot, +decoder) | `15` | 0.772 / **0.738** / 0.817 | 0.709 / **0.638** / 0.760 | 0.741 / 0.741 / **0.686** (0.669) / 0.789 | 0.337 / **0.575** |
| **Ours (Full, Pure ML, 3-seed)** | `0` | 0.774 / 0.446 / 0.642 | 0.651 / 0.355 / 0.539 | 0.713 / 0.529 (0.256) / 0.398 (0.141) / 0.591 | 0.337 / 0.229 |
| **Ours (From-Scratch `0.25×`, 3-seed)** | `15` | 0.816 / 0.678 / 0.858 | 0.757 / 0.577 / 0.815 | 0.787 / 0.754 (0.751) / 0.625 (0.624) / 0.837 | 0.406 / 0.486 |
| **Ours (Full, 3-seed)** | `15` | **0.821** / 0.688 / **0.862** | **0.759** / 0.594 / **0.815** | **0.790 / 0.757** (0.753) / 0.639 (0.636) / **0.838** | **0.418** / 0.506 |

*On multistable `11*–14*` modules, `CoFix-GRN (R=15)` achieves a **9.3×** exact-count gain over 16-seed random DAG Newton (`41.8%` vs `4.5%`) and **2.8×** over 64-seed 200-step random DAG Newton (`14.8%`). Tightening tolerance 5-fold (`0.5 -> 0.1` decades) leaves `R=15` nearly unchanged (`75.7% -> 75.3%` set exact, `63.9% -> 63.6%` pos recall) despite raw `R=0` drift (`39.8% -> 14.1%`).*

### 2.3 Zero-Shot Transfer to Published Biological GRNs, RACIPE Dissection & Controlled Size Sweep (`n = 2..14`)

| Method | `R` | 84 Real GRNs: All (`4,200`) | GRNs `SCC 2–6` (`57`) | GRNs `SCC 7–10` (`27`) | GRNs **`SCC 9–10*`** (`15`) | RACIPE 4k (cnt/rec/srec) | Krumsiek Match | Shin Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Compositional MLP | `0` | 0.614 / 0.104 / 0.253 | 0.695 / 0.217 / 0.373 | 0.442 / 0.001 / 0.000 | 0.521 / 0.000 / 0.000 | 0.127 / 0.000 / 0.000 | 0.264 / 0.000 / 0.000 | 0.013 / 0.000 / 0.000 |
| ODE Time-Integration (32-IC) | `0` | 0.419 / 0.251 / 0.626 | 0.501 / 0.335 / 0.707 | 0.246 / 0.175 / 0.456 | 0.237 / 0.238 / 0.399 | 0.072 / 0.171 / 0.788 | 0.251 / 0.319 / **0.889** | 0.493 / 0.366 / 0.985 |
| Rnd Log-Newton DAG (16-seed) | `15` | 0.655 / 0.532 / 0.790 | 0.789 / 0.781 / 0.914 | 0.372 / 0.305 / 0.527 | 0.427 / 0.301 / 0.553 | 0.075 / 0.335 / 0.613 | 0.187 / 0.204 / 0.377 | 0.547 / 0.565 / 0.859 |
| Rnd Log-Newton DAG (64-seed) | `15` | 0.799 / 0.727 / 0.899 | 0.923 / 0.947 / 0.978 | 0.537 / 0.525 / 0.734 | 0.599 / 0.460 / 0.747 | 0.181 / 0.590 / **0.872** | 0.375 / 0.452 / 0.814 | 0.760 / 0.661 / **0.993** |
| **Ours (Full, Pure ML, 3-seed)** | `0` | 0.867\* / 0.687\* / 0.856\* | 0.938\* / 0.896\* / 0.953\* | 0.717\* / 0.496\* / 0.652\* | 0.768\* / 0.394\* / 0.647\* | 0.374\* / 0.462\* / 0.661\* | 0.555\* / 0.348\* / 0.612\* | 0.773\* / 0.576 / 0.918\* |
| **Ours (From-Scratch `0.25×`, 3-seed)** | `0` | 0.857\* / 0.682\* / 0.855\* | 0.932\* / 0.909\* / 0.951\* | 0.700\* / 0.475\* / 0.653\* | 0.756\* / 0.408\* / 0.653\* | 0.359\* / 0.471\* / 0.672\* | 0.538\* / 0.343\* / 0.632\* | 0.760\* / 0.603 / 0.911 |
| **Ours (From-Scratch `0.25×`, 3-seed)** | `15` | 0.908\* / 0.794\* / 0.943\* | 0.974\* / 0.962\* / 0.987\* | 0.767\* / 0.639\* / 0.849\* | 0.821\* / 0.559\* / 0.868\* | 0.453\* / 0.623\* / 0.818\* | 0.639\* / 0.623\* / 0.860\* | **0.893\*** / 0.730\* / 0.978\* |
| **Ours (Full, 3-seed)** | `15` | **0.916\* / 0.809\* / 0.946\*** | **0.979\* / 0.965\* / 0.989\*** | **0.784\* / 0.665\* / 0.856\*** | **0.832\* / 0.600\* / 0.870\*** | **0.476\* / 0.643\*** / 0.833\* | **0.676\* / 0.652\*** / 0.860\* | 0.867\* / **0.747\*** / 0.963\* |

- ***Drosophila* Gap-Gene Models A & B:** Across 3 AP positions (`37%, 45%, 55%` embryo length), Model B (`{Hb,Kni} -> {Kr,Gt}`) solves 3/3 exactly (`100.0%` count, pos recall, stability) for both `Ours (Full)` and `0.25×`; Model A solves 2/3 (`66.7%` count, `73.3%` pos recall) for `Ours (Full)` and 3/3 for `0.25×` (`R=15`).
- **Strict `0.1`-Decade RACIPE Dissection & Phase Portraits (`fig5`, `fig6`, `figS3`):** Across 4,000 interval-certified circuits (`90,834` roots) and `36,460` biological SCC calls, `CoFix-GRN (R=15)` achieves `100.0%` recall and exact sets on all `9,941` myeloid 3-gene calls and all `5,000` colorectal 2-gene `{SREBF1, YY1}` calls (`940/940` switching slices exact) plus `98.2%` recall on `2,000` colorectal 3-gene calls. Largest gains over matched 16-seed random DAG Newton appear on unstable transition saddles (`2.3×` stable / `4.9×` 1-unstable / `6.2×` 2+-unstable on myeloid; `1.2× / 1.7× / 2.9×` on colorectal).
- **Controlled SCC Size Sweep (`n = 2..14`, `7,800` interval-certified calls, `0` uncertified; `fig5G`, `figS2H–I`):** At strict `0.1`-decade tolerance, `CoFix-GRN (R=15)` declines smoothly from `99.6% / 99.1%` (training / RACIPE) at `n = 2` to `81.5% / 83.6%` at `n = 8`, `71.1% / 75.7%` at `n = 10`, and `58.9%–67.0% / 62.2%–69.9%` across `n = 11..14`, staying `+22 to +38 pp` above 16-seed random log-space Newton across `n = 6..14` with zero degradation under RACIPE parameter shift.
- **Architectural Boundaries (`figS2A–D`):** (i) `16` decoder slots (`max_fp = 16`) cap recall on heavily saturated Boolean-limit circuits (`48–165` fixed points); (ii) across `284` Biodivine models (`<= 200` genes), `93` (`32.7%`) have largest SCC `<= 10`, `35` fall in `11–15`, and `156` exceed `15` genes.

### 2.4 Full 3-Seed From-Scratch `0.25×` Data Efficiency (`seeds 0, 1, 2`, Matched 3-Seed Random Control)

Training from random initialization on **`568,490` actively sampled systems** (`4.07×` fewer than the `2.31M` uniform Corpus A; `87,634` final steps/seed + `30k` scorer steps, `49.9 min/seed` vs. `67.6 min/seed` for matched 3-seed `0.25× Random+IB`) matches `Ours (Full)` within `0.3–1.5 pp` at `R = 15` across synthetic suites and beats matched 3-seed `0.25× Random+IB` on every benchmark (`paper/results/tableS2_from_scratch_efficiency.csv`, `figS1`):

| Ensemble (`R = 0 -> R = 15`) | Systems | Opt. Steps/Seed | `6+6` (`12g`) | Unseen Pairs | Multi-SCC DAGs | **SCC 9–10\*** | 84 Real GRNs | RACIPE 4k (cnt/rec/srec) |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform `1.0×` (`n<=6`, 3-seed) | 2,310,945 | 120,000 | 0.718 -> 0.842 | 0.781 -> 0.906 | 0.768 -> 0.933 | 0.542 -> 0.854 | 0.788 -> 0.911 | 0.327 -> 0.439 / 0.619 / 0.800 |
| From-Scratch `0.25×` Random+IB (3-seed) | 572,381 | 84,461 | 0.730 -> 0.820 | 0.780 -> 0.889 | 0.752 -> 0.906 | 0.807 -> 0.857 | 0.850 -> 0.906 | 0.345 -> 0.439 / 0.601 / 0.800 |
| **Ours `0.25×` Active+IB (3-seed)** | **568,490** | **87,634 (+30k)** | 0.726 -> **0.828** | 0.785 -> **0.898** | 0.764 -> **0.921** | 0.810 -> **0.860** | 0.857 -> **0.908** | 0.359 -> **0.453 / 0.623 / 0.818** |
| Ours Full `1.18×` Ref. (3-seed) | 2,721,108 | 158,708 | 0.712 -> 0.832 | 0.792 -> 0.904 | 0.783 -> 0.936 | 0.831 -> 0.867 | 0.867 -> 0.916 | 0.374 -> 0.476 / 0.643 / 0.833 |

### 2.5 Operational Efficiency: GPU Accuracy-Latency Pareto Frontier & Selective Deferral

- **Interleaved single-case GPU Pareto frontier (RTX 4090, 100 cases/shape under matched shared-host load; `fig4G–I`, `figS2F`, `figS5F–G`):**
  - **`Ours (1-seed, R = 15)`:** **`58.2 ms`** on `6+6` (`89%` count), **`118.1 ms`** on 12-gene diamonds (`97%`), and **`127.4 ms`** on 15-gene RACIPE Shin (`42%`)—faster and far more accurate than 64-seed `Random Log-Newton DAG` (`85.2 / 158.0 / 137.2 ms`; `63% / 74% / 16%`) and **`3.1×–9.4×` faster** than full certified `GPU Newton (DAG)` (`202.1 / 365.4 / 1,197.4 ms`; `99% / 98% / 64%`).
  - **`Ours (3-seed, R = 15)`:** `102.6 / 204.9 / 194.8 ms` (`88% / 97% / 44%` count), supplying calibrated ensemble confidence scores for selective deferral.
  - **`ODE Integration (32-IC)`:** `491.3–2,005.5 ms` GPU (`6%–33%` exact count). **`HomotopyContinuation.jl`:** `104.5 s` measured at 6 genes and `3.5 days` projected median CPU time at 12 genes (`3/100` solved inside path cap).
- **Selective deferral (Learn-then-Test, $\delta = 0.10$):**
  - `Ours (Full, 3-seed)`: `R = 15` cuts unseen AURC by `-58.0%` (`0.0500 -> 0.0210`) and achieves certified unseen coverage of **`63.7%`** at $\alpha = 0.05$ (`2.0%` risk), **`87.1%`** at $\alpha = 0.10$ (`6.2%` risk), **`97.7%`** at $\alpha = 0.15$ (`8.7%` risk), and **`100.0%`** at $\alpha = 0.20$ (`9.6%` risk).
  - `Ours (0.25× Active+IB, 3-seed)`: achieves `0.0252` unseen AURC (`78.3%` coverage at $\alpha = 0.10$) vs. `0.0291` (`74.2%`) for matched 3-seed `0.25× Random+IB`.

---

## 3. Repository Layout

```text
.
├── model.py, solver.py                    # Unified SCCNet (10.43M params) and batched float64 log-space relative Newton solver
├── topology.py, data.py, generate.py      # WL isomorphism deduplication, NPY caches, InfoBatchSampler, parameter & dataset generation
├── train.py, compositions.py, assemble.py # L_inf + Rel-ODE + calibration tail training, Tarjan condensation, batched per-SCC inference
├── evaluate.py, baselines.py, analysis.py # Pipeline eval, Random Log-Newton Whole/DAG (15-200st), ETDRK4 ODE 32-IC, Pareto timing, LTT
├── real_grn.py                            # 84 Biodivine published biological GRNs builder & evaluator
├── homotopy/                              # Julia HomotopyContinuation.jl polyhedral homotopy baseline
├── validation/                            # GPU interval Krawczyk certifier (scripts/validate.py), RACIPE suite, phase portraits & size sweep
├── jobs/                                  # Reproduction scripts (data, train, evaluate, baselines, racipe, bio_validation, eval_unseen_scc11_14)
├── paper/
│   ├── main.tex, main.bib, main.pdf       # Complete manuscript + SI Appendix (6 main figs + 5 SI figs, zero tables)
│   ├── plot_style.py, build_tables.py     # Unified Nature style, color palette, bootstrap helpers & machine-readable CSV builder
│   ├── fig1_schematic.py .. fig6_bio_mechanistic.py  # One standalone Python script per main figure (Figs. 1–6)
│   ├── figS1_training_efficiency.py .. figS5_ablations_ops_summary.py  # One standalone script per SI figure (Figs. S1–S5)
│   ├── figures/                           # Camera-ready vector .pdf and 300 DPI .png figures (fig1–fig6, figS1–figS5)
│   └── results/                           # Machine-readable .csv benchmark tables (incl. step_sweep.csv & table_scc11_14.csv)
├── release/                               # 10 Zenodo-ready checkpoints (.pt), sha256.txt, and zenodo_metadata.json
├── tests/                                 # Unit & end-to-end pipeline + baseline regression suite (26 pytest tests)
├── requirements.txt                       # Python dependencies
├── README.md                              # Project documentation
└── PROGRESS.md                            # Completed milestones and remaining next steps
```

---

## 4. Checkpoints & Zenodo Distribution (`release/`)

All 10 pretrained `.pt` weights are packaged in `release/` for Zenodo deposition (excluded from Git via `.gitignore`) alongside `release/sha256.txt` and `release/zenodo_metadata.json`:

| File | Role | Size | SHA-256 (prefix) |
| :--- | :--- | ---: | :--- |
| **`ours_full_seed{0,1,2}.pt`** | **Recommended 3-seed `Ours (Full: + L∞ & Rel-ODE)` unified `SCCNet` ensemble (`n <= 8`)** | 41.8 MB ea | `e8a67923`, `2436c7ce`, `d057d4d1` |
| **`ours_from_scratch_025x_seed{0,1,2}.pt`** | **Full 3-seed from-scratch `0.25×`-data `SCCNet` ensemble (`568k` systems, random init)** | 41.8 MB ea | `94d02cf5`, `c51553d0`, `c75fba70` |
| `ours_uniform_n6_seed{0,1,2}.pt` | Uniform `n <= 6` unified `SCCNet` ensemble (Corpus A) | 41.8 MB ea | `f0a96929`, `f8c261c9`, `92991c53` |
| `baseline_whole_gnn.pt` | Baseline monolithic Whole-Network GNN (`32` slots, Corpus A + W) | 41.9 MB | `7640f689` |

Verify downloaded checkpoints (`10/10 OK`):
```bash
cd release && sha256sum -c sha256.txt
```

---

## 5. Quickstart & Reproduction

### Environment Setup & Tests
```bash
git clone https://github.com/shouryaverma/CoFix-GRN.git
cd CoFix-GRN
pip install -r requirements.txt
export PYTHONPATH=$PWD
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

# Damped log-space relative Newton + Brouwer parity check (R = 15; add --keep_converged for All Conv. without parity fallback)
python evaluate.py pipeline \
  --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
  --eval_dir work/full/compositions/test_6p6 \
  --refine_steps 15 \
  --out_csv out_6p6_r15.csv
```

### Regenerate All Figures, Tables & Manuscript PDF
```bash
for s in paper/fig1_schematic.py paper/fig2_compositional.py paper/fig3_unseen_scc.py \
         paper/fig4_ablations_efficiency.py paper/fig5_bio_transfer.py paper/fig6_bio_mechanistic.py \
         paper/figS1_training_efficiency.py paper/figS2_diagnostics_boundaries.py paper/figS3_bio_portraits.py \
         paper/figS4_benchmark_matrices.py paper/figS5_ablations_ops_summary.py paper/build_tables.py; do
  PYTHONPATH=$PWD python "$s"
done
(cd paper && tectonic -X compile main.tex)
```

### Full Training, Benchmarks & Biological Validation
```bash
# 1. Build synthetic corpora, test/cal pairs & DAGs, and n = 7..10 unseen-SCC benchmarks
bash jobs/data.sh

# 2. Train the Ours (Full) 3-seed unified SCCNet ensemble (active n<=8 + InfoBatch + L_inf/Rel-ODE + calib tail)
for s in 0 1 2; do bash jobs/train.sh ours_full "$s"; done

# 3. Train the complete 3-seed 0.25x from-scratch ensemble (reuses work/active_025x/cache_active for seeds 1 & 2)
for s in 0 1 2; do SEED=$s bash jobs/train_from_scratch.sh; done

# 4. Evaluate synthetic pairs/DAGs, unseen SCCs, 84 real GRNs, gap genes, and selective deferral
bash jobs/evaluate.sh ours_full

# 5. Run external baselines (Random Log-Newton Whole/DAG 15-200st, ODE 32-IC, MLP, and interleaved GPU Pareto timing)
bash jobs/baselines.sh

# 6. Run RACIPE zero-shot biological validation, phase portraits, failure dissection & n = 2..14 controlled size sweep
bash jobs/racipe.sh
bash jobs/bio_validation.sh

# 7. Build and evaluate the 2,000-circuit strictly unseen SCC 11*-14* benchmark
PYTHONPATH=$PWD python jobs/eval_unseen_scc11_14.py --sizes 11 12 13 14 --n_cases 500
```
