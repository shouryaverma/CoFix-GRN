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

All confidence intervals and significance markers (`*`, paired 95% CI > 0 vs. `Ours (Uniform, n≤6)`) use 10,000-resample paired bootstrap (`seed = 0`) over identical test cases. **`SCC 9*, 10*` and `9+3*` contain strictly unseen SCC sizes (0 training or active-pool graphs with `n = 9, 10`).**

### 2.1 Synthetic Benchmarks (Count Exact / Position FP-HD / Stability Acc)

| Method | `R` | Train (`6g`) | `6+6` (`12g`) | Unseen Pairs (`7–12g`) | Multi-SCC DAGs | Pairs (`n=7,8`) | **SCC 9–10\*** (Unseen) | **9+3\*** (Unseen) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Whole-Network GNN (baseline) | `0` | 0.787 / 0.614 / 0.731 | 0.004 / 0.296 / 0.042 | 0.403 / 0.425 / 0.376 | — | — | — | — |
| Compositional MLP (baseline) | `0` | 0.641 / 0.253 / 0.310 | 0.482 / 0.007 / 0.012 | 0.583 / 0.084 / 0.122 | 0.506 / 0.104 / 0.168 | — | — | — |
| Ours w/o Count Head (3-seed) | `0` | 0.813 / 0.822 / 0.868 | 0.636 / 0.474 / 0.635 | 0.722 / 0.646 / 0.770 | 0.701 / 0.707 / 0.799 | — | — | — |
| Ours (Uniform, `n≤6`, 3-seed) | `0` | 0.845 / 0.839 / 0.872 | **0.702** / 0.498 / 0.645 | 0.775 / 0.667 / 0.773 | 0.743 / 0.728 / 0.804 | 0.716 / 0.517 / 0.632 | 0.551 / 0.510 / 0.480 | 0.520 / 0.502 / 0.467 |
| **Ours (Full: + $L_\infty$ & Rel-ODE, 3-seed)** | `0` | **0.855 / 0.861\* / 0.884\*** | 0.698 / **0.591\* / 0.717\*** | **0.786\* / 0.718\* / 0.808\*** | **0.756\* / 0.767\* / 0.828\*** | **0.738\* / 0.614\* / 0.712\*** | **0.854\* / 0.585\* / 0.744\*** | **0.718\* / 0.580\* / 0.654\*** |
| Whole-Network GNN (baseline) | `15` | 0.902 / 0.856 / 0.942 | 0.654 / 0.649 / 0.729 | 0.793 / 0.719 / 0.859 | — | — | — | — |
| Ours (Uniform, `n≤6`, 3-seed) | `15` | 0.949 / **0.956** / **0.975** | **0.822** / **0.794** / **0.902** | **0.891** / **0.877** / **0.944** | **0.883** / 0.912 / **0.951** | 0.815 / 0.818 / 0.891 | 0.875 / **0.788** / 0.903 | 0.810 / 0.820 / 0.873 |
| **Ours (Full: + $L_\infty$ & Rel-ODE, 3-seed)** | `15` | **0.953** / 0.952 / 0.974 | 0.814 / 0.793 / 0.899 | 0.889 / **0.877** / 0.942 | 0.882 / **0.919** / **0.951** | **0.831\* / 0.834\* / 0.901\*** | **0.886** / 0.787 / **0.908** | **0.833 / 0.827 / 0.887** |

*Always-1 Prior count exact: `0.476` on Unseen Pairs, `0.394` on Multi-SCC DAGs. `R = 15` evaluates every model under identical Brouwer-Verified Log-Space Relative Newton decoding. Full 4-stage unified progression and isolated ablations are in `paper/results/table1_main_benchmarks.tex` and `paper/results/tableS1_isolated_ablations.tex`.*

#### Zero-Retraining Decoding Ablation (Identical `Ours (Full, 3-seed)` Weights; `tableS1` Panel B)

| Decoder Variant | `R` | `6+6` (`500`) | `SCC 10*` (`500`) | `RACIPE Krumsiek` (`2k`) | `RACIPE Shin` (`2k`) | Krum. / Shin Prec. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure ML (neural slots, stability & count) | `0` | 0.698 / 0.591 / 0.717 | 0.854 / 0.550 / 0.728 | 0.406 / 0.287 / 0.411 | 0.342 / 0.492 / 0.752 | 0.391 / 0.679 |
| Linear Newton (neural stability & count) | `15` | 0.690 / 0.624 / 0.726 | 0.854 / 0.619 / 0.760 | 0.402 / 0.468 / 0.594 | 0.349 / 0.572 / 0.800 | 0.674 / 0.800 |
| Log-Space Relative Newton + Exact $\lambda(J)$ | `15` | 0.700 / 0.731 / 0.829 | 0.854 / 0.746 / 0.878 | 0.429 / 0.569 / 0.722 | 0.349 / 0.612 / 0.834 | 0.785 / 0.850 |
| **+ Brouwer-Verified Slot Decoding (Ours)** | `15` | **0.814 / 0.793 / 0.899** | **0.888 / 0.776 / 0.904** | **0.505 / 0.595 / 0.740** | **0.448 / 0.651 / 0.867** | **0.870 / 0.921** |

### 2.2 Zero-Shot Transfer to Published Biological GRNs & RACIPE Cell-Fate Circuits (Zero Biological Training)

| Method (3-seed) | `R` | 84 Real GRNs: All (`4,200`) | GRNs `SCC 2–6` (`57`) | GRNs `SCC 7–10` (`27`) | GRNs **`SCC 9–10*`** (`15`) | RACIPE Pooled (`4,000`, cnt/rec/srec) | RACIPE Shin Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ours (Uniform, `n≤6`) | `0` | 0.788 / 0.614 / 0.775 | 0.924 / 0.878 / 0.939 | 0.501 / 0.373 / 0.430 | 0.407 / 0.334 / 0.334 | 0.328 / 0.337 / 0.482 | 0.760 / 0.408 / 0.667 |
| Ours (+ Active `n≤8` & Calib) | `0` | 0.861\* / 0.632\* / 0.832\* | 0.934\* / 0.885 / 0.946\* | 0.705\* / 0.400 / 0.591\* | 0.760\* / 0.363\* / 0.596\* | 0.367\* / 0.391\* / 0.539\* | **0.773** / 0.471\* / 0.674 |
| **Ours (Full: + $L_\infty$ & Rel-ODE)** | `0` | **0.867\* / 0.687\* / 0.856\*** | **0.938\* / 0.896 / 0.953\*** | **0.717\* / 0.496\* / 0.652\*** | **0.768\* / 0.394\* / 0.647\*** | **0.374\* / 0.462\* / 0.661\*** | **0.773 / 0.576\* / 0.918\*** |
| Ours (Uniform, `n≤6`) | `15` | 0.911 / 0.803 / 0.943 | 0.976 / **0.966** / 0.988 | 0.775 / 0.653 / 0.850 | 0.827 / **0.601** / 0.865 | 0.439 / 0.619 / 0.800 | **0.880** / 0.738 / **0.970** |
| **Ours (Full: + $L_\infty$ & Rel-ODE)** | `15` | **0.916 / 0.809\* / 0.946\*** | **0.979** / 0.965 / **0.989** | **0.784 / 0.665\* / 0.856** | **0.832** / 0.600 / **0.870** | **0.476\* / 0.643\* / 0.833\*** | 0.867 / **0.747** / 0.963 |

- ***Drosophila* Gap-Gene Models A & B:** Model B (`{Hb,Kni} → {Kr,Gt}`) achieves exact `1.000 / 1.000 / 1.000` across all 3 AP positions (`37%, 45%, 55%`); Model A achieves `0.667` exact count (`0.733` `FP-HD` at `R = 15`, doubling `Uniform`'s `0.333` count).
- **RACIPE Validation Protocol:** Two published multi-SCC biological switches—**Krumsiek et al. (2011)** myeloid differentiation (`11` genes, `8 → 3` SCCs) and **Shin et al. (2025)** colorectal tumorigenesis reversion switch (`15` genes, `3 → 2 → 7` SCCs + `KLF6 → BHLHE40`)—parameterized via the exact `RACIPELIB.c` half-functional rule (`maxN = 5`, `minF = 2`, `2,000` certified models each) and evaluated on both unfiltered (`all/`) and attractor-consistent (`matched/`) ensembles. Under Brouwer-Verified `R = 15`, `Ours (Full)` reaches **`0.870 / 0.921`** fixed-point precision across all 4,000 Krumsiek/Shin models, **`0.676 / 0.652 / 0.860`** on Krumsiek Matched, and **`0.867 / 0.747 / 0.963`** on Shin Matched.
- **Architectural Boundaries (documented transparently in `figS4`):** (i) Models use `16` DETR slots (`max_fp = 16`), capping recall on heavily saturated Boolean-limit circuits with `48–165` fixed points; (ii) across `284` Biodivine biological models (`≤ 200` genes), `93` (`32.7%`) have largest SCC `≤ 10` genes and `191` (`67.3%`) exceed `N_MAX = 10`.

### 2.3 From-Scratch `0.25×` Data Efficiency (`seed = 0`, Strictly Random Initialization)

Training `SCCNet` strictly from random initialization on **`568,490` solved systems** (`0.246×` Corpus A = **`4.07×` fewer**) with **`87,659` final optimizer steps** (`-27.0%` steps / `-25.7%` GPU time vs. matched Random `120,000` steps; `117,659` including both 15-epoch bootstrap scorers—still `< 120,000`) outperforms both `Ours (Uniform 1.0×, n≤6)` and matched `0.25×` random training (`R = 0`):

| Single-Seed Model (`seed = 0`) | Systems | Opt. Steps | Train (`6g`) | `6+6` (`12g`) | Unseen Pairs | **SCC 9–10\*** | 84 GRNs (All) | RACIPE Pooled |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ours (Uniform `1.0×` Data, `n≤6`) | 2,310,945 | 120,000 | 0.839/0.833/0.863 | 0.686/0.507/0.654 | 0.764/0.661/0.764 | 0.414/0.521/0.365 | 0.775/0.607/0.760 | 0.292/0.329/0.477 |
| Ours (From-Scratch `0.25×` Random, `n≤8`) | 572,381 | 120,000 | 0.831/0.842/0.871 | 0.694/0.579/0.713 | 0.761/0.704/0.793 | 0.778/**0.600**/0.708 | 0.833/0.663/0.840 | 0.332/0.417/0.624 |
| **Ours (From-Scratch `0.25×` Active+InfoBatch, `n≤8`)** | **568,490** | **87,659** | **0.846/0.857\*/0.880\*** | **0.720\*/0.599\*/0.715\*** | **0.768/0.717\*†/0.801\*†** | **0.815\*†/0.585\*/0.731\*†** | **0.850\*†/0.672\*/0.849\*†** | **0.351\*†/0.466\*†/0.665\*†** |

*Under fair Brouwer-Verified `R = 15` (`paper/results/tableS2_from_scratch_efficiency.tex`), `0.25×` Active+InfoBatch reaches `0.880 / 0.856 / 0.934` on Unseen Pairs, `0.870 / 0.774 / 0.894` on `SCC 9–10*`, `0.908 / 0.797 / 0.940` across all 84 GRNs, and significantly beats both `1.0× Uniform` and `0.25× Random` on RACIPE Pooled (`0.450*† / 0.620*† / 0.820*†`).*

### 2.4 Operational Efficiency: Batched Latency & Selective Deferral

- **Single-case batched latency (idle RTX 4090, interleaved; `paper/results/tableS3_latency_deferral.tex`):**
  - **3-seed `SCCNet` (`R = 0`):** **`19.1 ms`** on `3+3` (`2.57×` faster than `GPU Newton (DAG)` at `48.9 ms`; 1-seed: **`6.9 ms`**, `7.1×`), **`19.8 ms`** on `6+6` (`3.02×` faster than `59.8 ms`; 1-seed: **`7.2 ms`**, `8.3×`), **`37.9 ms`** on `12`-gene Diamond DAG (`3.19×` faster than `120.8 ms`; 1-seed: **`13.6 ms`**, `8.9×`), and **`30.5 ms`** on `15`-gene RACIPE Shin.
  - **3-seed `SCCNet` (`R = 15`, Brouwer-Verified):** **`29.7–32.5 ms`** across `3+3`–`6+6`, **`59.7 ms`** on Diamond DAG (`2.02×` faster than `GPU Newton (DAG)`), and **`52.5 ms`** on `15`-gene RACIPE Shin.
  - **CPU 3-seed (`R = 0`):** `46.8–93.8 ms` per case vs. `104 s – 301,000 s` projected median CPU time for exact polyhedral `HomotopyContinuation.jl`.
- **Selective deferral (Learn-then-Test, $\delta = 0.10$):** At `R = 0`, `Ours (Full)` cuts unseen-pair AURC by `-10.4%` (`0.0566 → 0.0507`) and expands certified unseen coverage at $\alpha = 0.10$ from `62.7% → 66.8%` (`+4.1 pp`, empirical risk `0.061 ≤ 0.10`). Pairing with Brouwer-Verified `R = 15` slashes unseen AURC by **`-58.2%`** (`0.0507 → 0.0212`) and train AURC by **`-76.1%`** (`0.0285 → 0.0068`), expanding certified unseen coverage at $\alpha = 0.10$ to **`87.6%`** (`+20.8 pp` over `R = 0`, empirical risk `0.068 ≤ 0.10`) and **`96.9%`** at $\alpha = 0.15$ (risk `0.095`).

---

## 3. Repository Layout

```text
.
├── model.py, solver.py, topology.py       # Unified SCCNet (10.43M params), log-space relative Newton, GPU/CPU float64 Brouwer solver, WL deduplication
├── data.py, generate.py, train.py         # NPY caches, InfoBatchSampler, dataset generation, L_inf + Rel-ODE + calibration tail training
├── compositions.py, assemble.py           # SCC condensation, batched per-SCC inference, forcing invariance P' = P * u, Brouwer-verified decoding
├── evaluate.py, baselines.py, analysis.py # Pipeline evaluation, MLP/threshold/solver baselines, paired bootstrap, timing, Learn-then-Test deferral
├── real_grn.py                            # 84 Biodivine published biological GRNs builder & evaluator
├── homotopy/                              # Julia HomotopyContinuation.jl polyhedral homotopy baseline
├── validation/                            # Published cell-fate models (Krumsiek 2011, Shin 2025, T-cell/lymphopoiesis), RACIPE builder & scorer
├── jobs/                                  # Clean reproduction scripts (data, gen_active_scc, train, train_from_scratch, evaluate, racipe, baselines, homotopy, timing)
├── paper/
│   ├── schematics.py                      # Generates PNAS Figure 1 (fig1_method_schematic.{pdf,png})
│   ├── figures.py                         # Generates Figures 2–5, SI Figures S1–S4, and booktabs LaTeX/CSV Tables 1–2, S1–S3
│   ├── figures/                           # Camera-ready vector .pdf and 300 DPI .png figures
│   └── results/                           # Publication .csv and booktabs .tex tables
├── release/                               # Zenodo-ready checkpoints (.pt), sha256.txt, and zenodo_metadata.json
├── tests/                                 # Unit & end-to-end pipeline regression suite (pytest)
├── requirements.txt                       # Python dependencies
├── README.md                              # Project documentation (single root README)
└── PROGRESS.md                            # Completed milestones and next steps
```

---

## 4. Checkpoints & Zenodo Distribution (`release/`)

Pretrained `.pt` weights are packaged in `release/` for Zenodo deposition (excluded from Git via `.gitignore`) alongside `release/sha256.txt` and `release/zenodo_metadata.json`:

| File | Role | Size | SHA-256 (prefix) |
| :--- | :--- | ---: | :--- |
| **`ours_full_seed{0,1,2}.pt`** | **Recommended 3-seed `Ours (Full: + L∞ & Rel-ODE)` unified `SCCNet` ensemble (`n ≤ 8`)** | 41.8 MB ea | `e8a67923`, `2436c7ce`, `d057d4d1` |
| **`ours_from_scratch_025x_seed0.pt`** | **From-scratch `0.25×`-data `SCCNet` (`568k` systems, random init)** | 41.8 MB | `94d02cf5` |
| `ours_uniform_n6_seed{0,1,2}.pt` | Uniform `n ≤ 6` unified `SCCNet` ensemble (Corpus A) | 41.8 MB ea | `f0a96929`, `f8c261c9`, `92991c53` |
| `baseline_whole_gnn.pt` | Baseline monolithic Whole-Network GNN (`32` slots, Corpus A + W) | 41.9 MB | `7640f689` |

Verify downloaded checkpoints:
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

### Full Training, From-Scratch `0.25×` Scaling & Biological Validation
```bash
# 1. Build synthetic corpora, test/cal pairs & DAGs, and n = 7..10 unseen-SCC benchmarks
bash jobs/data.sh

# 2. Train the Ours (Full) 3-seed unified SCCNet ensemble (active n<=8 + InfoBatch + L_inf/Rel-ODE + calib tail)
for s in 0 1 2; do bash jobs/train.sh ours_full "$s"; done

# 3. Train strictly from scratch on 0.25x data (reuses work/active_025x/cache_active for seeds 1 & 2)
SEED=0 bash jobs/train_from_scratch.sh
SEED=1 bash jobs/train_from_scratch.sh
SEED=2 bash jobs/train_from_scratch.sh

# 4. Evaluate synthetic pairs/DAGs, unseen SCCs, 84 real GRNs, gap genes, and selective deferral
bash jobs/evaluate.sh ours_full

# 5. Run RACIPE zero-shot biological validation (Krumsiek 2011 & Shin 2025)
bash jobs/racipe.sh
```
