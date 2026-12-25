# CoFix: Compositional Neural Solvers for Gene Regulatory Equilibria

[![Paper](https://img.shields.io/badge/Paper-TODO%3A%20Link-1F4E79)](#citation)
[![Checkpoints & Data](https://img.shields.io/badge/Zenodo%20%2F%20Drive-TODO%3A%20Link-3B7A8C)](#2-download-checkpoints--evaluation-bundle)
[![License: MIT](https://img.shields.io/badge/License-MIT-4B5563.svg)](#license)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1F4E79.svg)](#1-environment-setup)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-B83A2D.svg)](#1-environment-setup)

**Official code, pretrained checkpoints, interval-certified benchmarks, biological validation suite, and camera-ready figure scripts for:**
> **Compositional Neural Solvers for Gene Regulatory Equilibria**  
> Shourya Verma, Prateek Gupta, Mengbo Wang, Ananth Grama, and Doraiswami Ramkrishna  
> *Manuscript / Preprint:* `[TODO: add journal / bioRxiv / arXiv link]`  
> *Repository:* `[TODO: add GitHub URL]`  
> *Checkpoints & Evaluation Bundle (`CoFix_eval_bio_bundle_v2.1.zip`, 501.5 MB):* `[TODO: add Zenodo DOI / Google Drive URL]`

<p align="center">
  <img src="paper/figures/fig1_method_schematic.png" alt="CoFix conceptual overview" width="100%"/>
</p>

**CoFix** enumerates **all fixed points** (both stable attractors and unstable transition saddles), their continuous log-scale coordinates, and their exact Jacobian stability for continuous shifted-Hill gene regulatory networks (GRNs). By decomposing any network into strongly connected components (SCCs) along its Tarjan condensation DAG and absorbing incoming upstream regulation into effective production rates ($P_i' = P_i u_i$), one size-agnostic neural operator (`SCCNet`, 10.43M parameters) solves every feedback module without downstream adapters. Pairing learned basin proposals (`CoFix (NN)`) with batched float64 damped log-space relative Newton, exact analytical Jacobian eigenvalues, and a necessary Brouwer parity check (`CoFix (NN + Newton)`) achieves zero-shot extrapolation to 12-gene multi-module DAGs, strictly unseen 9- to 14-gene feedback cores, 84 published biological networks, 4,000 interval-certified RACIPE cell-fate circuits, and a 14-gene clinical acute myeloid leukemia signaling core.

---

## Table of Contents

1. [Reviewer Quickstart (End-to-End Reproduction)](#reviewer-quickstart-end-to-end-reproduction)
2. [Download Checkpoints & Evaluation Bundle](#2-download-checkpoints--evaluation-bundle)
3. [Running Evaluation & Biological Validation](#3-running-evaluation--biological-validation)
4. [Reproducing Every Manuscript Figure & PDF](#4-reproducing-every-manuscript-figure--pdf)
5. [Method Summary](#5-method-summary)
6. [Headline Benchmark Results](#6-headline-benchmark-results)
7. [Training & Benchmark Generation from Scratch](#7-training--benchmark-generation-from-scratch)
8. [Repository Layout](#8-repository-layout)
9. [Citation & License](#citation)

---

## Reviewer Quickstart (End-to-End Reproduction)

### 1. Environment Setup

Tested on Linux with Python 3.10+, PyTorch 2.1+ (CUDA GPU recommended; CPU supported for unit tests and single-network inference), and `tectonic` (optional, for compiling `paper/main.pdf`).

```bash
git clone [TODO: insert GitHub repository URL]
cd CoFix-GRN

# Recommended: clean conda or venv environment
conda create -n cofix python=3.10 -y && conda activate cofix
pip install -r requirements.txt

export PYTHONPATH=$PWD
```

### 2. Download Checkpoints & Evaluation Bundle

All pretrained weights, interval-certified synthetic and biological test suites, cached RACIPE ground-truth tables, and precomputed evaluation logs are packaged into a single verified archive (**501.5 MB** compressed, 942.0 MB extracted) hosted externally to keep the Git repository lightweight:

- **Download:** `[TODO: insert Zenodo DOI or Google Drive direct link for CoFix_eval_bio_bundle_v2.1.zip]`
- **Expected Archive SHA-256:** `39cc220d325d7f8a7e061ed13089c0d83f2449854c2bec2d1e79d5e4eefb4695`

Unpack the bundle directly into the repository root and verify all 10 pretrained checkpoints:

```bash
# Verify bundle checksum (optional)
sha256sum CoFix_eval_bio_bundle_v2.1.zip

# Unpack directly into the repository root
unzip CoFix_eval_bio_bundle_v2.1.zip -d .

# Verify all 10 pretrained PyTorch checkpoints (10/10 OK)
(cd release && sha256sum -c sha256.txt)
```

<details>
<summary><b>Click to inspect full archive contents & checkpoint manifest (10 pretrained models)</b></summary>

| Bundle Directory / File | Contents | Files | Raw Size |
| :--- | :--- | ---: | ---: |
| `release/` | 10 SHA-256 verified `.pt` checkpoints + `sha256.txt` + `zenodo_metadata.json` | 12 | 418.0 MB |
| `work/train/mlp_seed0/` | Compositional MLP comparison baseline (`best.pt`, `config.json`) | 2 | 40.8 MB |
| `work/full/compositions/` | 34 interval-certified calibration & test pair / multi-SCC DAG suites | 614 | 46.0 MB |
| `work/large_scc/benchmarks/` | 15 interval-certified large & unseen SCC suites (`test_scc7..14`, `test_7p3..9p3`) | 94 | 26.0 MB |
| `work/full/real_grn/` & `corpusA/cache/` | *Drosophila* gap-gene Models A & B + Corpus A split indices for figure scripts | 8 | 27.5 MB |
| `work/validation/racipe/` | 4,000 interval-certified RACIPE Myeloid & Colorectal circuits (`all/`, `matched/`) + cached ground-truth SCC tables (`_tables_all/`, `_tables_matched/`) | 164 | 48.0 MB |
| `work/validation/cases/` | 12 published threshold-logic biological validation circuits + cached tables | 86 | 28.2 MB |
| `work/real/networks/` & `sources/bbm/` | 84 published Biodivine & textbook GRNs (4,200 draws) + 14-gene clinical FLT3-ITD AML model (`bbm272`) | 1,094 | 186.0 MB |
| `logs/eval_final/` & `logs/validation/` | Precomputed evaluation & bio-validation CSVs/JSONs for instant figure reproduction | 8,649 | 121.6 MB |

| Checkpoint (`release/`) | Role | Params | SHA-256 (prefix) |
| :--- | :--- | :---: | :--- |
| **`ours_full_seed{0,1,2}.pt`** | **Recommended 3-seed `CoFix` ensemble** (`n <= 8`, active + InfoBatch + $L_\infty$/Rel-ODE + calib) | 10.43M | `e8a67923`, `2436c7ce`, `d057d4d1` |
| **`ours_from_scratch_025x_seed{0,1,2}.pt`** | **3-seed `CoFix (25% data)` ensemble** (random init, 568,490 active systems, `4.1×` less data) | 10.43M | `94d02cf5`, `c51553d0`, `c75fba70` |
| `ours_uniform_n6_seed{0,1,2}.pt` | 3-seed `Base uniform (n <= 6)` reference ensemble (Corpus A, 2.31M systems) | 10.43M | `f0a96929`, `f8c261c9`, `92991c53` |
| `baseline_whole_gnn.pt` | Monolithic `Whole-net GNN` baseline (`32` decoder slots, no SCC decomposition) | 10.45M | `7640f689` |

</details>

### 3. Running Evaluation & Biological Validation

#### A. Run Unit & Pipeline Regression Suite (26 Tests)

```bash
PYTHONPATH=$PWD pytest -q tests/
```

#### B. Quick Inference on Synthetic Compositions & Unseen Modules

```bash
# CoFix (NN) — pure neural inference (R = 0) on 12-gene 6+6 compositions
python evaluate.py pipeline \
  --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
  --eval_dir work/full/compositions/test_6p6 \
  --refine_steps 0 \
  --out_csv out_6p6_nn.csv

# CoFix (NN + Newton) — damped log-space Newton + exact Jacobian eigenvalues + Brouwer check (R = 15)
python evaluate.py pipeline \
  --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
  --eval_dir work/full/compositions/test_6p6 \
  --refine_steps 15 \
  --out_csv out_6p6_newton.csv

# Zero-shot evaluation on strictly unseen 14-gene SCCs (beyond N_max = 10)
python evaluate.py pipeline \
  --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
  --eval_dir work/large_scc/benchmarks/test_scc14 \
  --refine_steps 15 \
  --out_csv out_scc14_newton.csv
```

*(Add `--keep_converged` for `All Conv.` decoding without the Brouwer parity fallback.)*

#### C. Full Biological Validation (RACIPE 4,000 Circuits, Phase Portraits, Dissection & Size Sweep)

```bash
# Re-run end-to-end biological validation (phase portraits, 0.1/0.5-dec failure dissection,
# controlled n = 2..10 size sweep, biological SCC calls, and biological figures Fig. 5, Fig. 6, Fig. S3)
REPO=$PWD PYTHON=$(which python) bash jobs/bio_validation.sh

# Or run individual biological validation modules directly:
# 1) Strict 0.1-decade failure & saddle-class dissection on all 4,000 RACIPE circuits
python validation/scripts/failure.py run \
  --data_dir work/validation/racipe/all --networks krumsiek2011 shin2025 \
  --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
  --out_dir logs/validation/bio_validation_full/failure_v2/all --tols 0.5 0.1

# 2) Controlled SCC size sweep (n = 2..14 under training vs. RACIPE priors + biological SCC calls)
python validation/scripts/size_sweep.py real \
  --data_dir work/validation/racipe/all --networks krumsiek2011 shin2025 \
  --table_cache_dir work/validation/racipe/_tables_all \
  --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
  --out_dir logs/validation/bio_validation_full/size_sweep

# 3) Zero-shot evaluation across all 84 published Biodivine & textbook GRNs (4,200 draws)
python real_grn.py evaluate \
  --data_dir work/real/networks \
  --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
  --refine_steps 15 --out_dir logs/eval_real_check
```

#### D. Full Synthetic Evaluation, Unseen `11*–14*` Extrapolation & External Baselines

```bash
# Evaluate pairs, multi-SCC DAGs, unseen SCCs (7..10*), 84 real GRNs, gap genes, and LTT deferral
bash jobs/evaluate.sh ours_full

# Evaluate external baselines (Random Newton Whole/DAG 15–200st, ODE 32-IC, MLP, GPU Pareto timing)
bash jobs/baselines.sh

# Evaluate strictly unseen SCC 11*–14* (2,000 interval-certified circuits)
PYTHONPATH=$PWD python jobs/eval_unseen_scc11_14.py --sizes 11 12 13 14 --n_cases 500
```

---

## 4. Reproducing Every Manuscript Figure & PDF

Every manuscript figure (6 Main Figures + 5 SI Figures; zero dense tables in the manuscript) is generated by a **single standalone Python script** sharing unified typography, color palette, and 10,000-resample paired bootstrap loaders in `paper/plot_style.py`:

```bash
# Regenerate all 11 camera-ready figures (.pdf + 300 DPI .png) and machine-readable CSVs
for s in \
  paper/fig1_schematic.py \
  paper/fig2_compositional.py \
  paper/fig3_unseen_scc.py \
  paper/fig4_ablations_efficiency.py \
  paper/fig5_bio_transfer.py \
  paper/fig6_bio_mechanistic.py \
  paper/figS1_training_efficiency.py \
  paper/figS2_diagnostics_boundaries.py \
  paper/figS3_bio_portraits.py \
  paper/figS4_benchmark_matrices.py \
  paper/figS5_ablations_ops_summary.py \
  paper/build_tables.py; do
  PYTHONPATH=$PWD python "$s"
done

# Compile the complete 24-page manuscript + SI Appendix PDF (requires tectonic or pdflatex + bibtex)
(cd paper && tectonic -X compile main.tex)
```

| Manuscript Figure | Standalone Script | Output (`paper/figures/`) | Content |
| :--- | :--- | :--- | :--- |
| **Fig. 1** (`A–C`) | `paper/fig1_schematic.py` | `fig1_method_schematic.pdf` | Conceptual schematic: Tarjan factorization, forcing invariance, shared `SCCNet` + verification |
| **Fig. 2** (`A–I`) | `paper/fig2_compositional.py` | `fig2_compositional_generalization.pdf` | Pair-size scaling (`6g`–`12g`), pooled unseen pairs & DAGs, `k>=3`, AURC, Learn-then-Test |
| **Fig. 3** (`A–I`) | `paper/fig3_unseen_scc.py` | `fig3_unseen_scc_scaling.pdf` | Zero-shot extrapolation across isolated SCCs `n = 7..14*` (all & `k>=3`) and composed pairs |
| **Fig. 4** (`A–I`) | `paper/fig4_ablations_efficiency.py` | `fig4_ablations_efficiency.pdf` | Component ablations, $L_\infty$/Rel-ODE, 5-rung decoding, Power-SBAL, InfoBatch, `4.1×` efficiency, GPU Pareto |
| **Fig. 5** (`A–I`) | `paper/fig5_bio_transfer.py` | `fig5_bio_transfer.pdf` | Zero-shot 84 published GRNs, 4,000 RACIPE circuits, controlled `n = 2..14` sweep, saddle dissection |
| **Fig. 6** (`A–H`) | `paper/fig6_bio_mechanistic.py` | `fig6_bio_mechanistic.pdf` | Myeloid (11g) & Colorectal (15g) graphs, multiplicity & per-module recall, 4-column phase portraits |
| **Fig. S1** (`A–I`) | `paper/figS1_training_efficiency.py` | `figS1_training_efficiency.pdf` | Training budget, Power-SBAL multistable enrichment, full synthetic & biological internal progression |
| **Fig. S2** (`A–I`) | `paper/figS2_diagnostics_boundaries.py` | `figS2_diagnostics_boundaries.pdf` | OFF-gene error, in-degree density, 16-slot & 284-model Biodivine scope, step plateau, GPU scaling, LTT risk |
| **Fig. S3** (`A–D`) | `paper/figS3_bio_portraits.py` | `figS3_bio_portraits.pdf` | Core GRNs + 4-column phase portraits: Colorectal 7g (`9/9`, `7/7`), Myeloid 8g (`7/7`), 14g AML (`5/5`) |
| **Fig. S4** (`A–I`) | `paper/figS4_benchmark_matrices.py` | `figS4_benchmark_matrices.pdf` | Complete composed scaling, 95% CI paired gains vs. 16s/64s/Whole-net GNN, `k>=3`, biological overview |
| **Fig. S5** (`A–I`) | `paper/figS5_ablations_ops_summary.py` | `figS5_ablations_ops_summary.pdf` | Complete 12-config ablations, decoding trajectory, `4.1×` scaling, GPU speedup & accuracy, LTT dumbbells |

---

## 5. Method Summary

Any directed GRN governed by multiplicative shifted-Hill ODEs,
$$\frac{dx_i}{dt} = P_i \prod_{j \to i} H_{ji}(x_j) - K_i x_i, \qquad H_{ji}(x_j) = \frac{1 + F_{ji}(x_j / T_{ji})^{n_{ji}}}{1 + (x_j / T_{ji})^{n_{ji}}},$$
decomposes uniquely via Tarjan's algorithm into a condensation DAG of maximal SCCs:

1. **Exact Forcing Invariance ($P_i' = P_i u_i$):** Given any upstream equilibrium branch $\mathbf{x}_{\mathrm{up}}^*$, incoming cross-SCC edges collapse into a positive constant $u_i = \prod_{j \to i,\; j \notin V_m} H_{ji}(x_{\mathrm{up},j}^*)$. Rescaling basal production $P_i' = P_i u_i$ maps every downstream SCC into the exact same autonomous ODE family as a root module, enabling a single shared size-agnostic `SCCNet` (`10.43M` parameters, `16` slot queries, nominal normalization width `N_MAX = 10`) to solve arbitrary DAGs without adapter modules.
2. **Zero-Retraining Log-Space Newton & Brouwer Parity Verification:** All ancestor-consistent forcing contexts for an SCC execute in one batched pass (`walk_dag_batched`) with cached Thomas feedback class. At `R = 15`, batched float64 damped log-space relative Newton refines all 16 slots simultaneously, computes exact analytical Jacobian eigenvalues $\lambda(\mathbf{J})$ on converged roots ($\max_i |f_{s,i}| < 10^{-6}$), and verifies the necessary Brouwer degree parity condition ($\sum \operatorname{sgn}\det(-\mathbf{J}) = +1$ over odd hyperbolic sets).
3. **Physics-Balanced Supervision & `4.1×` Data Efficiency:** Worst-gene ($L_\infty$) coordinate Huber loss and log-balanced relative ODE residuals $r_i = f_i / (P_i' R_i + K_i x_i) \in [-1, 1]$ eliminate repressed OFF-gene coordinate drift. Combining label-free Physics-Residual Power-SBAL active generation (`1.5×–1.8×` multistable enrichment) with unbiased InfoBatch pruning (`-21%` to `-27%` steps) trains `CoFix (25% data)` from random initialization on `568,490` systems (`4.07×` fewer than the `2.31M` uniform corpus).
4. **Risk-Controlled Selective Deferral:** 3-seed ensemble confidence scores calibrate finite-sample Learn-then-Test thresholds ($\delta = 0.10$), bounding empirical count error below $\alpha$ on accepted queries while routing uncertain networks to an exhaustive solver.

---

## 6. Headline Benchmark Results

All synthetic benchmarks (**23,800 circuits** across 49 suites), all **4,000 RACIPE cell-fate circuits**, and all **7,800 controlled size-sweep calls** are certified by GPU interval branch-and-prune Krawczyk verification (**0 uncertified cases**). Every numerical baseline uses identical corner-plus-random seeding, float64 damped log-space relative Newton, and exact Jacobian eigenvalues. `*` marks 95% paired bootstrap CI $> 0$ vs. matched-budget `Random Newton (DAG, 16s)` (10,000 resamples).

### 6.1 Synthetic Compositions & Strictly Unseen Feedback Cores (`Count Exact / Position Recall / Stability Acc`)

| Method | `R` | Train (`6g`) | `6+6` (`12g`) | Unseen Pairs (`7–12g`) | Multi-SCC DAGs | Pairs (`n=7,8`) | **SCC 9–10\*** (Unseen) | **9+3\*** (Unseen) | **SCC 11–14\*** (`> N_max`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Compositional MLP | `0` | 0.639 / 0.250 / 0.310 | 0.474 / 0.007 / 0.012 | 0.578 / 0.081 / 0.122 | 0.502 / 0.098 / 0.167 | 0.478 / 0.001 / 0.001 | 0.685 / 0.000 / 0.000 | 0.460 / 0.001 / 0.000 | — |
| Whole-net GNN (NN) | `0` | 0.785 / 0.607 / 0.731 | 0.002 / 0.281 / 0.042 | 0.400 / 0.413 / 0.376 | 0.064 / 0.294 / 0.100 | 0.006 / 0.292 / 0.044 | 0.017 / 0.512 / 0.060 | 0.003 / 0.275 / 0.037 | 0.000 / 0.323 / 0.029 |
| Whole-net GNN + Newton (32s) | `15` | 0.909 / 0.850 / 0.945 | 0.658 / 0.622 / 0.733 | 0.789 / 0.703 / 0.859 | 0.654 / 0.525 / 0.750 | 0.637 / 0.632 / 0.722 | 0.839 / **0.824** / 0.879 | 0.605 / 0.666 / 0.688 | 0.741 / **0.686** / 0.789 |
| ODE solver (32 ICs) | `0` | 0.299 / 0.364 / 0.456 | 0.274 / 0.306 / 0.480 | 0.276 / 0.305 / 0.438 | 0.128 / 0.133 / 0.230 | 0.215 / 0.275 / 0.394 | 0.534 / 0.499 / 0.674 | 0.165 / 0.266 / 0.350 | 0.517 / 0.448 / 0.647 |
| Random Newton (DAG, 16s) | `15` | 0.682 / 0.743 / 0.858 | 0.420 / 0.391 / 0.614 | 0.541 / 0.542 / 0.741 | 0.554 / 0.604 / 0.797 | 0.408 / 0.393 / 0.591 | 0.575 / 0.438 / 0.664 | 0.378 / 0.386 / 0.554 | 0.548 / 0.358 / 0.612 |
| Random Newton (DAG, 64s) | `15` | 0.867 / 0.909 / 0.956 | 0.594 / 0.611 / 0.792 | 0.750 / 0.790 / 0.901 | 0.776 / 0.832 / 0.931 | 0.591 / 0.636 / 0.790 | 0.682 / 0.589 / 0.787 | 0.550 / 0.602 / 0.740 | 0.642 / 0.495 / 0.736 |
| **CoFix (NN)** | `0` | 0.859\* / 0.855\* / 0.886\* | 0.712\* / 0.565\* / 0.720\* | 0.792\* / 0.706\* / 0.810\* | 0.783\* / 0.745\* / 0.838\* | 0.742\* / 0.581\* / 0.712\* | 0.831\* / 0.561\* / 0.739\* | 0.708\* / 0.545\* / 0.649\* | 0.713\* / 0.398\* / 0.591\* |
| **CoFix (25% data)** | `15` | 0.955\* / 0.946\* / 0.978\* | 0.828\* / **0.772\*** / 0.903\* | 0.898\* / 0.860\* / 0.942\* | 0.921\* / 0.881\* / 0.960\* | 0.842\* / 0.794\* / 0.898\* | 0.860\* / 0.753\* / 0.893\* | 0.825\* / 0.757\* / 0.871\* | 0.787\* / 0.625\* / 0.837\* |
| **CoFix (NN + Newton)** | `15` | **0.963\* / 0.950\* / 0.980\*** | **0.832\*** / 0.769\* / **0.906\*** | **0.904\* / 0.867\* / 0.948\*** | **0.936\* / 0.903\* / 0.968\*** | **0.845\* / 0.808\* / 0.909\*** | **0.867\*** / 0.760\* / **0.902\*** | **0.833\* / 0.789\* / 0.888\*** | **0.790\*** / 0.639\* / **0.838\*** |

*On multistable (`k >= 3`) strictly unseen cores, `CoFix (NN + Newton)` outperforms 16-seed Random Newton **14.5×** on `SCC 9–10*` (`62.2%` vs. `4.3%`) and **9.3×** on `SCC 11–14*` (`41.8%` vs. `4.5%`). Sweeping random Newton from 15 to 200 steps (`paper/results/step_sweep.csv`) changes accuracy by at most `+2.4 pp` (16s) and `+4.8 pp` (64s).*

### 6.2 Zero-Shot Transfer to Published Biological Networks & RACIPE Cell-Fate Circuits

| Method | `R` | All 84 GRNs (`4,200`) | GRNs `2–6` (`57`) | GRNs `7–10` (`27`) | GRNs **`9–10*`** (`15`) | RACIPE 4k (`cnt / rec / srec`) | Myeloid Match | Colorectal Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Compositional MLP | `0` | 0.614 / 0.104 / 0.253 | 0.695 / 0.217 / 0.373 | 0.442 / 0.001 / 0.000 | 0.521 / 0.000 / 0.000 | 0.127 / 0.000 / 0.000 | 0.264 / 0.000 / 0.000 | 0.013 / 0.000 / 0.000 |
| ODE solver (32 ICs) | `0` | 0.419 / 0.251 / 0.626 | 0.501 / 0.335 / 0.707 | 0.246 / 0.175 / 0.456 | 0.237 / 0.238 / 0.399 | 0.072 / 0.171 / 0.788 | 0.251 / 0.319 / **0.889** | 0.493 / 0.366 / 0.985 |
| Random Newton (DAG, 16s) | `15` | 0.655 / 0.532 / 0.790 | 0.789 / 0.781 / 0.914 | 0.372 / 0.305 / 0.527 | 0.427 / 0.301 / 0.553 | 0.075 / 0.335 / 0.613 | 0.187 / 0.204 / 0.377 | 0.547 / 0.565 / 0.859 |
| Random Newton (DAG, 64s) | `15` | 0.799 / 0.727 / 0.899 | 0.923 / 0.947 / 0.978 | 0.537 / 0.525 / 0.734 | 0.599 / 0.460 / 0.747 | 0.181 / 0.590 / **0.872** | 0.375 / 0.452 / 0.814 | 0.760 / 0.661 / **0.993** |
| **CoFix (NN)** | `0` | 0.867\* / 0.687\* / 0.856\* | 0.938\* / 0.896\* / 0.953\* | 0.717\* / 0.496\* / 0.652\* | 0.768\* / 0.394\* / 0.647\* | 0.374\* / 0.462\* / 0.661\* | 0.555\* / 0.348\* / 0.612\* | 0.773\* / 0.576 / 0.918\* |
| **CoFix (25% data)** | `15` | 0.908\* / 0.794\* / 0.943\* | 0.974\* / 0.962\* / 0.987\* | 0.767\* / 0.639\* / 0.849\* | 0.821\* / 0.559\* / 0.868\* | 0.453\* / 0.623\* / 0.818\* | 0.639\* / 0.623\* / 0.860\* | **0.893\*** / 0.730\* / 0.978\* |
| **CoFix (NN + Newton)** | `15` | **0.916\* / 0.809\* / 0.946\*** | **0.979\* / 0.965\* / 0.989\*** | **0.784\* / 0.665\* / 0.856\*** | **0.832\* / 0.600\* / 0.870\*** | **0.476\* / 0.643\*** / 0.833\* | **0.676\* / 0.652\*** / 0.860\* | 0.867\* / **0.747\*** / 0.963\* |

- **Unstable Saddle Recovery (0.1-dec strict tolerance):** Over matched-budget 16-seed Random Newton, `CoFix (NN + Newton)` achieves **2.3×** stable / **4.9×** 1-unstable saddle / **6.2×** $\ge 2$-unstable saddle recall on myeloid circuits (`73.8% / 56.9% / 38.4%`) and **1.2× / 1.7× / 2.9×** on colorectal circuits (`86.7% / 71.2% / 50.9%`), plus `100.0%` exact recovery across all `9,941` myeloid 3-gene calls and `5,000` colorectal 2-gene `{SREBF1, YY1}` calls.
- **GPU Accuracy–Latency & Selective Deferral:** Single-seed `CoFix (1-seed)` runs in `58.2 ms` (`6+6`, `89%`), `118.1 ms` (12g diamond, `97%`), and `127.4 ms` (15g colorectal, `42%`) on one RTX 4090—**`3.1×–9.4×` faster** than exhaustive GPU DAG Newton and faster & far more accurate than 64-seed Random Newton. Under Learn-then-Test ($\delta = 0.10$), `CoFix (NN + Newton)` achieves `0.0210` unseen AURC (`63.7%` certified coverage at $\alpha = 0.05$, `87.1%` at $\alpha = 0.10$, `97.7%` at $\alpha = 0.15$).

---

## 7. Training & Benchmark Generation from Scratch

If you wish to regenerate the multi-million-system synthetic training corpora and retrain every model from random initialization (requires an NVIDIA GPU; ~50 min/seed for `CoFix (25% data)` on one RTX 4090):

```bash
# 1. Generate synthetic training corpora, calibration/test pairs, DAGs, and n = 7..10 unseen SCCs
bash jobs/data.sh

# 2. Train the 3-seed CoFix ensemble (n <= 8 active + InfoBatch + L_inf/Rel-ODE + calibration tail)
for s in 0 1 2; do bash jobs/train.sh ours_full "$s"; done

# 3. Train the 3-seed CoFix (25% data) from-scratch ensemble (568,490 active systems)
for s in 0 1 2; do SEED=$s bash jobs/train_from_scratch.sh; done

# 4. (Optional) Generate the 4,000 RACIPE circuits from scratch before running jobs/bio_validation.sh
bash jobs/racipe.sh
```

---

## 8. Repository Layout

```text
.
├── model.py, solver.py                    # SCCNet (10.43M params) & float64 damped log-space relative Newton solver
├── topology.py, data.py, generate.py      # WL isomorphism deduplication, NPY caches, InfoBatchSampler, dataset generation
├── train.py, compositions.py, assemble.py # L_inf + Rel-ODE + calibration training, Tarjan condensation, batched per-SCC inference
├── evaluate.py, baselines.py, analysis.py # Pipeline eval, Random Newton Whole/DAG (15–200st), ETDRK4 ODE, GPU Pareto, LTT
├── real_grn.py                            # 84 published Biodivine & textbook GRN builder and evaluator
├── homotopy/                              # Julia HomotopyContinuation.jl polyhedral homotopy baseline
├── validation/                            # GPU interval Krawczyk certifier, RACIPE generator, phase portraits & size sweep
├── jobs/                                  # End-to-end Slurm/bash reproduction scripts (data, train, evaluate, baselines, bio)
├── paper/
│   ├── main.tex, main.bib, main.pdf       # Complete 24-page manuscript + SI Appendix (6 main + 5 SI figures)
│   ├── plot_style.py, build_tables.py     # Unified Nature visual style, 10k paired bootstrap loaders & CSV exporter
│   ├── fig1_schematic.py .. fig6_bio_mechanistic.py               # Standalone main figure scripts (Figs. 1–6)
│   ├── figS1_training_efficiency.py .. figS5_ablations_ops_summary.py  # Standalone SI figure scripts (Figs. S1–S5)
│   ├── figures/                           # Camera-ready vector .pdf and 300 DPI .png figures
│   └── results/                           # Machine-readable .csv benchmark tables (incl. step_sweep.csv & table_scc11_14.csv)
├── release/                               # Checksum manifest (sha256.txt) & zenodo_metadata.json (weights via external bundle)
├── tests/                                 # 26 unit, active-learning, InfoBatch, and end-to-end pipeline regression tests
├── requirements.txt                       # Python dependencies
└── README.md                              # This file
```

---

## Citation

If you use **CoFix**, our pretrained checkpoints, or the interval-certified GRN benchmark suites in your research, please cite:

```bibtex
@article{verma2026cofix,
  title   = {Compositional Neural Solvers for Gene Regulatory Equilibria},
  author  = {Verma, Shourya and Gupta, Prateek and Wang, Mengbo and Grama, Ananth and Ramkrishna, Doraiswami},
  journal = {[TODO: Journal / Preprint]},
  year    = {2026},
  doi     = {[TODO: Manuscript DOI]},
  url     = {[TODO: GitHub Repository URL]}
}
```

*Pretrained Checkpoints & Evaluation Bundle DOI:* `[TODO: insert Zenodo DOI]`

---

## License

This project is released under the **MIT License**.
