# CoFix: Learning Fixed Points of Cell-Fate Landscapes by Exact Modular Assembly

[![Preprint](https://img.shields.io/badge/Preprint-PDF-0064E0)](paper/final_paper/bioarxiv_template.pdf)
[![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25825933-3B7A8C)](https://doi.org/10.5281/zenodo.25825933)
[![License: MIT](https://img.shields.io/badge/License-MIT-4B5563.svg)](#license)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1F4E79.svg)](#1-installation)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-B83A2D.svg)](#1-installation)

**Official code, pretrained checkpoints, interval-certified benchmarks, biological validation suite, and figure scripts for:**
> **Learning Fixed Points of Cell-Fate Landscapes by Exact Modular Assembly**  
> Shourya Verma<sup>†</sup>, Prateek Gupta<sup>†</sup>, Mengbo Wang, Ananth Grama<sup>*</sup>, and Doraiswami Ramkrishna  
> *Preprint:* [`paper/final_paper/bioarxiv_template.pdf`](paper/final_paper/bioarxiv_template.pdf) (`[TODO: add bioRxiv DOI]`)  
> *Checkpoints & Data Bundle (`CoFix_eval_bio_bundle_v2.2.zip`, 479 MiB / 502.3 MB):* [Zenodo (`10.5281/zenodo.25825933`)](https://doi.org/10.5281/zenodo.25825933)

<p align="center">
  <img src="paper/figures/regulatory_network_figure.png" alt="CoFix modular fixed-point factorization overview" width="100%"/>
</p>

**CoFix** finds both **stable cell-fate attractors** and **unstable transition saddles** of continuous Hill-kinetics gene regulatory networks (GRNs). Any network decomposes along its strongly connected components (SCCs) into an acyclic graph of feedback modules: fixing upstream modules to any steady state simply rescales downstream production rates, leaving every module in the same ODE family so global fixed points and stabilities assemble exactly.

---

## Architecture

<p align="center">
  <img src="paper/figures/sccnet_architecture_figure.png" alt="SCCNet architecture, training objective, and inference pipeline" width="100%"/>
</p>

- **One shared module solver (`SCCNet`, 10.43M parameters):** Six message-passing layers, one self-attention layer, and a 16-query transformer decoder trained strictly on single 2- to 8-gene modules propose up to 16 candidate fixed points and an odd root count per module.
- **Refinement and assembly:** Damped log-space Newton refinement (15 steps) polishes proposals to relative steady-state tolerance (`1e-6`) with exact analytical Jacobian eigenvalues, and topological assembly combines module solutions across the network.
- **High-precision decoding & deferral:** Returning all distinct converged roots (`--keep_converged`) achieves **99.0%–100.0% precision** on the four decoding benchmarks (`6+6`, 10-gene SCCs, and both RACIPE networks), while ensemble confidence supports Learn-then-Test deferral to a 100%-certified GPU interval Krawczyk solver.

---

## Key Results

All synthetic benchmarks (23,800 circuits) and 4,000 RACIPE cell-fate models are certified by GPU interval branch-and-prune Krawczyk verification (zero uncertified cases).

| Benchmark | Metric | **CoFix** | Random Newton (64s) | Random Newton (16s) | Whole-net + Newton |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Unseen module pairs (`7–12g`, 4,000) | Exact set | **88%** | 75% | 54% | 77% |
| Three or four SCC DAGs (`9–12g`, 3,000) | Exact set | **91%** | 78% | 55% | 65% |
| Unseen single SCCs (`9–10g` / `11–14g`, 3,000) | Exact set | 83% / **76%** | 68% / 64% | 58% / 55% | **84%** / 74% |
| Unseen multistable SCCs (`9–10g` / `11–14g`, `>=3` FPs) | Exact set | **53%** / **36%** | 23% / 15% *(200 steps)* | 4% / 5% | — |
| 84 published GRNs (`4,200` draws / `9–10g` cores) | Exact set | **89.6%** / **79.6%** | 79.9% / 59.9% | 65.5% / 42.7% | — |
| 4,000 RACIPE cell-fate circuits (pooled, 0.5 dec) | Exact set | **38.9%** | 18.1% | 7.5% | — |
| RACIPE unstable saddles (Myeloid / Colorectal) | Recall | **50.3%** / **60.2%** | 24.7% / 54.7% | — | — |

- **Idle RTX 4090 GPU speed:** Single-seed `CoFix` (`--keep_converged`) lies on the exact-set Pareto frontier across all 7 tested architectures (`10.5 ms` on 10g SCCs, `19.3 ms` on `6+6`, `39.8 ms` on 12g diamonds, `34.5 ms` on 15g colorectal models), running **1.4–5.0× faster** in median runtime (**1.9–7.7×** mean) than certified Interval Krawczyk and **2.6–10.2× faster** than uncertified multi-round GPU Newton. At larger GPU budgets, 512 parallel random starts overtake the 3-seed ensemble.
- **Selective deferral:** Per-shape Learn-then-Test calibration answers **87.1%** of unseen pairs at target count error `0.10` (`6.2%` observed error; `0.021` AURC), routing uncertain cases to the interval solver.

---

## Biological Validation

<p align="center">
  <img src="paper/figures/fig5_bio_transfer.png" alt="Zero-shot transfer to 84 published topologies, 4,000 RACIPE cell-fate models, controlled 2-14g size sweep, and unstable saddle recall" width="100%"/>
</p>

- **84 published topologies:** Zero-shot transfer recovers **89.6%** of exact fixed-point sets overall (`97.3%` on 2–6g cores and **79.6%** on unseen 9–10g cores vs. `59.9%` for 64 random starts).
- **4,000 RACIPE cell-fate circuits** (11-gene myeloid differentiation and 15-gene colorectal tumorigenesis reversion, 90,834 certified fixed points): `CoFix` shows its strongest advantage on **unstable saddles**—at strict 0.1-decade tolerance, recovering **56.9%** of 1-unstable and **38.4%** of `>=2`-unstable myeloid saddles (**4.9×** and **6.2×** over 16 random starts) and **71.2%** / **50.9%** on colorectal (**1.7×** / **2.9×**). Forward ODE integration (`86.1%` myeloid) and 64 random starts (`92.8%` colorectal) remain stronger when only stable attractors are needed, making `CoFix` complementary to simulation.

<p align="center">
  <img src="paper/figures/fig6_bio_mechanistic.png" alt="Myeloid and Colorectal interaction graphs, multiplicity and per-module recall, and mechanistic phase portraits" width="100%"/>
</p>

- **Module-level error attribution (`36,460` multi-gene calls, 0.1 dec):** Small modules are solved near-perfectly (**100.0%** exact set on 9,941 myeloid 3g calls and 5,000 colorectal 2g calls; **97.2%** on 2,000 colorectal 3g calls). Errors concentrate in the crowded 7-gene colorectal (`4.4` FPs/call, `66.0%` recall) and 8-gene myeloid (`5.0` FPs/call, `58.5%` recall) cores, tracking fixed-point multiplicity rather than RACIPE parameter shift across a 7,800-system controlled sweep (`n = 2..14`).

---

## Reproducing Our Work

### 1. Installation

```bash
git clone https://github.com/shouryaverma/CoFix-GRN.git
cd CoFix-GRN

conda create -n cofix python=3.10 -y && conda activate cofix
pip install -r requirements.txt
```

### 2. Download Checkpoints & Evaluation Bundle

Pretrained checkpoints (`release/*.pt`), interval-certified benchmarks (`work/`), and precomputed evaluation summaries (`logs/`) are distributed in a single verified archive (**479 MiB / 502.3 MB**, `CoFix_eval_bio_bundle_v2.2.zip`) so the repository stays lightweight:

- **Zenodo Record:** [`10.5281/zenodo.25825933`](https://doi.org/10.5281/zenodo.25825933) *(all versions: [`10.5281/zenodo.25825932`](https://doi.org/10.5281/zenodo.25825932))*
- **Archive SHA-256:** `3bf14c61ab327e05ba317fab0db3897fe31a7ce039ca73cc97f9d217c735073b`

```bash
curl -L -o CoFix_eval_bio_bundle_v2.2.zip \
  "https://zenodo.org/records/25825933/files/CoFix_eval_bio_bundle_v2.2.zip?download=1"
sha256sum CoFix_eval_bio_bundle_v2.2.zip
unzip -n CoFix_eval_bio_bundle_v2.2.zip -d .

# Verify all 10 pretrained checkpoints (10/10 OK)
(cd release && sha256sum -c sha256.txt)
```

### 3. Unit Tests & Quick Inference

```bash
# Run all 26 unit & pipeline regression tests
pytest -q src/tests

# Evaluate 3-seed CoFix on 12-gene 6+6 compositions (--keep_converged returns all ODE-converged roots)
python src/evaluate.py pipeline \
  --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
  --eval_dir work/full/compositions/test_6p6 \
  --refine_steps 15 --keep_converged --out_csv out_6p6.csv

# Zero-shot evaluation on strictly unseen 14-gene SCCs
python src/evaluate.py pipeline \
  --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
  --eval_dir work/large_scc/benchmarks/test_scc14 \
  --refine_steps 15 --out_csv out_scc14.csv
```

### 4. Full Evaluation, Biological Validation & GPU Pareto Frontier

```bash
# To recompute from scratch instead of reusing shipped outputs in logs/: mv logs logs_shipped

# Synthetic pairs, multi-SCC DAGs, unseen SCCs (7..10g), and 84 published GRNs
bash jobs/evaluate.sh ours_full

# Learn-then-Test selective deferral
python jobs/aggregate_results.py --only ltt

# External baselines (Random Newton 16/64s, ODE 32-IC, MLP)
bash jobs/baselines.sh

# Strictly unseen 11–14g SCC benchmarks (2,000 interval-certified circuits)
python jobs/eval_unseen_scc11_14.py --sizes 11 12 13 14 --n_cases 500

# Idle-GPU exact-set Pareto benchmark (16–512 starts, multi-round Newton, Interval Krawczyk)
python jobs/eval_pareto_extended.py

# End-to-end biological validation (4,000 RACIPE circuits, saddle dissection, 2..14g sweep, portraits)
bash jobs/bio_validation.sh
```

### 5. Regenerate All Figures & Preprint PDF

```bash
# Fig. 1 (overview) & Fig. 2 (SCCNet architecture)
(cd paper && python fig1-2_overview_arch.py)

# All Main & Supplementary data figures + machine-readable CSV tables
for s in \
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
  python "$s"
done

# Compile unified 29-page bioRxiv preprint (Main Text + Supplementary Sections S1–S10)
(cd paper/final_paper && tectonic -X compile bioarxiv_template.tex)
```

### 6. Training & Dataset Generation from Scratch (Optional)

```bash
bash jobs/data.sh                                             # Generate synthetic corpora & benchmarks
for s in 0 1 2; do bash jobs/train.sh ours_full "$s"; done    # Train 3-seed CoFix ensemble
for s in 0 1 2; do SEED=$s bash jobs/train_from_scratch.sh; done  # Train 25%-data active ensemble
bash jobs/racipe.sh                                           # Build 4,000 interval-certified RACIPE models
```

---

## Repository Structure

```text
.
├── src/
│   ├── model.py, solver.py                    # SCCNet (10.43M params) & float64 damped log-space Newton
│   ├── topology.py, data.py, generate.py      # WL graph deduplication, caches, InfoBatch, data generation
│   ├── train.py, compositions.py, assemble.py # Training loop, Tarjan condensation, batched modular assembly
│   ├── evaluate.py, baselines.py, analysis.py # Evaluation, numerical baselines, LTT selective deferral
│   ├── real_grn.py                            # 84 published Biodivine & textbook GRN builder/evaluator
│   ├── validation/                            # GPU interval Krawczyk certifier, RACIPE, saddle & portrait analysis
│   ├── homotopy/                              # Julia HomotopyContinuation.jl baseline
│   └── tests/                                 # 26 unit & end-to-end regression tests
├── jobs/                                      # Reproduction scripts (data, training, evaluation, bio, GPU Pareto)
├── paper/                                     # Preprint LaTeX/PDF, standalone figure scripts, figures & CSV results
├── release/                                   # Checkpoint SHA-256 manifest & Zenodo metadata (v2.2.0)
├── LICENSE
├── requirements.txt
└── README.md
```

---

## Citation

```bibtex
@article{verma2026cofix,
  title   = {Learning Fixed Points of Cell-Fate Landscapes by Exact Modular Assembly},
  author  = {Verma, Shourya and Gupta, Prateek and Wang, Mengbo and Grama, Ananth and Ramkrishna, Doraiswami},
  journal = {[TODO: bioRxiv / Journal]},
  year    = {2026},
  doi     = {[TODO: Manuscript DOI]},
  url     = {https://github.com/shouryaverma/CoFix-GRN}
}
```

## License

Released under the [MIT License](LICENSE).
