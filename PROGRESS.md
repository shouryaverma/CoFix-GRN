# CoFix-GRN: Project Progress & Roadmap

**Repository:** `https://github.com/shouryaverma/CoFix-GRN` (`main`)

## Completed Milestones

1. **Unified Compositional Architecture (`SCCNet`) via Exact Forcing Invariance:**
   - Formulated and verified exact ODE forcing invariance ($P_i' = P_i u_i$), enabling a single unified `SCCNet` (`10.43M` parameters, `N_MAX = 10`, `16` DETR slots) to solve every strongly connected component at arbitrary DAG depth without separate downstream adapters.
   - Verified decisive gains over monolithic `Whole-Network GNN` (which collapses to `0.004` count exact on `6+6`), `Compositional MLP` (which loses coordinates without directed message passing: `0.084` `FP-HD` on Unseen Pairs), and `Ours w/o Count Head` (`-5.3 pp` count exact without the odd-parity count head).
2. **Physics-Residual Power-SBAL & Unbiased InfoBatch (`jobs/gen_active_scc.py`, `data.py`, `train.py`):**
   - Implemented GPU label-free active pool selection (`Power-SBAL` + tractability guard + uniform floor) enriching multistable (`k ≥ 3`) training samples `1.5×–2.4×` across `n = 2..8`.
   - Implemented unbiased dynamic sample pruning (`InfoBatchSampler` with exact $1/(1-r)$ gradient rescaling and `last.pt` checkpoint state), cutting optimizer steps and GPU wall-clock training time by `21%–27%` with lossless accuracy across all tested regimes.
3. **Unseen-SCC Scaling (`n = 7, 8` Trained; `n = 9*, 10*` Strictly Unseen) & Count Calibration:**
   - Built a zero-leakage WL-deduplicated `n = 7..10` topology bank and frozen unseen-SCC benchmark suite (`work/large_scc/`).
   - Scaled unified training to `n ≤ 8` with a short uniform-prior calibration tail, lifting strictly unseen `SCC 9–10*` count accuracy from `0.551 → 0.854` (`+30.3 pp`) and `9+3*` from `0.520 → 0.718` (`+19.8 pp`).
4. **Worst-Gene ($L_\infty$) & Log-Balanced Relative-ODE Supervision (`train.py`):**
   - Diagnosed coordinate failures (`14×–22×` higher median decade error on repressed OFF genes; `69%–90%` single-gene outlier failures).
   - Added default-OFF `w_pos_max`, `w_phys_rel`, `w_phys_rel_max`, and `aux_loss_warmup_epochs` to `SetCriterion`, recovering `+3.3–6.3 pp` `FP-HD` across `6+6`, `Pairs (n=7,8)`, `SCC 9–10*`, and `9+3*` on identical data (`seed = 0`).
5. **Zero-Shot Biological Transfer & Pure-ML Selective Deferral (`R = 0`):**
   - Evaluated the 3-seed `Ours (Full)` ensemble zero-shot across 84 published Biodivine biological GRNs (`All 84`: `0.788 → 0.867` count, `0.614 → 0.687` `FP-HD`, `0.775 → 0.856` stability; `SCC 7–10`: `0.501 → 0.717` count, `0.373 → 0.496` `FP-HD`, `0.430 → 0.652` stability; strictly unseen `SCC 9–10*`: `0.407 → 0.768` count), *Drosophila* gap-gene Models A & B (`Model B: 1.000`; `Model A: 0.667`), and 4,000 certified RACIPE models (`Krumsiek 2011` + `Shin 2025`: `0.482 → 0.661` pooled stable-attractor recall; `0.918` Shin Matched).
   - Calibrated Learn-then-Test finite-sample selective deferral ($\delta = 0.10$) at `R = 0`, reducing unseen-pair AURC by `-10.4%` (`0.0566 → 0.0507`) and expanding certified unseen coverage at $\alpha = 0.10$ from `62.7% → 66.8%` (empirical risk `0.061 ≤ 0.10`).
6. **From-Scratch `0.25×` Data-Efficiency Proof (`seed = 0`):**
   - Trained `SCCNet` strictly from random initialization on `568,490` solved systems (`4.07×` fewer than `Corpus A`) with `87,659` final optimizer steps (`-27.0%` steps / `-25.7%` GPU time vs. matched Random), outperforming both `Ours (Uniform 1.0×, n≤6)` and matched `0.25×` random control across synthetic benchmarks, strictly unseen `SCC 9–10*`, 84 real GRNs, and 4,000 RACIPE circuits.
7. **Brouwer-Verified Log-Space Relative Newton & Batched Per-SCC Execution (`model.py`, `assemble.py`, `real_grn.py`, Zero Retraining):**
   - Replaced undamped linear `newton_refine` with damped **log-space relative Newton** ($y = \log x$, row-scaled $f / (|PR| + Kx)$, monotone backtracking line search), paired with exact float64 Jacobian eigenvalue stability $\lambda(J)$ and **Brouwer-Verified slot decoding** (accepting deduplicated ODE-converged roots whenever odd, hyperbolic, and $\sum \operatorname{sgn}\det(-J) = +1$).
   - On identical `Ours (Full, 3-seed)` weights (`R = 15`), lifted `6+6` from `0.690/0.624/0.726` to **`0.814/0.793/0.899`**, strictly unseen `SCC 10*` from `0.854/0.619/0.760` to **`0.888/0.776/0.904`**, all 84 Real GRNs to **`0.916/0.809/0.946`**, RACIPE 4k Pooled to **`0.476/0.643/0.833`** (`0.870/0.921` precision; Krumsiek Match `0.676/0.652/0.860`; Shin Match `0.867/0.747/0.963`), and Learn-then-Test certified unseen coverage at $\alpha = 0.10$ from `66.8%` to **`87.6%`** (`-58.2%` unseen AURC: `0.0507 → 0.0212`; `96.9%` coverage at $\alpha = 0.15$).
   - Added cached `thomas_class` on `SccNode` and batched per-SCC parent-context inference (`walk_dag_batched`, `infer_scc_batch`), cutting single-case idle-GPU 3-seed latency to **`19.1–19.8 ms`** (`3+3`–`6+6`, `2.53×–3.02×` vs. `GPU Newton (DAG)`; 1-seed: **`6.9–7.2 ms`**, `7.0×–8.3×`), **`37.9 ms`** on `12`-gene Diamond DAG (`3.19×` 3-seed / `8.9×` 1-seed), and **`30.5 ms`** (`R = 0`) / **`52.5 ms`** (`R = 15`) on `15`-gene RACIPE Shin, with exact `R = 0` parity.
8. **Unified Codebase, Publication Figures, GitHub Sync & Zenodo Packaging:**
   - Simplified the entire codebase, CLI (`--ckpts`, `--no_brouwer`), tests (`22/22` passing), and job scripts around the single unified `SCCNet` architecture and synced the repository to `https://github.com/shouryaverma/CoFix-GRN` (`main`).
   - Regenerated and visually audited all 9 camera-ready PNAS figures (`paper/schematics.py` → `fig1`; `paper/figures.py` → `fig2`–`fig5`, `figS1`–`figS4`) and 5 `booktabs` LaTeX/CSV tables (`table1`–`table2`, `tableS1`–`tableS3`) with 100% fair Brouwer-Verified `R = 15` comparisons across every model.
   - Packaged all 8 final checkpoints in `release/` with verified SHA-256 checksums (`release/sha256.txt`) and `release/zenodo_metadata.json` (ready for Zenodo deposition).

---

## Remaining Next Steps

1. **Optional 3-Seed `0.25×` From-Scratch Ensemble (`seeds 1 & 2`):**
   - The `0.25×` active cache (`work/active_025x/cache_active`) and uniform calibration subset (`work/active_025x/round0_uniform`) are retained and ready. Run:
     ```bash
     SEED=1 bash jobs/train_from_scratch.sh
     SEED=2 bash jobs/train_from_scratch.sh
     ```
   - Evaluate the resulting 3-seed `0.25×` ensemble and update `release/sha256.txt` + `release/zenodo_metadata.json` prior to Zenodo upload.
2. **PNAS Manuscript Drafting & Zenodo Deposit:**
   - Draft the PNAS LaTeX manuscript integrating `paper/figures/fig1`–`fig5`, `figS1`–`figS4`, and `paper/results/table1`–`tableS3`.
   - Upload `release/*` to Zenodo using `release/zenodo_metadata.json` once any optional additional seeds are finalized.
