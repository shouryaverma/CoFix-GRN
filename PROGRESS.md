# Project Progress & Roadmap

## Completed Milestones

1. **Exact Forcing Invariance & Unified Architecture (`RootNet`-Only):**
   - Verified empirically that folding upstream Hill factors into effective production rates ($P_i' = P_i u_i$) eliminates the frozen-backbone ceiling of `ForcedNet`, accelerating single-case inference by `1.18×–1.41×` on GPU (`1.25×–1.56×` on CPU) while outperforming the two-model `Root+Forced` baseline on unseen sizes and multi-SCC DAGs.
   - `ForcedNet` remains intact in `model.py`, `train.py`, `assemble.py`, `baselines.py`, and `release/forced_seed{0,1,2}.pt` strictly for reproducible baseline comparisons.
2. **Physics-Residual Power-SBAL & Unbiased InfoBatch (`generate.py`, `data.py`, `train.py`):**
   - Implemented GPU label-free active pool selection (`Power-SBAL` + tractability guard + uniform floor) enriching multistable (`k ≥ 3`) training samples `1.5×–2.4×` across `n = 2..8`.
   - Implemented unbiased dynamic sample pruning (`InfoBatchSampler` with exact $1/(1-r)$ gradient rescaling and `last.pt` checkpoint state), cutting optimizer steps and GPU wall-clock training time by `20%–29%` with lossless accuracy across all tested regimes.
3. **Unseen-SCC Scaling (`n = 7, 8` Trained; `n = 9*, 10*` Strictly Unseen) & Count Calibration:**
   - Built a zero-leakage WL-deduplicated `n = 7..10` topology bank and frozen unseen-SCC benchmark suite (`work/large_scc/`).
   - Scaled unified training to `n ≤ 8` with a short uniform-prior calibration tail, lifting strictly unseen `SCC 9–10*` count accuracy from `0.551 → 0.854` (`+30.3 pp`) and `9+3*` from `0.517 → 0.718` (`+20.1 pp`).
4. **Worst-Gene ($L_\infty$) & Log-Balanced Relative-ODE Supervision (`train.py`):**
   - Diagnosed coordinate failures (`14×–22×` higher median decade error on repressed OFF genes; `69%–90%` single-gene outlier failures).
   - Added default-OFF `w_pos_max`, `w_phys_rel`, `w_phys_rel_max`, and `aux_loss_warmup_epochs` to `SetCriterion`, recovering `+3.6–6.3 pp` `FP-HD` across `6+6`, `Pairs (n=7,8)`, `SCC 9–10*`, and `9+3*` on identical data.
5. **Zero-Shot Biological Transfer & Operational Guarantees:**
   - Evaluated the 3-seed unified ensemble zero-shot across 84 published Biodivine biological GRNs (`SCC 7–10`: `+6.7 pp` count, `+21.2 pp` `FP-HD`, `+18.1 pp` stability at `R=0`), *Drosophila* gap-gene Models A & B (`Model B: 1.000`; `Model A: 2×` count), and 4,000 certified RACIPE models (`Krumsiek 2011` + `Shin 2025`: `+30.9 pp` pooled stable-attractor recall; `0.948` Shin Matched at `R=15`).
   - Verified Learn-then-Test finite-sample selective deferral (`δ = 0.10`): `-13.3%` unseen AURC and `+4.8 pp` certified unseen coverage at `α = 0.10`.
6. **From-Scratch `0.25×` Data-Efficiency Proof (`seed = 0`):**
   - Trained strictly from random initialization on `568,490` solved systems (`4.07×` fewer than `Corpus A`, `4.31×` fewer than `Corpus A + D`) with `87,659` final optimizer steps (`-27.0%` steps / `-25.7%` GPU time vs. matched Random), outperforming both `1.0×` baselines and matched `0.25×` random control across synthetic, strictly unseen `SCC 9–10*`, 84 real GRNs, and 4,000 RACIPE circuits.
7. **Publication Consolidation, Repo Hygiene & Zenodo Packaging:**
   - Created brand-new PNAS schematic (`paper/schematics.py` → `fig1_method_schematic`) and unified figure/table pipeline (`paper/figures.py` → `fig2`–`fig5`, `figS1`–`figS4`, `table1`–`table2`, `tableS1`–`tableS3`).
   - Packaged all final checkpoints with verified SHA-256 checksums (`release/sha256.txt`) and `release/zenodo_metadata.json`, consolidated `jobs/` and `validation/`, purged `>6 GB` of obsolete artifacts, and verified `pytest tests/` with zero regressions.

---

## Remaining Next Steps

1. **Optional 3-Seed `0.25×` From-Scratch Ensemble (`seeds 1 & 2`):**
   - The `0.25×` active cache (`work/active_025x/cache_active`) and uniform calibration subset (`work/active_025x/round0_uniform`) are retained and ready. Run:
     ```bash
     SEED=1 bash jobs/train_from_scratch.sh
     SEED=2 bash jobs/train_from_scratch.sh
     ```
   - Evaluate the resulting 3-seed `0.25×` ensemble and update `release/sha256.txt` + `release/zenodo_metadata.json` prior to Zenodo upload.
2. **PNAS Manuscript Drafting, GitHub Push & Zenodo Deposit:**
   - Draft the PNAS LaTeX manuscript integrating `paper/figures/fig1`–`fig5`, `figS1`–`figS4`, and `paper/results/table1`–`tableS3`.
   - Review `git status`, push code/figures/tables to GitHub, and upload `release/*` to Zenodo using `release/zenodo_metadata.json`.
   - *(Optional post-review cleanup)* Deprecate legacy `ForcedNet` modules once reviewer ablations are finalized.
