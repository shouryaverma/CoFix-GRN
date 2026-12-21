# CoFix-GRN: Project Progress & Roadmap

**Repository:** `https://github.com/shouryaverma/CoFix-GRN` (`main`)

## Completed Milestones

1. **Unified Compositional Architecture (`SCCNet`) via Exact Forcing Invariance:**
   - Formulated and verified exact ODE forcing invariance ($P_i' = P_i u_i$), enabling a single unified `SCCNet` (`10.43M` parameters, `N_MAX = 10`, `16` DETR slots) to solve every strongly connected component at arbitrary DAG depth without separate downstream adapters.
   - Verified decisive gains over monolithic `Whole-Network GNN` (collapses to `0.004` count exact on `6+6`, `0.064` on Multi-SCC DAGs, `0.022` on `SCC 9–10*`), `Compositional MLP` (`0.084` `FP-HD` on Unseen Pairs, `0.000` on `SCC 7–10*` & RACIPE), and `Ours w/o Count Head` (`-5.3 pp` count exact without the odd-parity count head).
2. **Physics-Residual Power-SBAL & Unbiased InfoBatch (`jobs/gen_active_scc.py`, `data.py`, `train.py`):**
   - Implemented GPU label-free active pool selection (`Power-SBAL` + tractability guard + uniform floor) enriching multistable (`k ≥ 3`) training samples `1.5×–2.4×` across `n = 2..8`.
   - Implemented unbiased dynamic sample pruning (`InfoBatchSampler` with exact $1/(1-r)$ gradient rescaling and `last.pt` checkpoint state), cutting optimizer steps and GPU wall-clock training time by `21%–27%` with lossless accuracy across all tested regimes.
3. **Unseen-SCC Scaling (`n = 7, 8` Trained; `n = 9*, 10*` Strictly Unseen) & Count Calibration:**
   - Built a zero-leakage WL-deduplicated `n = 7..10` topology bank and frozen unseen-SCC benchmark suite (`work/large_scc/`).
   - Scaled unified training to `n ≤ 8` with a short uniform-prior calibration tail, lifting strictly unseen `SCC 9–10*` count accuracy from `0.551 → 0.854` (`+30.3 pp`) and `9+3*` from `0.520 → 0.718` (`+19.8 pp`).
4. **Worst-Gene ($L_\infty$) & Log-Balanced Relative-ODE Supervision (`train.py`):**
   - Diagnosed coordinate failures (`14×–22×` higher median decade error on repressed OFF genes; `69%–90%` single-gene outlier failures).
   - Added default-OFF `w_pos_max`, `w_phys_rel`, `w_phys_rel_max`, and `aux_loss_warmup_epochs` to `SetCriterion`, recovering `+3.3–6.3 pp` `FP-HD` across `6+6`, `Pairs (n=7,8)`, `SCC 9–10*`, and `9+3*` on identical data.
5. **Brouwer-Verified Log-Space Relative Newton & Batched Per-SCC Execution (`model.py`, `assemble.py`, `real_grn.py`):**
   - Replaced linear Newton with damped **log-space relative Newton** ($y = \log x$, row-scaled $f / (|PR| + Kx)$, monotone backtracking line search), exact float64 Jacobian eigenvalue stability $\lambda(J)$, and **Brouwer-Verified slot decoding** (accepting deduplicated ODE-converged roots whenever odd, hyperbolic, and $\sum \operatorname{sgn}\det(-J) = +1$).
   - On identical `Ours (Full, 3-seed)` weights (`R = 15`), lifted `6+6` to **`0.814/0.793/0.899`**, `SCC 9–10*` to **`0.886/0.787/0.908`**, all 84 Real GRNs to **`0.916/0.809/0.946`**, RACIPE 4k Pooled to **`0.476/0.643/0.833`** (`0.870/0.921` precision; Krumsiek Match `0.676/0.652/0.860`; Shin Match `0.867/0.747/0.963`), and Learn-then-Test certified unseen coverage at $\alpha = 0.10$ from `66.8% → 87.6%` (`-58.2%` unseen AURC: `0.0507 → 0.0212`; `96.9%` coverage at $\alpha = 0.15$).
6. **Full 3-Seed From-Scratch `0.25×` Data-Efficiency Ensemble (`seeds 0, 1, 2`):**
   - Trained all 3 random seeds strictly from random initialization on `568,490` solved systems (`0.246×` Corpus A, `4.07×` fewer) with `87,659 / 87,592 / 87,650` optimizer steps (`-27.0%` vs. `120k`, wall-clock `65.4 / 32.2 / 52.1 min`, validation scores within `0.0014`).
   - Packaged all 10 final checkpoints in `release/` (`ours_from_scratch_025x_seed{0,1,2}.pt` added) with verified `10/10 OK` SHA-256 checksums (`release/sha256.txt`) and updated `release/zenodo_metadata.json`.
   - At `R = 0`, the 3-seed `0.25×` ensemble beats `Ours (Uniform 1.0×, n≤6, 3-seed)` across `6+6` (`0.714/0.608/0.729`), `SCC 9–10*` (`0.833/0.585/0.740`), 84 Real GRNs (`0.857/0.682/0.855`), and RACIPE 4k (`0.359/0.471/0.672`), and reaches `0.884/0.869/0.936` on Unseen Pairs, `0.908/0.794/0.943` on 84 Real GRNs, `0.893/0.730/0.978` on RACIPE Shin Match, and `81.3%` certified unseen LTT coverage at $\alpha = 0.10$ under `R = 15`.
7. **Fair External Numerical & ML Baselines + Accuracy-vs-Latency Pareto Frontier (`baselines.py`, `tests/`):**
   - Implemented GPU-batched float64 external baselines reusing identical `solver.make_seeds`, `model.newton_refine_with_resid`, exact `hill_jacobian` eigenvalues, and `0.01`-decade deduplication: `Random Log-Newton (Whole 16-seed, R=15)`, `Random Log-Newton (DAG 16-seed & 64-seed, R=15)`, and adaptive Cox-Matthews ETDRK4 `ODE Time-Integration (32-IC, RACIPE-style)`. Completed `Compositional MLP` and `Whole-Network GNN` across unseen-SCC, DAG, and biological benchmarks.
   - At matched 16-seed budget (`R = 15`), `Ours (Full)` outperforms `Random Log-Newton DAG (16-seed)` by `+39.2 pp` count (`+56.7 pp` on `k ≥ 3`) on `6+6`, `+30.8 pp` count (`15×` on `k ≥ 3`: `0.678` vs. `0.044`) on strictly unseen `SCC 9–10*`, `+26.1 pp` count on 84 Real GRNs, and `6.3×` exact count (`0.476` vs. `0.075`) on 4,000 RACIPE circuits—and also outperforms 4×-budget `Random Log-Newton DAG (64-seed)` across every domain.
   - Classic `ODE Time-Integration (32-IC)` achieves strong stable-attractor recall (`0.788` pooled RACIPE; `0.985` Shin Match) while missing unstable saddles (`0.072` exact count / `0.171` total FP recall).
   - Interleaved idle-RTX-4090 Pareto benchmark (`100` cases/shape): `Ours (1-seed, R=15)` (`18.7 ms` on `6+6`, `34.4 ms` on Diamond DAG, `33.2 ms` on RACIPE Shin) is strictly faster AND far more accurate than both 16-seed and 64-seed `Random Log-Newton DAG` (converging in ~4 Newton steps from learned proposals) and `3.3×–9.7×` faster median (`4.5×–14.9×` faster mean) than full `GPU Newton (DAG)`.
8. **Publication-Ready PNAS Figures, Tables & Verification Suite:**
   - Reorganized Main Figures (`fig2`, `fig3`, `fig5`) around diverse external baselines vs. Ours, consolidated all internal progressions & ablations into `fig4`, `figS1`, and `figS2`, added the 3-benchmark GPU Pareto frontier in `figS3`, and updated all 5 `booktabs` LaTeX/CSV tables (`table1`–`table2`, `tableS1`–`tableS3`).
   - Visually audited all 9 rendered `.png` figures (`fig1`–`fig5`, `figS1`–`figS4`) and verified all 26 `pytest` tests (`tests/test_pipeline.py`, `tests/test_active_infobatch.py`).

---

## Remaining Next Steps

1. **PNAS Manuscript Drafting:** Integrate finalized `paper/figures/fig1`–`fig5`, `figS1`–`figS4`, and `paper/results/table1`–`table2`, `tableS1`–`tableS3` into the PNAS LaTeX manuscript.
2. **Zenodo Deposition (Manual / User-Initiated):** Upload the 10 verified checkpoints in `release/` (`sha256sum -c sha256.txt` `10/10 OK`) using `release/zenodo_metadata.json` when ready for camera-ready archival.
