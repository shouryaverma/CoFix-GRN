# CoFix-GRN: Project Progress & Roadmap

**Repository:** `https://github.com/shouryaverma/CoFix-GRN` (`main`)

## Completed Milestones

1. **Unified Compositional Architecture (`SCCNet`) via Exact Forcing Invariance:**
   - Formulated and proved exact ODE forcing invariance ($P_i' = P_i u_i$) and block-triangular Jacobian stability ($\lambda(\mathbf{J}) = \bigcup_m \lambda(\mathbf{J}_{\mathrm{SCC}_m})$), enabling one unified size-agnostic `SCCNet` (`10.43M` parameters, nominal `N_MAX = 10`, `16` decoder slots) to solve every strongly connected component along the condensation DAG without downstream adapter networks.
   - Verified decisive gains over monolithic `Whole-Network GNN` (collapses at `R = 0` to `0.2%` exact count on `6+6`, `6.4%` on Multi-SCC DAGs, `1.7%` on `SCC 9–10*`, and `0.0%` on `SCC 11*–14*`), `Compositional MLP` (`8.1%` position recall on Unseen Pairs, `0.0%` on `SCC 9–10*` & RACIPE), and `Ours w/o Count Head` (`-5.5 pp` exact count on Unseen Pairs at `R = 0`).
2. **Physics-Residual Power-SBAL & Unbiased InfoBatch (`jobs/gen_active_scc.py`, `data.py`, `train.py`):**
   - Implemented GPU label-free active pool selection (`Power-SBAL` + tractability guard + uniform floor), enriching multistable (`k >= 3`) training samples `1.5×–1.8×` across `n <= 6`, `n <= 8`, and `0.25×` regimes.
   - Implemented unbiased dynamic sample pruning (`InfoBatchSampler` with exact $1/(1-r)$ rescaling), cutting optimizer steps by `20.5%–21.1%` on matched 3-seed fine-tuning runs (`41.2 -> 31.9 min` and `40.2 -> 28.1 min` per seed) and `27.0%` from scratch with minimal accuracy change.
3. **Unseen-SCC Scaling (`n = 7, 8` Trained; `n = 9*, 10*` Strictly Unseen) & Count Calibration:**
   - Built a zero-leakage WL-deduplicated `n = 7..10` topology bank and frozen unseen-SCC benchmark suite (`work/large_scc/`).
   - Scaled unified training to `n <= 8` with a 4-epoch uniform-prior calibration tail, lifting strictly unseen `SCC 9–10*` exact count at `R = 0` from `54.2% -> 82.3%` (`+28.1 pp`, reaching `83.1%` with physics losses).
4. **Worst-Gene ($L_\infty$) & Log-Balanced Relative-ODE Supervision (`train.py`):**
   - Diagnosed max-norm coordinate bottlenecks (`14×–23×` higher median decade error on repressed OFF genes; `81.0%–86.2%` single-gene outlier failures).
   - Added worst-gene coordinate Huber loss (`w_pos_max`) and log-balanced relative ODE residual $r_i = f_i / (P_i' R_i + K_i x_i)$, lifting `R = 0` position recall on identical data by `+6.1 pp` on `6+6`, `+3.4 pp` on Unseen Pairs, `+2.9 pp` on DAGs, and `+6.4 pp` on `SCC 9–10*`.
5. **Damped Log-Space Relative Newton, Exact Eigenvalues & Necessary Brouwer Parity Selection (`model.py`, `assemble.py`, `real_grn.py`):**
   - Implemented batched float64 damped log-space relative Newton ($y = \log x$, monotone backtracking line search), exact analytical Jacobian eigenvalues $\lambda(\mathbf{J})$, and a 5-rung zero-retraining decoding ladder separating linear Newton, log-Newton + exact $\lambda(\mathbf{J})$, keeping all converged roots (`All Conv.`, `99.5%/100.0%` RACIPE precision), and the necessary Brouwer parity check ($\sum \operatorname{sgn}\det(-\mathbf{J}) = +1$).
   - On interval-certified ground truth (`R = 15`), lifted `Ours (Full, 3-seed)` to **`96.3%`** exact count on Train (`94.7%` set exact), **`90.4%`** on Unseen Pairs (`87.8%` set exact, `86.7%` pos recall, `94.8%` stability), **`83.2%`** on `6+6`, **`93.6%`** on Multi-SCC DAGs, **`86.7%`** on `SCC 9–10*` (`62.2%` on `k >= 3`), **`83.2%`** on `9+3*`, **`91.6%`** on 84 Real GRNs (`80.9%` pos recall, `94.6%` stability), and **`47.6%`** exact count / `64.3%` total recall / `83.3%` stable recall across 4,000 RACIPE circuits (`87.0%/92.1%` precision; Krumsiek Match `67.6%/86.0%`; Shin Match `86.7%/96.3%`).
6. **Full 3-Seed From-Scratch `0.25×` Data-Efficiency Ensemble (`seeds 0, 1, 2`):**
   - Trained matched 3-seed `0.25× Active+IB` (`568,490` solved systems, `4.07×` fewer than Corpus A, `87,634` final steps/seed + `30k` scorer steps, `49.9 min/seed`) and matched 3-seed `0.25× Random+IB` (`572,381` systems, `84,461` steps/seed, `67.6 min/seed`) strictly from random initialization.
   - At `R = 15`, `0.25× Active+IB` stays within `0.3–1.5 pp` of full `1.18×` across synthetic suites (`89.8%` Unseen Pairs, `92.1%` DAGs, `86.0%` `SCC 9–10*`, `78.7%` `SCC 11*–14*`) and within `0.8–2.4 pp` on biological suites (`90.8%` 84 Real GRNs, `89.3%` Shin Match), beating matched 3-seed `0.25× Random+IB` on every suite.
   - Packaged all 10 final checkpoints in `release/` with verified `10/10 OK` SHA-256 checksums (`release/sha256.txt`) and `release/zenodo_metadata.json`.
7. **Interval-Certified Krawczyk Ground Truth, 200-Step Baselines, GPU Pareto Frontier & Learn-then-Test (`validation/scripts/validate.py`, `baselines.py`, `tests/`):**
   - Certified all 45 standard synthetic calibration and test suites (`21,800` circuits, recovering `4,062` missed roots across `1,193` circuits and eliminating all `112` multistart-uncertain cases) plus all `4,000` RACIPE circuits via GPU interval branch-and-prune Krawczyk verification (`0` uncertified).
   - Swept 16- and 64-seed `Random Log-Newton DAG` from `15` to `200` Newton steps (`paper/results/step_sweep.csv`), confirming random seeding stalls from missed basins (`<= +3.6 pp` on standard benchmarks, `<= +4.8 pp` on unseen SCCs).
   - Interleaved single-case RTX 4090 Pareto benchmark (`100` cases/shape under matched shared-host load): `Ours (1-seed, R=15)` runs in **`58.2 ms`** on `6+6` (`89%` count), **`118.1 ms`** on 12-gene diamonds (`97%`), and **`127.4 ms`** on 15-gene RACIPE Shin (`42%`), beating 64-seed random DAG Newton on both latency and accuracy while running **`3.1×–9.4×` faster** than full certified `GPU Newton (DAG)` (`202.1 / 365.4 / 1,197.4 ms`).
   - Learn-then-Test selective deferral ($\delta = 0.10$): `R = 15` reduces full `CoFix-GRN` unseen AURC by `-58.0%` (`0.0500 -> 0.0210`) and achieves certified unseen coverage of **`63.7%`** at $\alpha = 0.05$ (`2.0%` risk), **`87.1%`** at $\alpha = 0.10$ (`6.2%` risk), **`97.7%`** at $\alpha = 0.15$ (`8.7%` risk), and **`100.0%`** at $\alpha = 0.20$ (`9.6%` risk).
8. **Mechanistic Biological Validation Suite (`validation/`, `jobs/bio_validation.sh`):**
   - Adapted and upgraded the biological validation pipeline to unified `--ckpts release/ours_full_seed{0,1,2}.pt` and matched-budget 16-seed/SCC `RandomLogNewtonDag`.
   - Dissected all 4,000 interval-certified RACIPE models (`90,834` roots) and `36,460` biological SCC calls at strict `0.1`-decade tolerance: small cores solve near-perfectly (`100.0%` on 9,941 myeloid 3-gene and 5,000 colorectal 2-gene calls, `940/940` switching slices exact; `98.2%` on 2,000 colorectal 3-gene calls), while largest gains appear on unstable saddles (`2.3×` stable / `4.9×` 1-unstable / `6.2×` 2+-unstable on myeloid; `1.2× / 1.7× / 2.9×` on colorectal).
   - Extended the controlled SCC size sweep from `n = 2..10` to **`n = 2..14`** (`7,800` interval-certified random SCC calls, `0` uncertified), confirming invariance to RACIPE parameter shift through `n = 14` (`58.9%–67.0%` training, `62.2%–69.9%` RACIPE recall on `n = 11..14`, `+22 to +38 pp` above 16-seed random across `n = 6..14`).
   - Generated flagship biological dissection figure `fig6_bio_validation.{pdf,png}`, SI diagnostics `figS5_bio_validation_diagnostics.{pdf,png}`, and SI projected phase portraits `figS6_bio_phase_portraits.{pdf,png}`.
9. **Strictly Unseen `SCC 11*–14*` Zero-Shot Extrapolation Benchmark (`jobs/eval_unseen_scc11_14.py`, `jobs/plot_unseen_scc11_14.py`):**
   - Built `2,000` additional interval-certified isolated SCCs (`500` per size for `n = 11*, 12*, 13*, 14*`, `100.0%` certified, `0` uncertified, `715` multistable `k >= 3` circuits, median ODE residual `<= 1.21e-15`; bringing total interval-certified synthetic circuits to `23,800` across 49 suites).
   - Demonstrated zero-shot extrapolation of `SCCNet` (trained solely on `n <= 8`) beyond nominal `N_MAX = 10` without retraining: **`79.0%`** pooled exact count (`82.1%` on `11–12*`, `75.9%` on `13–14*`, `78.7%` for `0.25×` scratch), **`75.7%`** set exact (`75.3%` at `0.1` dec), **`63.9%`** position recall (`63.6%` at `0.1` dec), and **`83.8%`** stability—beating 16-seed random DAG Newton by `+24.2 pp` (`54.8%`, `56.5%` at `R=200`), 64-seed random DAG Newton by `+14.8 pp` (`64.2%`, `66.6%` at `R=200`), and achieving a **`9.3×`** exact-count gain on multistable `k >= 3` circuits (`41.8%` vs `4.5%`).
   - Saved `paper/results/table_scc11_14.csv`, `logs/eval_final/r15_verified/scc11_14_summary.json`, and `paper/figures/figS7_unseen_scc11_14.{pdf,png}`.
10. **Complete PNAS Manuscript, Camera-Ready Figures & Automated Audits (`paper/main.tex` -> `paper/main.pdf`):**
    - Drafted and compiled the complete 29-page PNAS Research Report + SI Appendix (`Sections S1–S6`), including all 6 main figures (`fig1`–`fig6`), 5 graphic tables (`figT1`–`figT2`, `figTS1`–`figTS3`), 7 SI figures (`figS1`–`figS7`), and machine-readable CSV/booktabs results (`paper/results/`).
    - Verified `0` undefined references, `0` overfull hboxes, `29/29` BibTeX keys, strict `life-sci-paper-writer` prose compliance, `26/26` `pytest` tests, and visual page-by-page inspection of `paper/main.pdf`.

---

## Remaining Next Steps

1. **Manuscript Author Metadata:** Fill remaining `[TODO: ...]` fields in `paper/main.tex` (author affiliations, corresponding author e-mail, PNAS author contributions, competing-interests declaration, and acknowledgments).
2. **Zenodo Deposition (Manual / User-Initiated):** Upload the 10 verified checkpoints in `release/` (`sha256sum -c sha256.txt` `10/10 OK`) using `release/zenodo_metadata.json` and insert the minted Zenodo DOI into `paper/main.tex`.
