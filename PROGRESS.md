# GNN compositional GRN fixed points — progress log

**Goal:** predict every fixed point of a Hill-type GRN ODE, with position and stability, by learning on SCCs and composing along the condensation DAG, and show that this generalises to networks larger than any seen in training.
**Status (2026-12-16):** training closed; synthetic-set, timing, published-network and ablation results final. Final model = the three-seed ensemble in `release/` (`v2` in `paper/results`). Open: scores on the published logic networks (`validation/`, running) and the paper.
**Evaluation protocol (all current numbers):** `evaluate.py pipeline` through `jobs/evaluate.sh`, forced frame, each SCC keeps exactly its count head's k slots, no solver fallback, no global Newton steps, one-to-one matching within 0.5 decades in every gene. R = Newton steps per SCC; R=0 is pure ML. Intervals: paired bootstrap 95% over cases.
**Test sets:** 11 two-SCC compositions `apb` (500 cases each, Corpus A test-split topologies; training compositions 3+3, 2+4, 4+2 only) and 6 DAG sets of three or four SCCs (500 cases each).

---

## Current results (ensemble, R=0)

| Pool | count_exact | fp_hd | stable_acc | Always 1 | Whole-network GNN count |
| --- | --- | --- | --- | --- | --- |
| Training sizes (1500 cases) | 0.842 | 0.835 | 0.867 | 0.538 | 0.787 |
| Unseen sizes, 7-12 genes (4000 cases) | 0.773 | 0.654 | 0.762 | 0.476 | 0.403 |
| 6+6 (12 genes) | 0.708 | 0.479 | 0.629 | 0.400 | 0.004 |
| DAG sets, 3-4 SCCs (3000 cases) | 0.742 [0.726, 0.757] | 0.720 | 0.797 | 0.394 | |

- Seeds: count sd at most 0.006; the ensemble exceeds the seed mean by 0.009 [0.004, 0.015] at unseen sizes; ensemble minus seed 0 at unseen sizes +0.016 [0.007, 0.024].
- Risk-controlled deferral (Learn then Test, delta 0.1): alpha 0.10 answers 73.2% (training sizes, 5.0% error) and 62.0% (unseen, 5.7% error); alpha 0.05 answers 63.7% / 45.8% (3.5% / 1.1% error). Test error at or below alpha on all 11 sets.
- Homotopy continuation (polyhedral, conservative, one thread): solved 100/16/14/3 of 100 at 6/8/10/12 genes; median 104 s at 6 genes, projected 1.5 h / 4.8 h / 3.5 days at 8/10/12. On 3+3: hc count 0.730, fp_hd 0.757; the ensemble on the same cases 0.840, 0.903.
- Speed, idle machine, 12 genes: one model 9.5 ms on the GPU (count 0.76), 128-seed Newton 14.0 ms (0.74), label solver 28.9 ms (0.95). No speed claim against a tuned multistart; the speed claim holds against homotopy only.
- Published networks (84, zero-shot): count 0.837 against 0.529 for always 1; 0.925 when the largest SCC has 2-6 genes, 0.650 at 7-10.
- Ablations: the frozen RootNet on the rescaled SCC matches ForcedNet (count -0.002, fp_hd -0.013, unseen sizes); without the count head count drops 0.054; MLP count 0.583, fp_hd 0.084.
- Labels: Brouwer-certified but incomplete; homotopy found real fixed points missing from the labels in 4 of 100 6-gene cases.
- Full tables: `README.md`, `paper/results/*.csv`.

---

## Log (newest first)

### 2026-12-16: published logic networks

- `validation/scripts/network.py` (structure, check, protocols) and `validate.py` (build, score) replace the report scripts.
- `check` passed: Boolean states 9 of 9 (2013) and 11 of 12 (2015, pro-B differs in Bcl2), SQUAD basins within 0.17 percentage points, both 2015 protocols end in the published state.
- `build`: thresholds put H = sqrt(F) at each gene's on/off level; ground truth solved in GPU batches that halve when memory runs out; non-threshold rules replaced by the largest-margin surrogate with the same Boolean fixed points. Four networks (2013 N0; 2015 N0, N-BM, N-BCR) had no accepted parameter set before the surrogate change; rerun in progress.

### 2026-12-04 to 2026-12-15: published networks, ablations, timing, paper

- `real_grn.py`: 84 published networks, 50 draws each, `logs/real/ensemble_r{0,15}`.
- `baselines.py`, `jobs/baselines.sh`: root_only, MLP, decode_all, decode_threshold, topology prior, small-budget Newton.
- Timing rerun on an idle machine (`logs/timing/timing.{csv,txt}`).
- `paper/figures.py` and `paper/schematics.py` rewritten (fig1-fig10, figS1, figS2); full draft written in Nature Machine Intelligence layout.

### 2026-12-01 to 2026-12-03: repository consolidation

- 22 Python files and 10 job scripts consolidated into `model.py`, `data.py`, `train.py`, `assemble.py`, `solver.py`, `evaluate.py`, `analysis.py`, `compositions.py`, `generate.py`, `topology.py` and `jobs/{data,train,evaluate,homotopy,timing}.sh`. Layer I is now `RootNet`, Layer III `ForcedNet`. Subcommands replace the old scripts: `generate.py root|audit|forced`, `compositions.py pair|dag|whole_corpus|gap_gene`, `evaluate.py pipeline|whole|gap_gene|homotopy`, `analysis.py bootstrap|select|timing`, `train.py --net root|forced --mode cache|train|eval`. Removed: Layer II (Corpus B), end-to-end fine-tuning, the polish mode, the smoke profile, the `train_*` and `val_3p3` composition sets.
- Release files `release/root_seed{0,1,2}.pt`, `release/forced_seed{0,1,2}.pt`, `release/whole.pt` converted from `work/large`, `work/large_s1`, `work/large_s2`, `work/whole` (release format `{"cfg", "weights", "epoch", "best"}`, forced networks without their backbone; SHA-256 in `release/sha256.txt`). Checks: 390 training, data and evaluation outputs bit-identical to the old code; `generate.py` and `topology.py` reproduce Corpus A's topologies and the start of Corpus D shard 0; 13 tests pass.
- `jobs/evaluate.sh` (1 h 34 min, five runs in parallel): against the old per-case logs, every column of all 180 files matched except `stable_acc`, which differed in 273 rows of 100 files. Cause: the old `assemble_global_fps` listed a forced SCC's candidates in the order of a Python set of object ids, which decides how the one-to-one matching breaks exact distance ties; the new code lists them in call and existence order. Rerunning the reference code reproduces the new values, so the old logs predated a code change. Pooled `stable_acc` values are unchanged at three decimals; `paper/results.py` now reads `logs/eval`, and `paper/results` and the figures were regenerated (only `stable_acc` rows changed).
- Deleted: `release/v1`, `release/v2`, every `last.pt`, the smoke profile, the old per-case logs (`logs/select`, `logs/dag_eval`, `logs/large*`, `logs/whole`), the fine-tuning composition sets and diagnostics, 2.4 GB in all.

### 2026-11-30 to 2026-12-01: DAG generalisation, timing, paper

- DAG test and calibration sets: chain 3-3-3, chain 4-4-4, chain 3-3-3-3, fan-out, fan-in, diamond; 500 + 500 cases each; 97.4-99.8% certified; under 30 min on CPU.
- The ensemble on them at R=0 and R=15: 1 h 25 min.

| Set | Genes | Always 1 | count R=0 | count R=15 | fp_hd R=0 | fp_hd R=15 |
| --- | --- | --- | --- | --- | --- | --- |
| fan-out 3->{3,3} | 9 | 0.458 | 0.830 | 0.836 | 0.819 | 0.854 |
| chain 3-3-3 | 9 | 0.406 | 0.770 | 0.778 | 0.815 | 0.849 |
| fan-in {3,3}->3 | 9 | 0.410 | 0.770 | 0.780 | 0.777 | 0.803 |
| chain 3-3-3-3 | 12 | 0.336 | 0.728 | 0.732 | 0.770 | 0.825 |
| diamond | 12 | 0.390 | 0.704 | 0.718 | 0.661 | 0.728 |
| chain 4-4-4 | 12 | 0.364 | 0.652 | 0.658 | 0.557 | 0.628 |

- Findings: errors accumulate when a predicted forced SCC forces another (fan-out 0.830 vs chain 0.770, same genes and SCC count); two-parent forcing, never trained, scores like the chain; Newton steps on parent points recover positions, not counts.
- Timing run (seed 0, ensemble, whole, five solver methods incl. `solver_dag`, GPU and one CPU thread, 100 cases of 3p3/4p4/5p5/6p6) ran while other jobs used the GPU; results in the summary above.
- Profile (20 cases 6p6): about 50 ms per case; CPU time is the forward pass, GPU time is about 10 small host-to-device copies per SCC call. Batching all forcing contexts of one SCC into one forward pass is the fix; not done.
- Paper: `paper/results.py`, `paper/figures.py`, `paper/schematics.py` rewritten; figures and schematics restyled (Nature 183 mm). Draft paper (Nature Machine Intelligence) and a supervisor summary written.

### 2026-11-29: assembly fix, solver baseline, homotopy final

- `assemble.py`: forced SCCs are now called only for consistent parent contexts (parents sharing an ancestor must agree on its fixed point). Before, a diamond's sink was also run on impossible parent combinations: predictions were unaffected (the assembly intersected children correctly), but `confidence`, `n_calls` and time included the impossible calls. Two-SCC results bit-identical.
- `assemble.solve_dag`: the label solver per SCC along the DAG (float64 parameters), the decomposed solver baseline.
- Timing: pipeline timed over decomposition, SCC calls and assembly only; new method `solver_dag`; fp_prec and speed-up against both solvers in the summary.
- Homotopy final run finished (`logs/homotopy/summary.txt`). Failed paths 19% / 34% / 13% / 9%, none diverged; conservative tracking recovered fewer 3+3 labels (75.7%) than the earlier default-tracking probe (81.7%).

### Before 2026-11-28: rebuild, releases, baselines

- Re-audit of the v2-v10 era (below) found the old canonical evaluation was not pure ML, old metrics overstated results, the old "3+3 honest OOD" set was contaminated, old Corpus D labels were wrong, fine-tuning used a product count instead of a sum, and the flat v6 validation loss was a bug. Everything was rebuilt from data generation up.
- Seed 0 (root network d_model 256, 6 message-passing layers, 1 attention layer, 4 decoder layers, 16 slots, 10.43M parameters) was the single-model release v1. End-to-end fine-tuning gave no gain (validation 0.839 to at best 0.843) and was dropped.
- Whole-network baseline: root-network architecture with 32 slots, 90 epochs on Corpus A + Corpus W (1.01M composed 6-gene networks), 46.1M samples (same budget as root + forced network). Collapses at unseen sizes by over-counting (6+6: 21.3 predicted vs 3.69 true).
- Seeds 1 and 2; the ensemble replaced seed 0 under the README rule (unseen count interval above zero).
- Selective count: fixed-grid Learn then Test with Bonferroni (a fixed-sequence version from the most confident case never rejects); calibration sets `cal_<shape>`.
- Homotopy baseline set up (Julia 1.10 + HomotopyContinuation.jl in `tools/`); mixed volumes grow about tenfold per two genes.
- Label audit: homotopy roots absent from the labels in 4 of 100 3+3 cases, all certified, even numbers per case.
- Conformal count sets were rejected: a sum over branches gives no distribution over global counts.

---

## Superseded: v2-v10 end-to-end fine-tuning (October 2026)

Not comparable with anything above and unrelated to the current release. These runs fine-tuned both networks together on composed networks and were evaluated on `composition_eval_v5` with an evaluation that used solver fallback, global Newton restarts and no one-to-one matching, mostly at refine_steps=15. The best reported numbers (v8: count 0.914, v10: count 0.892 / fp_hd 0.935 / stable_acc 0.903 on v5) came from that evaluation; v5 was biased and the "3+3 honest OOD" set was contaminated. The gap gene results of that period (count 1.000 on 3 + 3 cases with v10) rest on 6 cases and the same evaluation.

What carried over:
- The forced network must see the forced frame (P * u and its invariant box); the raw frame dropped count by 24.6 points.
- Count heads are sensitive to shifts of the existence logits; unfreezing the backbone with cross-entropy on the composed count degraded counts in every run.
- Each SCC is run separately; mixed-size batching of SCCs had failed silently.

---

## Open items

1. Logic networks: read the `build` and `score` output; add the scores to `README.md` and the paper with the sampling settings per network (`meta.json`) and the changed surrogate rows (`logs/validation/structure.csv`).
2. Paper: finish the LaTeX draft "Composing Non-Linear Dynamics on Graphs" (abstract, architecture, loss, results, discussion) from the Nature Machine Intelligence draft. Venue to be fixed; an earlier plan was ICML 2027 (abstract 2027-01-14, paper 2027-01-22).
3. Fig. 2e: confirm that the toggle switch with P = (1, 0.75) reaches both stable points.
4. Homotopy median path counts at 8/10/12 genes differ between `README.md` (9.2e5, 3.4e6, 4.5e7) and the paper draft (9.7e5, 3.6e6, 4.7e7); take them from `paper/results`.
5. Selective count on the DAG sets (their calibration sets are evaluated in `logs/eval/ensemble/cal_dag_*`); `analysis.py select` covers only the SCC-pair shapes.
6. Homotopy sensitivity: 10 test_3p3 cases with `TrackerOptions(max_steps)` 10x higher; labelled points recovered and time.
7. Batch all forcing contexts of one SCC into one forward pass (GPU latency).
8. Data and code release.