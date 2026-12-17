# GNN: compositional prediction of GRN fixed points

Predicts every fixed point of a Hill-type gene regulatory network ODE, with its position and stability, by learning on strongly connected components (SCCs) and composing them along the network's condensation DAG. No numerical solver is called at inference; Newton refinement of the predicted points is optional, and networks whose prediction is uncertain can be handed to the solver with a finite-sample guarantee on the error rate of the rest.

```
dx_i/dt = P_i * prod_{j->i} H_ji(x_j) - K_i x_i,    H = (F r + 1) / (r + 1),    r = (x / T)^n
```

Released model: a three-seed ensemble of root and forced networks, `release/root_seed{0,1,2}.pt` with `release/forced_seed{0,1,2}.pt` (forced network i runs on root network i). The whole-network baseline is `release/whole.pt`. SHA-256 sums: `release/sha256.txt`. In `paper/results/` the ensemble is the method `v2`; seed 0 alone is the earlier single-model release (v1).

## Results

Composition test sets: a root SCC of `a` genes forcing a downstream SCC of `b` genes (`apb`), 500 cases each, SCC topologies from the Corpus A test split only. Training compositions use only 3+3, 2+4 and 4+2; every other set has unseen sizes, up to 12 genes. DAG test sets (below) have three or four SCCs.

R = Newton steps per SCC on the network's predicted points. R=0 is pure ML. Counts come from the count heads at both R. Intervals are paired bootstrap 95% intervals over cases. Per-case outputs: `logs/eval/<run>/<set>_r<R>.csv` (runs `seed0`, `seed1`, `seed2`, `ensemble`, `whole`; `jobs/evaluate.sh`). Every number of the paper, per set and pooled, with intervals: `paper/results/*.csv` (`paper/results.py`).

### Ensemble, pooled

| Pool, R=0 | count | fp_hd | fp_prec | stable_acc | Always 1 |
| --- | --- | --- | --- | --- | --- |
| Training sizes (3p3, 2p4, 4p2; 1500 cases) | 0.842 | 0.835 | 0.853 | 0.867 | 0.538 |
| Unseen sizes (8 sets; 4000 cases) | 0.773 | 0.654 | 0.694 | 0.762 | 0.476 |
| test_6p6 (12 genes) | 0.708 | 0.479 | 0.542 | 0.629 | 0.400 |

At R=15: unseen sizes count 0.772, fp_hd 0.731, fp_prec 0.773, stable_acc 0.790; training sizes count 0.849, fp_hd 0.859.

Ensemble minus seed 0 at unseen sizes, R=0: count +0.016 [0.007, 0.024], fp_hd +0.012 [0.005, 0.020], stable_acc +0.015 [0.009, 0.021]; at R=15 count +0.011 [0.003, 0.020]. Training sizes within noise (count +0.004 [-0.008, 0.016]). Source: `logs/eval/bootstrap_ensemble_seed0.txt`.

### Training seeds

| Pool, R=0 | count (mean ± sd, seeds 0, 1, 2) | fp_hd | stable_acc |
| --- | --- | --- | --- |
| Training sizes | 0.835 ± 0.004 | 0.826 ± 0.001 | 0.860 ± 0.001 |
| Unseen sizes | 0.764 ± 0.006 | 0.644 ± 0.004 | 0.750 ± 0.002 |

Seed 0 is the lowest of the three at unseen sizes (count 0.757); the ensemble exceeds the seed mean there by 0.009 [0.004, 0.015] count (`paper/results/paired.csv`, comparison `v2-members`).

### Whole-network baseline

The root-network architecture with 32 slots, trained on whole networks of up to 6 genes (Corpus A and Corpus W, 1.01M composed 6-gene networks, equal shares of every batch) with the same number of training samples as the root plus the forced network (46.1M), evaluated with the same pure-ML decoding and no decomposition.

| Pool / set, R=0 | Whole-network | Ensemble |
| --- | --- | --- |
| Training sizes, count | 0.787 | 0.842 |
| Unseen sizes, count | 0.403 | 0.773 |
| 4p5 / 5p5 / 6p6, count | 0.060 / 0.016 / 0.004 | 0.780 / 0.740 / 0.708 |
| Unseen sizes, fp_hd | 0.425 | 0.654 |
| Unseen sizes, fp_prec | 0.148 | 0.694 |
| Unseen sizes, stable_acc | 0.376 | 0.762 |

The whole-network model over-counts as networks grow: on test_6p6 it predicts 21.3 fixed points on average against 3.69 true, over-counts 99% of cases, never predicts a single fixed point, and its precision is 0.051. At unseen sizes it is below always predicting one fixed point (0.403 against 0.476). Ensemble minus whole at unseen sizes: count +0.370 [0.355, 0.385] (`paper/results/paired.csv`, comparison `v2-whole`).

### DAGs of three and four SCCs

The ensemble on six sets of 500 networks, every SCC of 3 or 4 genes (sizes the forced network trained on), shapes never seen in training; fan-in and diamond force one SCC from two parents. 97.4-99.4% of test cases certified.

| Set | Genes | Shape | Always 1 | count R=0 | count R=15 | fp_hd R=0 | fp_hd R=15 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dag_fanout333 | 9 | A->B, A->C | 0.458 | 0.830 [0.796, 0.862] | 0.836 | 0.819 | 0.854 |
| dag_chain333 | 9 | A->B->C | 0.406 | 0.770 [0.732, 0.806] | 0.778 | 0.815 | 0.849 |
| dag_fanin333 | 9 | A->C, B->C | 0.410 | 0.770 [0.732, 0.806] | 0.780 | 0.777 | 0.803 |
| dag_chain3333 | 12 | A->B->C->D | 0.336 | 0.728 [0.688, 0.766] | 0.732 | 0.770 | 0.825 |
| dag_diamond3333 | 12 | A->B, A->C, B->D, C->D | 0.390 | 0.704 [0.662, 0.744] | 0.718 | 0.661 | 0.728 |
| dag_chain444 | 12 | A->B->C | 0.364 | 0.652 [0.610, 0.694] | 0.658 | 0.557 | 0.628 |
| all six | | | 0.394 | 0.742 [0.726, 0.757] | 0.750 | 0.720 | 0.770 |

Fan-out against the 3-SCC chain (same genes, same SCC count) isolates the cost of a predicted forced SCC forcing another: 0.830 against 0.770. Two-parent forcing (fan-in) scores like the chain. Newton steps on parent points mostly recover positions (fp_hd) on deep chains, not counts. stable_acc over all six: 0.797 at R=0, 0.813 at R=15 (`paper/results/dag.csv`).

### Ablations and baselines

`baselines.py` (`jobs/baselines.sh`), ensemble, R=0, outputs in `logs/eval/<run>/`. Unseen sizes are the 8 two-SCC sets; DAG is the six sets above.

| Method minus variant (positive favours the method) | count, unseen | count, DAG | fp_hd, unseen | fp_hd, DAG |
| --- | --- | --- | --- | --- |
| `root_only`: frozen RootNet on the rescaled SCC, no ForcedNet | -0.002 [-0.007, 0.003] | -0.000 | -0.013 | -0.009 |
| `decode_all`: argmax over all counts, not only odd ones | 0.000 | 0.000 | 0.000 | 0.000 |
| `decode_threshold`: slots above 0.5, no count head | +0.054 | +0.043 | +0.018 | +0.017 |

| Method | count, unseen | count, DAG |
| --- | --- | --- |
| Ensemble | 0.773 | 0.742 |
| MLP on the flattened SCC (fp_hd 0.084 / 0.104) | 0.583 | 0.506 |
| Topology prior | 0.469 | 0.392 |
| Newton, 8 / 32 seeds, whole network, no corner seeds | 0.358 / 0.494 | - |
| Newton, 8 / 32 seeds, per SCC along the DAG, no corner seeds | 0.422 / 0.606 | - |

The generalisation comes from the composition: ForcedNet adds nothing measurable over the frozen RootNet on a rescaled SCC.

### Risk-controlled deferral to the solver

The pipeline's count is accepted on networks whose confidence is at least a threshold; the rest go to the solver. The threshold guarantees P(error rate among accepted > alpha) <= 0.1, calibrated per network size on separate calibration sets.

| Pool, R=0, ensemble | alpha 0.05: accepted / error among accepted | alpha 0.10: accepted / error among accepted |
| --- | --- | --- |
| Training sizes | 63.7% / 3.5% | 73.2% / 5.0% |
| Unseen sizes | 45.8% / 1.1% | 62.0% / 5.7% |

The test error among accepted networks is at or below alpha on every test set. AURC (area under the risk-coverage curve; equal to the error rate for an uninformative confidence): 0.0239 on 3p3 (error 0.136) and 0.1012 on 6p6 (error 0.292). Calibration sets: 99.6-100% certified. Per set and run: `logs/eval/select.txt`, `paper/results/selective.csv`.

### Homotopy continuation

The steady-state equations are polynomial after clearing denominators (integer Hill coefficients), so HomotopyContinuation.jl can in principle find every root. Polyhedral start system, conservative tracking, one thread per network, 100 networks per set; path cap 1e6 at 6 genes, 1e5 above. Unsolved networks: projected time = mixed volume x median ms per path of the solved ones (4.0-6.3 ms).

| Set | Genes | Median paths | Largest | Solved | Median time per network | Failed paths | hc count / fp_hd (solved) | ensemble count / fp_hd (same cases) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3p3 | 6 | 2.2e4 | 1.2e5 | 100/100 | 104 s measured | 19% | 0.730 / 0.757 | 0.840 / 0.903 |
| 4p4 | 8 | 9.2e5 | 3.3e7 | 16/100 | 1.5 h projected | 34% | 0.813 / 0.929 | 0.875 / 0.857 |
| 5p5 | 10 | 3.4e6 | 7.2e9 | 14/100 | 4.8 h projected | 13% | 0.786 / 0.833 | 0.929 / 0.889 |
| 6p6 | 12 | 4.5e7 | 1.9e11 | 3/100 | 3.5 days projected | 9% | 0.667 / 0.857 | 1.000 / 1.000 |

No path diverged; failures are step-limit and polyhedral start failures, and loosening the imaginary-part tolerance to 1e-3 recovers no further labelled point. Above 6 genes the solved networks are the ones with the fewest paths, so only the 3p3 row compares accuracy fairly. Largest projected times: 2.2 days at 8 genes, 400 days at 10, 38 years at 12. Per case: `logs/homotopy/summary.{csv,txt}`.

### Speed against the numerical solver

`analysis.py timing` (`jobs/timing.sh`) on an idle machine, outputs `logs/timing/timing.{csv,txt}`, every network solved on its own. 12 genes (6p6), 100 networks:

| Method | GPU ms | count | fp_hd | CPU ms (one thread) | count |
| --- | --- | --- | --- | --- | --- |
| one model, R=0 | 9.5 | 0.76 | 0.60 | 18.9 | 0.76 |
| one model, R=15 | 16.5 | 0.77 | 0.69 | - | - |
| ensemble, R=0 | 25.4 | 0.76 | 0.59 | - | - |
| Newton, 8 / 32 seeds | 11.2 / 12.6 | 0.43 / 0.57 | - | - | - |
| Newton, 128 seeds | 14.0 | 0.74 | 0.72 | 25.2 | 0.69 |
| label solver, whole network | 28.9 | 0.95 | 0.99 | - | - |
| label solver, per SCC | 56.0 | 0.97 | - | 39.0 | 0.96 |
| whole-network GNN | 4.0 | 0.00 | - | - | - |

There is no speed advantage over a tuned multistart at matched accuracy. The speed claim holds against homotopy continuation only.

### Published networks (zero-shot)

`real_grn.py`: 84 published networks (78 from the Biodivine Boolean Models, 6 textbook circuits) as Hill networks, parameters from the Corpus A switch-phase prior, 50 draws each. Ground truth: `solve_union` per SCC, one-gene SCCs exact. Ensemble, R=0, no retraining.

| Largest SCC | count | Always 1 | count, >= 3 points | fp_hd | stable_acc |
| --- | --- | --- | --- | --- | --- |
| all | 0.837 | 0.529 | 0.704 | 0.562 | 0.785 |
| 2-6 genes (trained) | 0.925 | 0.583 | 0.834 | 0.865 | 0.934 |
| 7-10 genes (untrained) | 0.650 | 0.415 | 0.508 | 0.284 | 0.471 |

- Better than always one fixed point in 70 of 84 networks.
- Boolean steady states matched by a stable fixed point: 0.43 (ensemble), 0.42 (ground truth). Products of Hill factors are not the published Boolean functions, so this comparison is qualitative.
- Scope: of 284 parsed models with feedback, the largest SCC has 2-6 genes in 21.5%, 7-10 in 11.3% and more than 20 in about 48%.
- Ground-truth check: whole-network and per-SCC solves agree on 254 of 257 certified draws.

### Published networks with their logic (`validation/`)

Krumsiek 2011, the 2013 T-cell model and the 2015 and 2025 lymphopoiesis models: 28 conditions give 12 distinct networks of 7-15 genes with SCC depth 2. The rules reproduce the published states (2013: 9 of 9; 2015: 11 of 12) and SQUAD basin sizes within 0.17 percentage points. Zero-shot scores are pending. See `validation/README.md`.

### Single networks on their validation splits (seed 0)

| Network | count_exact | Always 1 |
| --- | --- | --- |
| Root network (root SCCs, Corpus A) | 0.867 | 0.640 |
| Forced network (forced SCCs, Corpus D branches) | 0.950 | 0.768 |

### Known limits

- High-count cases are under-counted. Root-network count accuracy is 0.957 at k=1, 0.813 at k=3, 0.470 at k=5 and 0.200 at k=7 (test split). The network overfits these rare cases (k=7: 0.34 on train), so more high-count training data is the remaining lever.
- Errors accumulate along chains of forced SCCs: at R=0 the forcing of an SCC is computed from its parent's predicted positions (dag_chain444 fp_hd 0.557).
- The labels are Brouwer-certified, not complete. Homotopy continuation found fixed points absent from the labels in 4 of 100 6-gene test cases (9 points, residual about 1e-15, 0.5-1.45 decades from every label; even numbers per case, consistent with missed pairs of opposite index, which the certificate cannot detect). Every count accuracy above is measured against these labels.
- Synthetic networks with sampled parameters. The gap gene benchmark (`compositions.py gap_gene`, `evaluate.py gap_gene`) has 3 cases per model and supports no quantitative claim.
- Hill coefficients are integers 1 to 5 and SCC sizes in Corpus A are 2 to 6. One-gene SCCs (genes outside every feedback loop) are in neither the training nor the test data; `real_grn.py` solves them exactly.
- On published networks, accuracy falls with the largest SCC: count 0.925 at 2-6 genes, 0.650 at 7-10.
- Exchangeable genes receive identical states. On an exactly symmetric toggle switch every slot lies on the diagonal and Newton refinement converges to the saddle.
- End-to-end fine-tuning of both networks on compositions gave no gain (validation 0.839 before, 0.843 at best) and was removed.

Earlier numbers (the October runs v2 to v10 in `PROGRESS.md`) came from an evaluation with solver fallback, global Newton restarts and no one-to-one matching. They are not comparable with the tables above and are unrelated to the current release.

## Method

```
GRN -> Tarjan SCC decomposition (assemble.decompose_grn) -> condensation DAG, topological order
  root SCC     -> RootNet (model.py): slot positions, existence, stability, count
  forced SCC   -> ForcedNet (model.py): the same outputs under the forcing u = prod H(x_parent) of its
                  parents' fixed points; it sees P * u and the invariant box of P * u
  assemble.py  -> walk_dag: one call per (SCC, consistent parent context); assemble_global_fps: global
                  fixed points = consistent paths through the branches (a sum over branches, not a
                  product); global stability from the block-triangular Jacobian
  Ensemble     -> every SCC call runs the three members; slots matched to member 0 and averaged
  analysis.py select -> accept the count when the network's confidence clears a calibrated threshold,
                  otherwise defer the network to the solver
```

- Fixed points are predicted as a set: learned decoder slots, Hungarian-matched to the labels (`train.SetCriterion`).
- Count heads predict odd counts only (`model.decode_slots`): hyperbolic fixed points in the invariant box have Brouwer index sum 1.
- RootNet: node and pair encoders, 6 edge-conditioned message-passing layers, 1 attention layer, a 4-layer slot decoder with 16 slots, d_model 256, count loss reaching the backbone (10.43M parameters).
- ForcedNet: the frozen RootNet as backbone, plus port messages from up to 8 forced genes (strongest |log u| first, `phi_psi`), their set aggregation (`a_eta`), a conditioning GNN with FiLM at the port genes that also reads the backbone's own fixed-point portrait of the SCC (`u_omega`), and a forcing count head over 0 to 32 (u statistics, Thomas class). Slots are decoded by the backbone's decoder and heads. A forced checkpoint is stored without its backbone.
- Consistent parent contexts (`assemble.walk_dag`): every branch node carries its ancestor assignment; a downstream SCC is called only for parent choices that agree on every shared ancestor (a diamond's two middle SCCs must come from the same root fixed point), so `confidence` and `n_calls` count only real calls.
- Each SCC call keeps exactly its count head's k slots, filled in existence order with refined points distinct within 0.01 decades (a duplicate is kept only when fewer than k are distinct; `assemble.infer_scc`).
- `assemble.solve_dag`: the same DAG walk with the label solver on each SCC (float64 parameters), the decomposed solver baseline of `analysis.py timing`.
- Labels come from a batched float64 Newton solver (`solver.py`) with corner and random seeds, repeated rounds and a Brouwer certificate. Samples whose index sum is not 1 are excluded from the count loss, and their unmatched slots are penalised only when they duplicate a label or have a large ODE residual.
- Ensemble merge (`assemble.merge_outputs`): count and stability from the log of the members' mean probabilities; each member's slots are matched one-to-one to member 0's (Hungarian on encoded position and existence) and their existence logits and positions averaged. A single member is returned unchanged, so one checkpoint is an ensemble of one.
- Confidence of a network: the product, over every SCC call, of the probability of the decoded count among odd counts. The global count is right when every call is right.
- Threshold (`analysis.py select`): Learn then Test over the fixed grid 0.95, 0.90, ..., 0.00; each threshold tests H0: P(count wrong | accepted) > alpha with the exact binomial p-value at level delta / 20 (Bonferroni, delta 0.1); the lowest rejected threshold is kept, none rejected defers everything. Calibration sets `cal_<shape>` are generated like the test sets (Corpus A test split, other seeds), so calibration and test networks are exchangeable at every size.

## Repository layout

```
model.py           RootNet, ForcedNet; Hill ODE (right-hand side, residual, Jacobian, Newton refinement);
                   target encodings; release checkpoint loading; odd-count slot decoding
data.py            root corpus (Corpus A, Corpus W) and forced corpus (Corpus D) caches and datasets;
                   composition dataset format
train.py           set-prediction loss, metrics, training and evaluation of both networks
assemble.py        SCC decomposition, consistent-context DAG walk, assembly, ensembles and count
                   confidence, solve_dag, branch labels of composed networks
solver.py          batched float64 fixed-point solver, Brouwer certificate, independent verification
topology.py        signed strongly connected topologies of Corpus A, Thomas classes, canonical keys
generate.py        Corpus A (root), its audit (audit), Corpus D (forced)
compositions.py    composition test and calibration sets (pair, dag), Corpus W (whole_corpus), gap gene
                   networks (gap_gene)
evaluate.py        scores against composition labels: pipeline (one model or an ensemble), whole,
                   gap_gene, homotopy
analysis.py        bootstrap intervals, selective count (Learn then Test), timing against the solver
baselines.py       baselines and ablations on the composition sets
real_grn.py        published GRNs, zero-shot: build (parse, draw, solve) and evaluate; the real_grn/
                   folder (gap gene scripts) takes precedence on `import real_grn`
validation/        published logic networks: scripts/network.py, scripts/validate.py
homotopy/          solve_hc.jl, the homotopy-continuation baseline (Julia project)
jobs/data.sh       every dataset
jobs/train.sh      root and forced networks of one seed, or the whole-network baseline
jobs/evaluate.sh   every evaluation, the selective count and the bootstrap intervals
jobs/baselines.sh  baselines and ablations
jobs/homotopy.sh   homotopy continuation: mixed volumes or solve, sharded, then scores
jobs/timing.sh     homotopy solve, then analysis.py timing (idle machine)
paper/results.py   every number of the paper, from logs/eval, logs/homotopy and logs/timing, into
                   paper/results/
paper/figures.py   result figures fig3-fig7, figS1 (183 mm, PDF + PNG) into paper/figures/
paper/schematics.py   method figures fig1_overview, fig2_architecture
tests/             pytest suite (13 tests)
release/           root_seed{0,1,2}.pt, forced_seed{0,1,2}.pt, whole.pt, sha256.txt
tools/             Julia 1.10.13, its depot and temporary files
```

| Path | Contents |
| --- | --- |
| `work/full/corpusA` | Corpus A: `topologies.npz`, 591 shards, `cache` (preset `corpus_a`, seed 0) |
| `work/full/corpusD` | Corpus D: `shards`, `cache` |
| `work/full/corpusW` | Corpus W: 507 shards, `cache` |
| `work/full/compositions` | `test_*`, `cal_*`, `test_dag_*`, `cal_dag_*`, each with a `.done` marker |
| `work/full/real_grn` | gap gene networks |
| `work/real/sources/bbm`, `work/real/networks` | Biodivine Boolean Models; the published Hill networks with labels |
| `work/validation/cases` | accepted parameter sets of the logic networks |
| `logs/real` | published-network evaluation |
| `logs/validation` | checks, protocols and scores of the logic networks |
| `work/homotopy` | homotopy-continuation results per case |
| `work/large`, `work/large_s1`, `work/large_s2`, `work/whole` | the training runs the release files were converted from (`best.pt`, `config.json`, `log.csv`) |
| `logs/eval` | per-case evaluation outputs, `select.txt`, bootstrap intervals |
| `logs/homotopy`, `logs/timing` | homotopy scores; timing |
| `logs/data`, `logs/full` | data generation logs (`logs/full`: the original Corpus A and Corpus D runs) |

Release checkpoints are `{"cfg", "weights", "epoch", "best"}` with EMA weights; `model.load_root_net` and `model.load_forced_net` read them.

## Setup

One GPU workstation. Tested with Python 3.10.19, torch 2.10.0+cu128, numpy 1.26.4, scipy 1.14.1, pytest 9.0.2 (conda env `pseudo`), on an RTX 4090 with 32 CPUs. matplotlib is needed for `paper/`; scipy >= 1.9 and mpbn for `validation/`.

```bash
conda activate pseudo
cd GNN-main
export PYTHONPATH=$PWD
pytest -q tests/
```

The homotopy-continuation baseline needs Julia 1.10 (long-term support) with HomotopyContinuation.jl and NPZ.jl, installed inside the repository so that nothing is written to the home directory or `/tmp`:

```bash
mkdir -p tools/tmp logs/homotopy homotopy
export TMPDIR=$PWD/tools/tmp JULIA_DEPOT_PATH=$PWD/tools/julia_depot
wget -q -O tools/julia-1.10.13-linux-x86_64.tar.gz \
    https://julialang-s3.julialang.org/bin/linux/x64/1.10/julia-1.10.13-linux-x86_64.tar.gz
tar -xzf tools/julia-1.10.13-linux-x86_64.tar.gz -C tools && rm tools/julia-1.10.13-linux-x86_64.tar.gz
tools/julia-1.10.13/bin/julia --project=homotopy -e 'using Pkg; Pkg.add(["HomotopyContinuation", "NPZ"]); Pkg.precompile()' \
    > logs/homotopy/install.log 2>&1
```

## Running

Every job resumes when rerun: finished stages have `.done` markers or finished output files, training resumes from `last.pt`, generators skip finished shards. Never edit a job script while it runs: bash reads the script as it goes. Timing runs need an otherwise idle GPU and CPU. To check for running jobs of this repository: `pgrep -af "GNN-main/jobs"`.

```bash
mkdir -p logs/data logs/train logs/eval logs/homotopy logs/timing
nohup bash jobs/data.sh > logs/data/data.out 2>&1 &              # every dataset; JOBS CPU workers (default nproc / 2)
nohup bash jobs/train.sh 0 > logs/train/seed0.out 2>&1 &         # root and forced network, seed 0 (also 1, 2)
nohup bash jobs/train.sh whole > logs/train/whole.out 2>&1 &     # whole-network baseline
nohup bash jobs/evaluate.sh > logs/eval/evaluate.out 2>&1 &      # release/ into logs/eval
RELEASE=work/release OUT=logs/eval_retrained nohup bash jobs/evaluate.sh > logs/eval_retrained.out 2>&1 &
nohup bash jobs/homotopy.sh mv > logs/homotopy/mv.out 2>&1 &     # mixed volumes only
nohup bash jobs/timing.sh > logs/timing/timing.out 2>&1 &        # homotopy solve, then analysis.py timing
```

- `jobs/data.sh`: Corpus A on the GPU, then on the CPU, one thread per task: Corpus D (6 jobs, seeds 500-505), the SCC-pair test and calibration sets (seeds 3101+i, 4101+i), the DAG test and calibration sets (seeds 5101+i, 5201+i), the gap gene networks, Corpus W (500 train, 5 val, 2 test shards of 2000 cases); then the Corpus D and Corpus W caches.
- `jobs/train.sh` trains into `work/train/<name>/` and copies `best.pt` to `RELEASE` (default `work/release/`) as `root_seed<S>.pt`, `forced_seed<S>.pt` or `whole.pt`; `release/` is never written. Budgets: root 60 x 2000 x 256, forced 60 x 2000 x 128, whole 90 x 2000 x 256.
- `jobs/evaluate.sh` runs `seed0`, `seed1`, `seed2`, `ensemble` and `whole` in parallel on the GPU, writes `OUT/<run>/<set>_r<R>.{csv,json,log}` (default `OUT=logs/eval`) and skips finished files, then writes `select.txt` and the bootstrap intervals of the ensemble against `seed0` and against `whole`.
- Rough times on the workstation: Corpus A 40 min; Corpus D 20 min; Corpus W (16 CPU processes) 2 h 10 min; calibration sets under 3.5 h; DAG sets under 30 min; root and forced network of one seed about 4 h each; whole-network baseline 90 epochs in about 70 min; `jobs/evaluate.sh` 1 h 34 min.

Single steps:

```bash
python generate.py root --preset corpus_a --out_dir work/full/corpusA --device cuda --workers 12
python train.py --net root --mode cache --corpus_dir work/full/corpusA --cache_dir work/full/corpusA/cache
python train.py --net root --mode train --cache_dir work/full/corpusA/cache --out_dir work/train/root_seed0
python train.py --net forced --mode eval --root_ckpt release/root_seed0.pt --ckpt release/forced_seed0.pt \
    --cache_dir work/full/corpusD/cache --out_dir logs/train --eval_split val
python compositions.py pair --corpus_cache work/full/corpusA/cache --out_dir work/full/compositions/test_4p5 \
    --split test --na 4 --nb 5 --n_cases 500 --n_cross 2 --seed 3101
python evaluate.py pipeline --root release/root_seed0.pt release/root_seed1.pt release/root_seed2.pt \
    --forced release/forced_seed0.pt release/forced_seed1.pt release/forced_seed2.pt \
    --eval_dir work/full/compositions/test_6p6 --refine_steps 0 --out_csv logs/eval/ensemble/test_6p6_r0.csv
python evaluate.py whole --ckpt release/whole.pt --eval_dir work/full/compositions/test_6p6 \
    --refine_steps 0 --out_csv logs/eval/whole/test_6p6_r0.csv
python analysis.py bootstrap --log_root logs/eval --final ensemble --reference seed0 \
    --out logs/eval/bootstrap_ensemble_seed0.txt
python analysis.py select --log_root logs/eval --runs seed0 seed1 seed2 ensemble --alphas 0.05 0.1 \
    --delta 0.1 --out logs/eval/select
```

Published networks:

```bash
git clone --depth 1 https://github.com/sybila/biodivine-boolean-models work/real/sources/bbm
python real_grn.py build --sources work/real/sources/bbm --out_dir work/real/networks --draws 50 --workers 16
python real_grn.py evaluate --data_dir work/real/networks \
    --root release/root_seed{0,1,2}.pt --forced release/forced_seed{0,1,2}.pt \
    --refine_steps 0 --out_dir logs/real/ensemble_r0
```

## Evaluation

- Pipeline settings: pure ML. Each SCC call keeps exactly its count head's k slots; no solver fallback, no global Newton steps, no restarts.
- `count_exact`: predicted count equals the ground-truth count.
- `fp_hd`: one-to-one matching of predicted and true points within 0.5 decades in every gene (log10 L-infinity distance, minimum-cost assignment maximising the pairs within tolerance); matched points / true points (recall). `fp_prec` (`paper/results.py`): matched points / predicted points.
- `fp_hd_random`: as many random seeds as the pipeline predicted, given the same R Newton steps on the full system. At R=0 it is near 0, so fp_hd itself measures the network.
- `stable_acc`: paired stable or not-stable agreement over max(n_true, n_pred). Predictions are listed in DAG order, each SCC's points by existence rank; exact distance ties in the matching (common when two predictions share a parent state) are broken in that order.
- `confidence`, `n_calls` (per-case CSV): the product over the network's SCC calls of the probability of the decoded count, and the number of calls.
- Ground truth: the full system solved with `solver.LABEL_CONFIG` (up to 10 rounds, 200 Newton steps, up to 256 corner seeds, confirmation round); `n_cert` marks Brouwer-certified cases.
- Whole-network baseline: the whole network is one SCC through `assemble.infer_scc` (`evaluate.predict_whole`), so decoding, refinement and stability are the pipeline's root-SCC path.
- Homotopy continuation: polyhedral start system, torus roots, conservative tracking, one thread per network; positive real roots (imaginary part below 1e-6 relative) are the fixed points; a network whose path count exceeds the cap is unsolved and its time is projected as paths x measured ms per path.
- `analysis.py timing`: the pipeline methods are timed over decomposition, SCC calls and assembly; `solver_dag` is `assemble.solve_dag` with the label solver configuration.

## Paper figures

```bash
python paper/results.py        # paper/results/*.csv: main, paired, seeds, per_k, count_bias,
                               # count_distribution, confusion, selective, aurc, risk_coverage,
                               # homotopy_cases, homotopy_compare, timing, dag, real, real_pooled,
                               # real_scope, ablation
python paper/figures.py        # result figures fig3-fig10, figS1, figS2 into paper/figures/
python paper/schematics.py     # paper/figures/fig1_overview, fig2_architecture
```

`paper/results.py` reads `logs/eval/<run>/` (`v2` = `ensemble`), `logs/homotopy/summary.csv`, `work/homotopy/` and `logs/timing/timing.csv`. Figures are 183 mm wide (double column), sans-serif 5.5-7 pt, with embedded TrueType fonts. Colours follow the entity in every figure (ensemble cobalt, whole-network vermilion); reference lines (always one fixed point, homotopy continuation, Newton solver) are neutral inks with their own markers.

## Contributing

Work on a branch from `main`. A change replaces the release when the paired bootstrap interval of its pooled unseen-size `count_exact` minus the ensemble's is above zero, with no drop in pooled `fp_hd` or `stable_acc`. Train with `jobs/train.sh` (into `work/release/`), evaluate with `RELEASE=work/release OUT=logs/eval_<name> bash jobs/evaluate.sh`, link the release ensemble into that root with `ln -s ../eval/ensemble logs/eval_<name>/release`, and compare with `python analysis.py bootstrap --log_root logs/eval_<name> --final ensemble --reference release --out logs/eval_<name>/bootstrap_release.txt`.