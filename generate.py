"""Training corpora: Corpus A for the root network and Corpus D for the forced network.

    python generate.py root --preset corpus_a --out_dir work/full/corpusA --device cuda --workers 12
    python generate.py audit --preset corpus_a --out_dir work/full/corpusA --device cuda
    python generate.py forced --corpus_cache work/full/corpusA/cache --out_dir work/full/corpusD \
        --split train --na 3 --nb 3 --n_cases 10000 --shard_size 1000 --shard_offset 0 --seed 500 --no_cuda

root: every sample is an independent parameter draw on a topology of topology.py, with its complete
fixed-point set from solver.solve_draws. Draw phases
  0 broad     independent log-uniform parameters
  1 switch    high cooperativity, strong fold-changes, thresholds inside the expression range of the
              regulating gene, so the regulation is used
  2 boundary  one parameter of a phase-1 draw is scanned, a change of the fixed-point count is
              bracketed by bisection, and samples are emitted on either side at 1% to 50% of the scan
              half-width; every emitted sample is then solved from scratch with the full budget
Output: <out_dir>/topologies.npz and <out_dir>/shards/shard_XXXX.npz (train.py --net root --mode cache).
audit: re-solves cached samples with four times the seeds and reports how many fixed points the
production budget missed (the index sum cannot see a missed saddle-node pair).

forced: SCC_A -> SCC_B compositions drawn and solved as in compositions.py pair; the branches come
from assemble.extract_case_labels: the root branch, then one branch of SCC_B for every distinct SCC_A
fixed point, each with the fixed points, stability, characteristic polynomials, residuals and index
sum of its own block. Uncertified cases and cases with invalid labels are skipped and counted. Shards
go to <out_dir>/shards/corpus_c_shard_XXXX.npz (train.py --net forced --mode cache); several jobs
write into one directory with distinct --shard_offset values.
"""
import argparse
import math
import multiprocessing as mp
import os
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

# One thread per worker process (numpy's eigenvalue routine would otherwise start one per core in
# every worker); set before numpy and torch are imported, inherited by spawned workers.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import torch

import topology
from assemble import decompose_grn, extract_case_labels, thomas_class
from compositions import (SPLIT_CODES, compose, draw_cross_edges, draw_pair, edge_params, scc_params, solve_case,
                          split_samples)
from data import N_MAX, load_sample, open_root_cache
from model import (decode_charpoly, decode_position, decode_slots, graph_rate_scale, hill_residual, load_forced_net,
                   load_root_net)
from solver import SolverConfig, corner_count, solve_draws, summarize_solution, verify_batch

# ---------------------------------------------------------------------------
# 1. Corpus A configuration
# ---------------------------------------------------------------------------
PRESETS = {
    # topos: quota for n = 4 .. 10 (n = 2, 3 are enumerated); draws, seeds: n = 2 .. 10
    "quick": dict(topos=[12, 12, 8, 8, 8, 8, 8], draws=[16] * 9, seeds=[48] * 9, n_max=10),
    "corpus_a": dict(topos=[10000, 15000, 12000, 0, 0, 0, 0], draws=[240, 200, 160, 60, 50, 0, 0, 0, 0],
                     seeds=[96, 128, 160, 192, 224, 224, 224, 224, 224], n_max=6),
}
PHASE_FRACS = (0.30, 0.50, 0.20)
HILL_WEIGHTS = {0: [0.10, 0.20, 0.30, 0.25, 0.15],      # probability of n_Hill = 1 .. 5
                1: [0.00, 0.10, 0.30, 0.35, 0.25]}
GRID_POINTS = 8                                           # scan points per boundary search
BISECT_STEPS = 4
MIN_BOUNDARY_DISTANCE = 0.01                              # emitted samples lie this far (fraction of the
MAX_BOUNDARY_DISTANCE = 0.5                               # scan half-width) to this far from the boundary
PROBE_SEEDS = 24                                          # random seeds per probe solve (12 in its one round)
PROBE_CORNERS = 16
KIND_LIMITS = (math.log(5.0), math.log(6.0), math.log(8.0))   # scan half-width: edge F, edge T, gene P


@dataclass
class GenConfig:
    preset: str = "quick"
    out_dir: str = "corpusA"
    seed: int = 0
    workers: int = 8
    threads: int = 1                  # torch threads per worker
    device: str = "cpu"
    graphs_per_shard: int = 64
    elements_per_batch: int = 0       # draws x seeds x n^2 solved together; 0 = automatic by device
    rounds: int = 5
    newton_steps: int = 60
    eps_box: float = 0.05
    verify: bool = True               # independent checks on the first batch of every shard
    audit_samples: int = 2000


def phase_counts(total):
    n0 = int(round(PHASE_FRACS[0] * total))
    n1 = int(round(PHASE_FRACS[1] * total))
    return n0, n1, max(total - n0 - n1, 0)


def elements_budget(cfg):
    """Elements of one [B, K, N, N] tensor per solve (a solve holds about fifteen in float64)."""
    if cfg.elements_per_batch > 0:
        return cfg.elements_per_batch
    return 12_000_000 if cfg.device.startswith("cuda") else 600_000


def batch_size(n, scfg, elements):
    k = max(scfg.seeds[n - 2] // 2, 8) + corner_count(n, scfg.max_corners)
    return int(np.clip(elements // (n * n * k), 8, 8192))


def probe_config(scfg):
    """Cheap settings for locating boundaries: one round, few random seeds, few corners."""
    return replace(scfg, seeds=(PROBE_SEEDS,) * len(scfg.seeds), rounds=1, confirm=False, max_corners=PROBE_CORNERS)


# ---------------------------------------------------------------------------
# 2. Parameter samplers and boundary-guided continuation
# ---------------------------------------------------------------------------
def quantize(par):
    """Round through float32, the cache's precision, so the stored parameters are the solved ones."""
    for k in ("P", "K", "T", "F"):
        par[k] = par[k].astype(np.float32).astype(np.float64)
    return par


def sample_params(phase, adj, rng):
    """Parameters of B draws on adj [B, N, N]. P in [0.01, 100], K in [0.01, 10]; activation F > 1,
    repression F < 1. Phase 0: T log-uniform in [0.1, 10]. Phases 1, 2: T within 10^0.8 of the
    geometric middle (P / K) sqrt(prod F_in) of the regulating gene's expression range."""
    B, N, _ = adj.shape
    edge, act = adj != 0, adj > 0

    def logu(lo, hi, shape):
        return np.exp(rng.uniform(math.log(lo), math.log(hi), shape))

    P = logu(0.01, 100.0, (B, N))
    Kd = logu(0.01, 10.0, (B, N))
    f_act, f_rep = ((2.0, 100.0), (0.01, 0.5)) if phase == 0 else ((10.0, 100.0), (0.01, 0.2))
    F = np.where(edge, np.where(act, logu(*f_act, (B, N, N)), logu(*f_rep, (B, N, N))), 1.0)
    nh = rng.choice(5, size=(B, N, N), p=HILL_WEIGHTS[min(phase, 1)]) + 1.0
    nh = np.where(edge, nh, 1.0)
    if phase == 0:
        T = logu(0.1, 10.0, (B, N, N))
    else:
        T = (P / Kd * np.sqrt(F.prod(axis=1)))[:, :, None] * 10.0 ** rng.uniform(-0.8, 0.8, (B, N, N))
    T = np.where(edge, np.clip(T, 1e-3, 1e9), 1.0)
    return quantize({"P": P, "K": Kd, "adj": adj, "T": T, "nh": nh, "F": F})


def apply_multiplier(par, kind, src, tgt, node, mult):
    """Copy of par with one parameter per row scaled by mult: kind 0 the fold-change of (src, tgt),
    kept on its side of 1; kind 1 the threshold of that edge; kind 2 the production rate of node."""
    out = {k: v.copy() for k, v in par.items()}
    r = np.arange(mult.shape[0])
    m0, m1, m2 = kind == 0, kind == 1, kind == 2
    if m0.any():
        F = out["F"][r[m0], src[m0], tgt[m0]]
        scaled = F * mult[m0]
        out["F"][r[m0], src[m0], tgt[m0]] = np.where(F > 1.0, np.maximum(scaled, 1.05), np.minimum(scaled, 0.95))
    if m1.any():
        out["T"][r[m1], src[m1], tgt[m1]] *= mult[m1]
    if m2.any():
        out["P"][r[m2], node[m2]] *= mult[m2]
    return quantize(out)


def locate_boundaries(base, warm, n, probe, gen, device, rng):
    """Two samples per located change of the fixed-point count of each base draw, or None. Probe
    solves are warm-started from the base draw's fixed points (warm: list of [c, N])."""
    Bb = base["P"].shape[0]
    kind = rng.integers(0, 3, Bb)
    flat = (rng.random(base["adj"].shape) * (base["adj"] != 0)).reshape(Bb, -1).argmax(axis=1)
    src, tgt, node = flat // n, flat % n, rng.integers(0, n, Bb)
    limit = np.array(KIND_LIMITS)[kind]
    grid = np.linspace(-1.0, 1.0, GRID_POINTS)
    rep = np.repeat(np.arange(Bb), GRID_POINTS)
    scan = apply_multiplier({k: v[rep] for k, v in base.items()}, kind[rep], src[rep], tgt[rep],
                            node[rep], np.exp(limit[rep] * np.tile(grid, Bb)))
    res = solve_draws(scan, probe, n, gen, device, warm=[warm[i] for i in rep])
    count = res["counts"].reshape(Bb, GRID_POINTS)
    good = res["cons"].reshape(Bb, GRID_POINTS)
    change = good[:, :-1] & good[:, 1:] & (count[:, :-1] != count[:, 1:])
    sel = np.nonzero(change.any(axis=1))[0]
    if sel.size == 0:
        return None
    j = (rng.random(change.shape) * change).argmax(axis=1)[sel]
    lo, hi = grid[j], grid[j + 1]
    c_lo = count[sel, j]
    pb = {k: v[sel] for k, v in base.items()}
    kk, ss, tt, nn, ll = kind[sel], src[sel], tgt[sel], node[sel], limit[sel]
    warm_sel = [warm[i] for i in sel]
    for _ in range(BISECT_STEPS):
        mid = 0.5 * (lo + hi)
        rm = solve_draws(apply_multiplier(pb, kk, ss, tt, nn, np.exp(ll * mid)), probe, n, gen, device, warm=warm_sel)
        same = rm["cons"] & (rm["counts"] == c_lo)
        lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
    # Samples at log-uniform distances on random sides: pairs at the bracket ends would have nearly
    # identical inputs and different counts, a label no model can predict.
    mid = 0.5 * (lo + hi)
    idx = np.concatenate([np.arange(sel.size), np.arange(sel.size)])
    dist = np.exp(rng.uniform(math.log(MIN_BOUNDARY_DISTANCE), math.log(MAX_BOUNDARY_DISTANCE), idx.size))
    t = np.clip(mid[idx] + rng.choice([-1.0, 1.0], size=idx.size) * dist, -1.5, 1.5)
    par = apply_multiplier({k: v[idx] for k, v in pb.items()}, kk[idx], ss[idx], tt[idx], nn[idx], np.exp(ll[idx] * t))
    return par, np.concatenate([sel, sel])


# ---------------------------------------------------------------------------
# 3. Corpus A shards and generation
# ---------------------------------------------------------------------------
class RootShard:
    """Solved batches in the layout data.build_root_cache merges; the fixed points and edge
    parameters of a sample are contiguous and reached through start pointers."""

    def __init__(self, topo, graph_ids):
        self.topo = topo
        self.ids = np.asarray(graph_ids, dtype=np.int64)
        self.local = {int(g): i for i, g in enumerate(self.ids)}
        self.parts = {}

    def _put(self, key, value):
        self.parts.setdefault(key, []).append(value)

    def add(self, n, g_b, phase, par, res):
        B = len(g_b)
        mask = par["adj"] != 0

        def pad(a, rows):
            out = np.full((rows, N_MAX), np.nan, dtype=np.float32)
            out[:, :n] = a
            return out

        self._put("s_graph", np.array([self.local[int(g)] for g in g_b], dtype=np.int64))
        self._put("s_P", pad(par["P"], B))
        self._put("s_K", pad(par["K"], B))
        self._put("s_xmax", pad(res["xmax"], B))
        self._put("s_n_fp", res["counts"].astype(np.int32))
        self._put("s_cons", res["cons"].astype(bool))
        self._put("s_bsum", res["bsum"].astype(np.float32))
        self._put("s_phase", np.full(B, phase, dtype=np.uint8))
        self._put("ep_len", mask.sum(axis=(1, 2)).astype(np.int64))
        self._put("ep_T", par["T"][mask].astype(np.float32))
        self._put("ep_nh", par["nh"][mask].astype(np.uint8))
        self._put("ep_F", par["F"][mask].astype(np.float32))
        M = res["state"].shape[0]
        self._put("fp_state", pad(res["state"], M))
        self._put("fp_charpoly", pad(res["charpoly"], M))
        self._put("fp_stab", res["stab"].astype(np.uint8))
        self._put("fp_bidx", res["bidx"].astype(np.int8))
        self._put("fp_hopf", res["hopf"].astype(np.float32))
        self._put("fp_zeroeig", res["zeroeig"].astype(np.float32))
        self._put("fp_res", res["resid"].astype(np.float32))

    def finalize(self):
        t, ids = self.topo, self.ids
        cat = {k: np.concatenate(v, axis=0) for k, v in self.parts.items()}
        ptr = t["t_edge_ptr"]
        n_e = (ptr[ids + 1] - ptr[ids]).astype(np.int64)

        def starts(lengths):
            return np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)

        def take(key):
            return np.concatenate([t[key][ptr[g]:ptr[g + 1]] for g in ids])

        out = {
            "g_n": t["t_n"][ids], "g_n_edges": n_e.astype(np.uint8), "g_tc": t["t_tc"][ids],
            "g_pos_fb": t["t_pos"][ids], "g_neg_fb": t["t_neg"][ids], "g_dt": t["t_dt"][ids],
            "g_split": t["t_split"][ids], "g_edge_ptr": starts(n_e),
            "e_src": take("t_src"), "e_tgt": take("t_tgt"), "e_sgn": take("t_sgn"),
            "s_ep_ptr": starts(cat.pop("ep_len")), "s_fp_ptr": starts(cat["s_n_fp"]),
        }
        out.update(cat)
        out["_sizes"] = np.array([ids.size, out["e_src"].shape[0], out["s_graph"].shape[0],
                                  out["ep_T"].shape[0], out["fp_state"].shape[0]], dtype=np.int64)
        return out


def run_boundary_phase(shard, n, per_graph, n_graphs, pool, scfg, probe, bsz, probe_bsz, gen, device, rng):
    """Phase 2 on phase-1 bases, half of them multistable when such draws exist. pool entries are
    (graphs, params, roots per draw, counts, certified flags)."""
    g_pool = np.concatenate([e[0] for e in pool])
    par_pool = {k: np.concatenate([e[1][k] for e in pool]) for k in pool[0][1]}
    roots_pool = [r for e in pool for r in e[2]]
    multi = np.nonzero(np.concatenate([e[4] & (e[3] >= 3) for e in pool]))[0]
    target = n_graphs * per_graph
    cap = max(1, probe_bsz // GRID_POINTS)           # each base becomes GRID_POINTS probe draws
    per_base, n_bases = 0.8, 0
    got_par, got_g, n_got = [], [], 0
    for _ in range(30):
        if n_got >= target:
            break
        bases = int(np.clip(math.ceil(1.25 * (target - n_got) / per_base), 4, cap))
        n_bases += bases
        n_multi = bases // 2 if multi.size else 0
        pick = np.concatenate([rng.choice(multi, n_multi) if n_multi else np.zeros(0, dtype=np.int64),
                               rng.integers(0, g_pool.shape[0], bases - n_multi)])
        out = locate_boundaries({k: v[pick] for k, v in par_pool.items()}, [roots_pool[i] for i in pick],
                                n, probe, gen, device, rng)
        if out is not None:
            par_e, src_idx = out
            got_par.append(par_e)
            got_g.append(g_pool[pick][src_idx])
            n_got += src_idx.shape[0]
        per_base = max(n_got / n_bases, 0.05)
    if n_got == 0:
        return
    par_e = {k: np.concatenate([p[k] for p in got_par])[:target] for k in got_par[0]}
    g_e = np.concatenate(got_g)[:target]
    for s in range(0, g_e.shape[0], bsz):
        par = {k: v[s:s + bsz] for k, v in par_e.items()}
        shard.add(n, g_e[s:s + bsz], 2, par, solve_draws(par, scfg, n, gen, device))


def run_shard(shard_id, graph_ids, topo, cfg):
    preset = PRESETS[cfg.preset]
    rng = np.random.default_rng([cfg.seed, shard_id])
    device = torch.device(cfg.device)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(rng.integers(0, 2 ** 62)))
    scfg = SolverConfig(seeds=tuple(preset["seeds"]), rounds=cfg.rounds, newton_steps=cfg.newton_steps,
                        eps_box=cfg.eps_box)
    probe = probe_config(scfg)
    elements = elements_budget(cfg)
    shard = RootShard(topo, graph_ids)
    ns = topo["t_n"][graph_ids].astype(np.int64)
    checked = False
    clock = np.zeros((N_MAX + 1, 3))        # seconds by (n, phase)
    for n in range(topology.N_MIN, N_MAX + 1):
        gn = graph_ids[ns == n]
        if gn.size == 0:
            continue
        adj_g = topology.dense_adjacency(topo, gn, n)
        bsz = batch_size(n, scfg, elements)
        counts = phase_counts(preset["draws"][n - 2])
        pool = []
        for phase in (0, 1):
            if counts[phase] == 0:
                continue
            g_rep = np.repeat(gn, counts[phase])
            a_rep = np.repeat(adj_g, counts[phase], axis=0)
            for s in range(0, g_rep.shape[0], bsz):
                t0 = time.time()
                par = sample_params(phase, a_rep[s:s + bsz], rng)
                res = solve_draws(par, scfg, n, gen, device)
                if cfg.verify and not checked:
                    verify_batch(par, res, scfg, device)
                    st = summarize_solution(res)
                    print(f"  shard {shard_id} verified on n={n}: mean_fp {st['mean_fp']:.2f} max_fp {st['max_fp']} "
                          f"certified {100 * st['certified']:.1f}% multistable {100 * st['multistable']:.1f}% "
                          f"seeds converged {100 * st['seed_ok']:.1f}%", flush=True)
                    checked = True
                shard.add(n, g_rep[s:s + bsz], phase, par, res)
                if phase == 1:
                    pool.append((g_rep[s:s + bsz], par, np.split(res["state"], np.cumsum(res["counts"])[:-1]),
                                 res["counts"], res["cons"]))
                clock[n, phase] += time.time() - t0
        if counts[2] > 0 and pool:
            t0 = time.time()
            run_boundary_phase(shard, n, counts[2], gn.size, pool, scfg, probe, bsz, batch_size(n, probe, elements),
                               gen, device, rng)
            clock[n, 2] += time.time() - t0
    return shard.finalize(), clock


_TOPO = None
_CFG = None


def _init_worker(topo_path, cfg_dict, threads):
    global _TOPO, _CFG
    torch.set_num_threads(threads)
    _TOPO = topology.load_topologies(topo_path)
    _CFG = GenConfig(**cfg_dict)


def _work(job):
    shard_id, ids, path = job
    t0 = time.time()
    arrays, clock = run_shard(shard_id, ids, _TOPO, _CFG)
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    sizes = arrays["_sizes"]
    return shard_id, int(sizes[2]), int(sizes[4]), float(arrays["s_cons"].mean()), time.time() - t0, clock


def print_clock(clock_total):
    print("core-seconds by n:  broad    switch  boundary   (all workers summed)")
    for n in range(topology.N_MIN, N_MAX + 1):
        if clock_total[n].sum() > 0:
            print(f"  n={n:2d}: {clock_total[n, 0]:9.0f} {clock_total[n, 1]:9.0f} {clock_total[n, 2]:9.0f}")
    print(f"  total: {clock_total.sum():9.0f} core-seconds", flush=True)


def run_root(cfg):
    preset = PRESETS[cfg.preset]
    shard_dir = os.path.join(cfg.out_dir, "shards")
    os.makedirs(shard_dir, exist_ok=True)
    topo_path = os.path.join(cfg.out_dir, "topologies.npz")
    if not os.path.exists(topo_path):
        topology.build_and_save(preset["topos"], cfg.seed, topo_path, n_max=preset["n_max"])
    topo = topology.load_topologies(topo_path)
    n_graphs = int(topo["t_n"].shape[0])
    order = np.random.default_rng(cfg.seed).permutation(n_graphs)
    chunks = [np.sort(order[i:i + cfg.graphs_per_shard]) for i in range(0, n_graphs, cfg.graphs_per_shard)]
    jobs = [(i, ids, os.path.join(shard_dir, f"shard_{i:04d}.npz")) for i, ids in enumerate(chunks)
            if not os.path.exists(os.path.join(shard_dir, f"shard_{i:04d}.npz"))]
    print(f"{n_graphs} graphs, {len(chunks)} shards, {len(jobs)} to generate "
          f"({len(chunks) - len(jobs)} already present), device {cfg.device}", flush=True)
    t_start, done, n_samples = time.time(), 0, 0
    clock_total = np.zeros((N_MAX + 1, 3))

    def report(r):
        nonlocal done, n_samples
        done += 1
        n_samples += r[1]
        clock_total[:] += r[5]
        rate = (time.time() - t_start) / done
        print(f"shard {r[0]:4d}: {r[1]:7d} samples, {r[2]:8d} fixed points, certified {100 * r[3]:5.1f}%, "
              f"{r[4]:6.1f}s | {done}/{len(jobs)} done, eta {rate * (len(jobs) - done) / 60:6.1f} min", flush=True)
        if done % 20 == 0:
            print_clock(clock_total)

    if cfg.workers <= 1:
        _init_worker(topo_path, asdict(cfg), cfg.threads)
        for job in jobs:
            report(_work(job))
    else:
        with mp.get_context("spawn").Pool(cfg.workers, initializer=_init_worker,
                                          initargs=(topo_path, asdict(cfg), cfg.threads)) as pool:
            for r in pool.imap_unordered(_work, jobs):
                report(r)
    print(f"generated {n_samples} samples in {(time.time() - t_start) / 60:.1f} min", flush=True)
    print_clock(clock_total)


def run_audit(cfg):
    """Cached samples re-solved with four times the production seeds and up to three rounds."""
    preset = PRESETS[cfg.preset]
    device = torch.device(cfg.device)
    a = open_root_cache(os.path.join(cfg.out_dir, "cache"))
    n_fp = np.asarray(a["s_n_fp"])
    g_n = np.asarray(a["g_n"])[np.asarray(a["s_graph"])]
    rng = np.random.default_rng(cfg.seed + 1)
    cand = np.nonzero(n_fp >= 1)[0]
    pick = rng.choice(cand, size=min(cfg.audit_samples, cand.size), replace=False)
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg.seed + 2)
    heavy = SolverConfig(seeds=tuple(4 * s for s in preset["seeds"]), rounds=3, newton_steps=cfg.newton_steps,
                         eps_box=cfg.eps_box)
    elements = elements_budget(cfg)
    print(f"audit: {pick.size} samples re-solved with 4x seeds")
    print("  n | samples | gained fixed points % | mean gained | fewer % | certified now %")
    gained_total, count_total = 0, 0
    for n in range(topology.N_MIN, N_MAX + 1):
        sel = pick[g_n[pick] == n]
        if sel.size == 0:
            continue
        d = [load_sample(a, int(s), int(n_fp[s])) for s in sel]
        P = np.stack([x["P"][:n] for x in d]).astype(np.float64)
        Kd = np.stack([x["K"][:n] for x in d]).astype(np.float64)
        adj = np.stack([x["adj"][:n, :n] for x in d]).astype(np.int8)
        T, nh, F = (np.stack([x[k][:n, :n] for x in d]).astype(np.float64) for k in ("T", "nh", "F"))
        counts, cons = [], []
        bsz = batch_size(n, heavy, elements)
        for s in range(0, sel.size, bsz):
            sl = slice(s, s + bsz)
            res = solve_draws({"P": P[sl], "K": Kd[sl], "adj": adj[sl], "T": T[sl], "nh": nh[sl], "F": F[sl]},
                              heavy, n, gen, device)
            counts.append(res["counts"])
            cons.append(res["cons"])
        diff = np.concatenate(counts) - n_fp[sel].astype(np.int64)
        gained_total += int((diff > 0).sum())
        count_total += int(sel.size)
        print(f" {n:2d} | {sel.size:7d} | {100 * (diff > 0).mean():21.2f} | "
              f"{diff[diff > 0].mean() if (diff > 0).any() else 0.0:11.2f} | {100 * (diff < 0).mean():7.2f} | "
              f"{100 * np.concatenate(cons).mean():15.1f}", flush=True)
    print(f"overall: {100 * gained_total / max(count_total, 1):.2f}% of samples gain fixed points under the larger budget")


# ---------------------------------------------------------------------------
# 4. Corpus D shards (indices local to the shard, shifted by data.build_forced_cache). SCCs and
#    inter-SCC edges of a DAG, branches of an SCC, fixed points and links of a branch are contiguous,
#    so the CSR pointers are running sums.
# ---------------------------------------------------------------------------
SCHEMA_VERSION = 2
FORCED_FIELDS = (
    ("dag_n_sccs", np.int32, ()), ("dag_n_edges", np.int32, ()), ("dag_family", np.int32, ()),
    ("dag_shape", np.int32, ()), ("dag_depth", np.int32, ()), ("dag_max_fanin", np.int32, ()),
    ("dag_n_reconv", np.int32, ()), ("dag_n_roots", np.int32, ()), ("dag_all_solved", np.bool_, ()),
    ("scc_n", np.int32, ()), ("scc_tc", np.int32, ()), ("scc_dag_id", np.int32, ()),
    ("scc_topo_rank", np.int32, ()), ("scc_depth", np.int32, ()), ("scc_n_parents", np.int32, ()),
    ("scc_truncated", np.bool_, ()), ("scc_sign", np.float32, (N_MAX, N_MAX)),
    ("scc_P", np.float32, (N_MAX,)), ("scc_K", np.float32, (N_MAX,)),
    ("scc_ep_T", np.float32, (N_MAX, N_MAX)), ("scc_ep_nh", np.float32, (N_MAX, N_MAX)),
    ("scc_ep_F", np.float32, (N_MAX, N_MAX)),
    ("iedge_src_scc", np.int32, ()), ("iedge_src_gene", np.int32, ()),
    ("iedge_tgt_scc", np.int32, ()), ("iedge_tgt_gene", np.int32, ()),
    ("iedge_T", np.float32, ()), ("iedge_nh", np.float32, ()), ("iedge_F", np.float32, ()),
    ("branch_scc", np.int32, ()), ("branch_key", np.int64, ()), ("branch_cons", np.bool_, ()),
    ("branch_bsum", np.float32, ()), ("branch_u", np.float32, (N_MAX,)),
    ("link_parent_branch", np.int32, ()), ("link_parent_fp", np.int32, ()),
    ("bfp_x", np.float32, (N_MAX,)), ("bfp_charpoly", np.float32, (N_MAX,)),
    ("bfp_stab", np.int32, ()), ("bfp_hopf", np.float32, ()), ("bfp_zeroeig", np.float32, ()),
    ("bfp_resid", np.float32, ()),
)


def _pad1(a, fill):
    out = np.full(N_MAX, fill, dtype=np.float32)
    out[:a.shape[0]] = a
    return out


def _pad2(a, fill):
    out = np.full((N_MAX, N_MAX), fill, dtype=np.float32)
    out[:a.shape[0], :a.shape[1]] = a
    return out


def _ptr(counts):
    p = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(np.asarray(counts, dtype=np.int64), out=p[1:])
    return p


class ForcedShard:
    def __init__(self):
        self.rows = defaultdict(list)
        self.dag_scc, self.dag_edge, self.scc_branch, self.branch_fp, self.branch_link = [], [], [], [], []
        self.n_cases = 0

    def add_case(self, case, dag, labels):
        r = self.rows
        dag_id, scc0, branch0 = len(self.dag_scc), len(r["scc_n"]), len(r["branch_scc"])
        depth = {}
        for scc in dag.sccs:                                         # topological order
            depth[scc.scc_id] = 0 if not scc.parents else 1 + max(depth[p] for p in scc.parents)
        iedges = [(sa, sb, lj, gi, gj) for (sa, sb), m in dag.inter_edges.items()
                  for lj, lst in m.items() for gi, gj in lst]
        for key, v in (("dag_n_sccs", len(dag.sccs)), ("dag_n_edges", len(iedges)), ("dag_family", 0),
                       ("dag_shape", 0), ("dag_depth", max(depth.values()) + 1),
                       ("dag_max_fanin", max(len(s.parents) for s in dag.sccs)),
                       ("dag_n_reconv", sum(len(s.parents) > 1 for s in dag.sccs)),
                       ("dag_n_roots", len(dag.roots)), ("dag_all_solved", True)):
            r[key].append(v)
        self.dag_scc.append(len(dag.sccs))
        self.dag_edge.append(len(iedges))
        n_branches = Counter(b.scc_id for b in labels.branches)
        for scc in dag.sccs:
            for key, v in (("scc_n", scc.n), ("scc_tc", thomas_class(scc.adj_intra)[0]), ("scc_dag_id", dag_id),
                           ("scc_topo_rank", scc.scc_id), ("scc_depth", depth[scc.scc_id]),
                           ("scc_n_parents", len(scc.parents)), ("scc_truncated", False),
                           ("scc_sign", _pad2(scc.adj_intra.astype(np.float32), 0.0)), ("scc_P", _pad1(scc.P, 1.0)),
                           ("scc_K", _pad1(scc.K, 1.0)), ("scc_ep_T", _pad2(scc.T, 1.0)),
                           ("scc_ep_nh", _pad2(scc.nh, 1.0)), ("scc_ep_F", _pad2(scc.F, 1.0))):
                r[key].append(v)
            self.scc_branch.append(n_branches[scc.scc_id])
        for sa, sb, lj, gi, gj in iedges:
            for key, v in (("iedge_src_scc", scc0 + sa), ("iedge_src_gene", dag.sccs[sa].genes.index(gi)),
                           ("iedge_tgt_scc", scc0 + sb), ("iedge_tgt_gene", lj), ("iedge_T", case["T"][gi, gj]),
                           ("iedge_nh", case["nh"][gi, gj]), ("iedge_F", case["F"][gi, gj])):
                r[key].append(v)
        for bi, b in enumerate(labels.branches):
            for key, v in (("branch_scc", scc0 + b.scc_id), ("branch_key", bi), ("branch_cons", b.consistent),
                           ("branch_bsum", b.bsum), ("branch_u", _pad1(b.u, 1.0))):
                r[key].append(v)
            for pid, x_par in b.parent_states.items():
                pb = b.parent_branch[pid]
                d = np.abs(np.log(np.maximum(labels.branches[pb].fps, 1e-300)) -
                           np.log(np.maximum(x_par, 1e-300))[None]).max(axis=1)
                r["link_parent_branch"].append(branch0 + pb)
                r["link_parent_fp"].append(int(d.argmin()))
            for j in range(b.k):
                for key, v in (("bfp_x", _pad1(b.fps[j], 0.0)), ("bfp_charpoly", _pad1(b.charpoly[j], 0.0)),
                               ("bfp_stab", int(b.stab[j])), ("bfp_hopf", b.hopf[j]), ("bfp_zeroeig", b.zeroeig[j]),
                               ("bfp_resid", b.resid[j])):
                    r[key].append(v)
            self.branch_fp.append(b.k)
            self.branch_link.append(len(b.parent_states))
        self.n_cases += 1

    def save(self, path):
        r = self.rows
        arrays = {
            "_sizes": np.array([len(r["dag_n_sccs"]), len(r["scc_n"]), len(r["iedge_src_scc"]), len(r["branch_scc"]),
                                len(r["link_parent_branch"]), len(r["bfp_x"])], dtype=np.int64),
            "schema_version": np.int64(SCHEMA_VERSION),
            "dag_scc_ptr": _ptr(self.dag_scc), "dag_edge_ptr": _ptr(self.dag_edge),
            "scc_branch_ptr": _ptr(self.scc_branch), "branch_fp_ptr": _ptr(self.branch_fp),
            "branch_link_ptr": _ptr(self.branch_link),
        }
        for key, dtype, shape in FORCED_FIELDS:
            arrays[key] = np.asarray(r[key], dtype=dtype).reshape((-1,) + shape)
        np.savez_compressed(path, **arrays)


def _compose_with_params(block_a, block_b, cross_with_params):
    """Full system of SCC_A -> SCC_B using pre-sampled cross-edge parameters."""
    adj_a, P_a, K_a, T_a, nh_a, F_a = block_a
    adj_b, P_b, K_b, T_b, nh_b, F_b = block_b
    na, nb = P_a.shape[0], P_b.shape[0]
    n = na + nb
    adj = np.zeros((n, n))
    T, nh, F = np.ones((n, n)), np.ones((n, n)), np.ones((n, n))
    for M, ma, mb in ((adj, adj_a, adj_b), (T, T_a, T_b), (nh, nh_a, nh_b), (F, F_a, F_b)):
        M[:na, :na] = ma
        M[na:, na:] = mb
    for sa, tb, sg, T_e, nh_e, F_e in cross_with_params:
        adj[sa, na + tb] = sg
        T[sa, na + tb], nh[sa, na + tb], F[sa, na + tb] = T_e, nh_e, F_e
    return adj, np.concatenate([P_a, P_b]), np.concatenate([K_a, K_b]), T, nh, F


def _draw_forced_candidates(a, pool_a, pool_b, na, nb, n_cross, n_cand, rng):
    """Draw n_cand unsolved candidate tuples (si_a, si_b, cross_with_params) using the exact
    draw_pair, draw_cross_edges and edge_params priors of compositions.compose."""
    same_size = nb == na
    candidates = []
    for _ in range(n_cand):
        si_a, si_b = draw_pair(pool_a, pool_b, same_size, rng)
        cross = draw_cross_edges(na, nb, n_cross, rng)
        adj_a, P_a, K_a, _, _, F_a = scc_params(a, si_a)
        gain_in = np.where(adj_a != 0, F_a, 1.0).prod(axis=0)
        cross_p = []
        for sa, tb, sg in cross:
            T_e, nh_e, F_e = edge_params(P_a[sa] / K_a[sa] * math.sqrt(gain_in[sa]), sg, rng)
            cross_p.append((sa, tb, sg, T_e, nh_e, F_e))
        candidates.append((si_a, si_b, tuple(cross_p)))
    return candidates


def _score_branch_batch(buf, nb, model, device):
    """Label-free physics-residual + epistemic uncertainty score for a batch of forced SCC_B branches."""
    def stack(idx):
        return torch.as_tensor(np.stack([row[idx] for row in buf]), dtype=torch.float32, device=device)

    B = len(buf)
    P_eff, K, xmax, u = stack(1), stack(2), stack(3), stack(4)
    adj, T, nh, F = stack(5), stack(6), stack(7), stack(8)
    tc = torch.tensor([row[9] for row in buf], dtype=torch.long, device=device)
    node_mask = torch.ones((B, nb), dtype=torch.bool, device=device)
    batch = {
        "n": torch.full((B,), nb, dtype=torch.long, device=device),
        "P": P_eff, "K": K, "xmax": xmax, "u": u,
        "adj": adj, "T": T, "nh": nh, "F": F,
        "tc": tc, "has_pos_fb": tc != 1, "node_mask": node_mask,
    }
    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(batch)
        pred_mask = decode_slots(out).float()
        has_any = pred_mask.sum(dim=1, keepdim=True) > 0
        slot_w = torch.where(has_any, pred_mask, torch.sigmoid(out["exist_logit"].float()))

        x = decode_position(out["pos"].float(), xmax.unsqueeze(1))
        res = hill_residual(x, P_eff, K, xmax, adj, T, nh, F).abs().mean(dim=-1)
        res_slot = (res * slot_w).sum(1) / slot_w.sum(1).clamp_min(1.0)
        res_term = torch.log1p(res_slot / 0.05)

        p_odd = torch.softmax(out["count_logit"].float()[:, 1::2], dim=-1)
        ent_term = -(p_odd * p_odd.clamp_min(1e-12).log()).sum(-1)

        rate = graph_rate_scale(K, node_mask.float())
        c_n = decode_charpoly(out["charpoly"].float()[..., :nb], rate)[..., nb - 1]
        bsum = (torch.sign(c_n) * slot_w).sum(1)
        brouwer_term = (bsum != 1).float()

        p_nonhyp = torch.softmax(out["stab_logit"].float(), dim=-1)[..., 5]
        max_nonhyp = (p_nonhyp * slot_w).amax(dim=1)
        tractable = (1.0 - max_nonhyp).clamp(0.1, 1.0)

        score = tractable * (res_term + ent_term + 0.5 * brouwer_term)
        score = torch.where(torch.isfinite(score), score, torch.zeros_like(score))
    return score.cpu().numpy()


def _select_active_candidates(a, candidates, na, nb, args, rng):
    """Score candidate branches with RootNet or ForcedNet and select args.n_cases pairs via
    uniform floor + Power-SBAL (Gumbel-top-k on log(s + eps) + g / beta)."""
    if args.sbal_power <= 0.0:
        raise ValueError("--sbal_power must be positive")
    if not (0.0 <= args.uniform_frac <= 1.0):
        raise ValueError("--uniform_frac must lie in [0, 1]")
    if args.pool_mult < 1:
        raise ValueError("--pool_mult must be >= 1")
    if args.score_batch < 1:
        raise ValueError("--score_batch must be >= 1")

    t0 = time.time()
    sdev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.score_device == "auto" \
        else torch.device(args.score_device)
    root = load_root_net(args.active_root_ckpt, sdev)
    model = load_forced_net(args.active_forced_ckpt, root, sdev) if args.active_forced_ckpt else root
    model.eval()

    g_tc_path = Path(args.corpus_cache) / "g_tc.npy"
    g_tc = np.load(g_tc_path, mmap_mode="r") if g_tc_path.exists() else None
    tc_cache = {}

    pair_scores = np.zeros(len(candidates), dtype=np.float64)
    buf = []
    n_scored_branches = 0

    def flush_buf():
        nonlocal n_scored_branches
        if not buf:
            return
        scores = _score_branch_batch(buf, nb, model, sdev)
        for row, sc in zip(buf, scores):
            ci = row[0]
            if sc > pair_scores[ci]:
                pair_scores[ci] = float(sc)
        n_scored_branches += len(buf)
        buf.clear()

    for ci, (si_a, si_b, cross_p) in enumerate(candidates):
        f0 = int(a["s_fp_ptr"][si_a])
        ka = min(int(a["s_n_fp"][si_a]), 16)
        if ka == 0:
            continue
        fps_a = np.asarray(a["fp_state"][f0:f0 + ka, :na], dtype=np.float64)
        adj_b, P_b, K_b, T_b, nh_b, F_b = scc_params(a, si_b)
        g_id = int(a["s_graph"][si_b])
        if g_tc is not None:
            tc_b = int(g_tc[g_id])
        else:
            tc_b = tc_cache.get(g_id)
            if tc_b is None:
                tc_b = thomas_class(adj_b)[0]
                tc_cache[g_id] = tc_b
        adj_b32 = adj_b.astype(np.float32)
        P_b32 = P_b.astype(np.float32)
        K_b32 = K_b.astype(np.float32)
        T_b32 = T_b.astype(np.float32)
        nh_b32 = nh_b.astype(np.float32)
        F_b32 = F_b.astype(np.float32)
        gain_b = np.where(adj_b32 != 0, np.maximum(F_b32, 1.0), 1.0).prod(axis=0)
        k_denom = np.maximum(K_b32, 1e-6)
        for m in range(ka):
            u = np.ones(nb, dtype=np.float64)
            for sa, tb, _sg, T_e, nh_e, F_e in cross_p:
                r = (max(float(fps_a[m, sa]), 1e-300) / T_e) ** nh_e
                u[tb] *= (F_e * r + 1.0) / (r + 1.0) if math.isfinite(r) else F_e
            u32 = u.astype(np.float32)
            P_eff = np.maximum(P_b32 * u32, 1e-30)
            xmax_eff = np.maximum(1.05 * P_eff / k_denom * gain_b, 1e-6).astype(np.float32)
            buf.append((ci, P_eff, K_b32, xmax_eff, u32, adj_b32, T_b32, nh_b32, F_b32, tc_b))
            if len(buf) >= args.score_batch:
                flush_buf()
    flush_buf()

    del model, root
    if sdev.type == "cuda":
        torch.cuda.empty_cache()

    M = len(candidates)
    n_pick = min(args.n_cases, M)
    n_unif = min(n_pick, int(round(args.uniform_frac * n_pick)))
    unif_idx = rng.choice(M, size=n_unif, replace=False) if n_unif > 0 else np.zeros(0, dtype=np.int64)
    rem_mask = np.ones(M, dtype=bool)
    rem_mask[unif_idx] = False
    rem_idx = np.nonzero(rem_mask)[0]
    n_sbal = n_pick - n_unif
    if n_sbal > 0:
        u_rand = np.clip(rng.random(rem_idx.size), 1e-12, 1.0 - 1e-12)
        gumbel = -np.log(-np.log(u_rand))
        key = np.log(np.maximum(pair_scores[rem_idx], 0.0) + 1e-6) + gumbel / args.sbal_power
        if n_sbal < rem_idx.size:
            top_local = np.argpartition(-key, n_sbal - 1)[:n_sbal]
            top_local = top_local[np.argsort(-key[top_local])]
        else:
            top_local = np.argsort(-key)
        sbal_idx = rem_idx[top_local]
    else:
        sbal_idx = np.zeros(0, dtype=np.int64)

    sel = np.concatenate([unif_idx, sbal_idx])
    rng.shuffle(sel)
    dt = time.time() - t0
    sel_scores = pair_scores[sel]
    scorer = "ForcedNet" if args.active_forced_ckpt else "RootNet"
    print(f"active Power-SBAL ({scorer}, {sdev}, beta={args.sbal_power:g}, unif={n_unif}, sbal={n_sbal}): "
          f"scored {M} pairs ({n_scored_branches} branches) in {dt:.1f} s | "
          f"pool med/p90/mean {np.median(pair_scores):.3f}/{np.percentile(pair_scores, 90):.3f}/{pair_scores.mean():.3f} | "
          f"selected med/p90/mean {np.median(sel_scores):.3f}/{np.percentile(sel_scores, 90):.3f}/{sel_scores.mean():.3f}",
          flush=True)
    return [candidates[int(i)] for i in sel]


def run_forced(args):
    if args.active_forced_ckpt and not args.active_root_ckpt:
        raise ValueError("--active_forced_ckpt requires --active_root_ckpt")
    device = torch.device("cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda")
    print(f"device {device}  SCC sizes {args.na}+{args.nb}  split {args.split}  seed {args.seed}")
    shard_dir = Path(args.out_dir) / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    a = open_root_cache(args.corpus_cache)
    pool_a = split_samples(a, args.na, args.split)
    pool_b = pool_a if args.nb == args.na else split_samples(a, args.nb, args.split)
    rng = np.random.default_rng(args.seed)
    state = {"shard": ForcedShard(), "index": args.shard_offset}
    skipped = Counter()
    kept = n_branches = n_bfps = 0

    def flush():
        shard = state["shard"]
        path = shard_dir / f"corpus_c_shard_{state['index']:04d}.npz"
        shard.save(path)
        print(f"  shard {state['index']:04d}: {shard.n_cases} cases, {len(shard.rows['branch_scc'])} branches, "
              f"{len(shard.rows['bfp_x'])} fixed points -> {path.name}", flush=True)
        state["shard"], state["index"] = ForcedShard(), state["index"] + 1

    selected = None
    if args.active_root_ckpt:
        n_pool = max(args.n_cases, args.n_cases * args.pool_mult)
        candidates = _draw_forced_candidates(a, pool_a, pool_b, args.na, args.nb, args.n_cross, n_pool, rng)
        selected = _select_active_candidates(a, candidates, args.na, args.nb, args, rng)

    for i in range(args.n_cases):
        if selected is None:
            si_a, si_b = draw_pair(pool_a, pool_b, args.nb == args.na, rng)
            cross = draw_cross_edges(args.na, args.nb, args.n_cross, rng)
            adj, P, K, T, nh, F = compose(scc_params(a, si_a), scc_params(a, si_b), cross, rng)
        else:
            si_a, si_b, cross_p = selected[i]
            adj, P, K, T, nh, F = _compose_with_params(scc_params(a, si_a), scc_params(a, si_b), cross_p)
        fps, _, cert, _ = solve_case(adj, P, K, T, nh, F, args.seed * 1_000_003 + i, device)
        case = {"adj": adj, "P": P, "K": K, "T": T, "nh": nh, "F": F, "fp_state": fps, "n_cert": int(cert)}
        dag = decompose_grn(adj, P, K, T, nh, F)
        labels = extract_case_labels(case, dag, args.label_log_tol, args.max_k)
        if not labels.valid:
            skipped[labels.reason] += 1
            continue
        state["shard"].add_case(case, dag, labels)
        kept += 1
        n_branches += len(labels.branches)
        n_bfps += sum(b.k for b in labels.branches)
        if state["shard"].n_cases >= args.shard_size:
            flush()
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{args.n_cases}  kept {kept}  branches {n_branches}  fixed points {n_bfps}  "
                  f"skipped {sum(skipped.values())}", flush=True)
    if state["shard"].n_cases > 0:
        flush()
    print(f"\n{kept}/{args.n_cases} cases kept, {n_branches} branches, {n_bfps} fixed points")
    for reason, cnt in skipped.most_common():
        print(f"  skipped ({cnt}): {reason}")


# ---------------------------------------------------------------------------
# 5. Command line
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Corpus A and Corpus D")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("root", "audit"):
        p = sub.add_parser(name)
        for f in fields(GenConfig):
            kind = (lambda s: str(s).lower() in ("1", "true", "yes", "y")) if isinstance(f.default, bool) \
                else type(f.default)
            p.add_argument(f"--{f.name}", type=kind, default=f.default)
    p = sub.add_parser("forced")
    p.add_argument("--corpus_cache", required=True, help="Corpus A cache directory")
    p.add_argument("--out_dir", required=True, help="Corpus D directory; shards go to out_dir/shards")
    p.add_argument("--split", required=True, choices=sorted(SPLIT_CODES), help="train for training data")
    p.add_argument("--na", type=int, default=3)
    p.add_argument("--nb", type=int, default=3)
    p.add_argument("--n_cases", type=int, default=50000, help="compositions drawn (some are skipped)")
    p.add_argument("--n_cross", type=int, default=2)
    p.add_argument("--shard_size", type=int, default=1000, help="kept cases per shard")
    p.add_argument("--shard_offset", type=int, default=0, help="index of the first shard written")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--label_log_tol", type=float, default=1e-4)
    p.add_argument("--max_k", type=int, default=16, help="largest branch count kept (decoder slots)")
    p.add_argument("--no_cuda", action="store_true")
    p.add_argument("--active_root_ckpt", default="", help="RootNet checkpoint for Power-SBAL pool filtering")
    p.add_argument("--active_forced_ckpt", default="", help="optional ForcedNet checkpoint (with --active_root_ckpt)")
    p.add_argument("--pool_mult", type=int, default=10, help="candidate pool oversampling factor")
    p.add_argument("--sbal_power", type=float, default=2.0, help="Power-SBAL exponent beta > 0")
    p.add_argument("--uniform_frac", type=float, default=0.2, help="fraction of cases drawn uniformly at random")
    p.add_argument("--score_batch", type=int, default=256, help="batch size for candidate branch scoring")
    p.add_argument("--score_device", default="auto", help="scoring device: auto, cuda or cpu")
    args = ap.parse_args(argv)
    if args.command == "forced":
        run_forced(args)
        return
    cfg = GenConfig(**{f.name: getattr(args, f.name) for f in fields(GenConfig)})
    if cfg.preset not in PRESETS:
        raise ValueError(f"preset must be one of {sorted(PRESETS)}")
    if args.command == "root":
        run_root(cfg)
    else:
        run_audit(cfg)


if __name__ == "__main__":
    main()
