"""Composed GRNs with every fixed point: evaluation datasets, the whole-network corpus and the
Drosophila gap gene networks.

    python compositions.py pair --corpus_cache work/full/corpusA/cache --out_dir work/full/compositions/test_4p5 \
        --split test --na 4 --nb 5 --n_cases 500 --n_cross 2 --seed 3101
    python compositions.py dag --corpus_cache work/full/corpusA/cache \
        --out_dir work/full/compositions/test_dag_diamond3333 --split test --sizes 3 3 3 3 \
        --edges 0-1 0-2 1-3 2-3 --n_cases 500 --n_cross 2 --seed 5106 --no_cuda
    python compositions.py whole_corpus --corpus_cache work/full/corpusA/cache --out_dir work/full/corpusW \
        --split train --shard 0 --n_cases 2000 --seed 70000 --no_cuda
    python compositions.py gap_gene --out_base work/full/real_grn

pair: SCC_A (na genes, root) -> SCC_B (nb genes, forced). Both SCCs are parameterised Corpus A
samples of one topology split (test: topologies the root network never trained on); n_cross distinct
A -> B edges with the Corpus A switch-phase prior (threshold within 10^0.8 of the geometric middle of
the source gene's expression range, fold-change 10..100 or 0.01..0.2, phase-1 Hill weights); the full
system solved with solver.LABEL_CONFIG, n_cert recording the Brouwer certificate; source holds the
Corpus A sample indices.
dag: one Corpus A sample per entry of --sizes, n_cross edges along every DAG edge i-j (i < j); the
threshold of an edge is centred on the source gene's range including the cross edges drawn into it
before (edges in order of source SCC). The condensation of every case is exactly the given DAG.
whole_corpus: training data of the whole-network baseline in the Corpus A shard layout: shapes 3+3,
2+4, 4+2 in proportions 4:1:1, solved in batches and checked with solver.verify_batch.
gap_gene: Model A (Reinitz / Manu 2009, one 4-gene SCC {Hb, Kr, Gt, Kni} with the weak Kr -| Hb) and
Model B (Papatsenko / Levine 2011, toggles {Hb, Kni} -> {Kr, Gt}, no Kr -| Hb), one case per AP
position (effective production rates). n_cert = 1 when the production solve and an audit with four
times the seeds are both Brouwer-consistent and agree on the count.
"""
import argparse
import math
import os
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from data import N_MAX, SPLIT_TEST, SPLIT_TRAIN, SPLIT_VAL, open_root_cache, save_composition
from solver import LABEL_CONFIG, SolverConfig, solve_draws, verify_batch

SPLIT_CODES = {"train": SPLIT_TRAIN, "val": SPLIT_VAL, "test": SPLIT_TEST}
MAX_TOTAL_GENES = 12                                  # rows of LABEL_CONFIG.seeds
HILL_WEIGHTS_SWITCH = (0.00, 0.10, 0.30, 0.35, 0.25)  # Corpus A phase-1 weights of n_Hill = 1 .. 5
CASE_FIELDS = ("adj", "P", "K", "T", "nh", "F")


# ---------------------------------------------------------------------------
# 1. Drawing and solving composed systems
# ---------------------------------------------------------------------------
def split_samples(a, n_genes, split):
    """Corpus A samples with n_genes genes, in the topology split, with at least one fixed point."""
    s_graph = np.asarray(a["s_graph"]).astype(np.int64)
    g_n = np.asarray(a["g_n"]).astype(np.int64)[s_graph]
    g_split = np.asarray(a["g_split"]).astype(np.int64)[s_graph]
    n_fp = np.asarray(a["s_n_fp"]).astype(np.int64)
    idx = np.nonzero((g_n == n_genes) & (g_split == SPLIT_CODES[split]) & (n_fp >= 1))[0]
    print(f"  {idx.size} {n_genes}-gene samples in the {split} split")
    if idx.size < 2:
        raise RuntimeError(f"fewer than two {n_genes}-gene samples in the {split} split")
    return idx


def scc_params(a, si):
    """(adj, P, K, T, nh, F) of Corpus A sample si, float64."""
    g = int(a["s_graph"][si])
    n = int(a["g_n"][g])
    ne = int(a["g_n_edges"][g])
    e0 = int(a["g_edge_ptr"][g])
    p0 = int(a["s_ep_ptr"][si])
    src = np.asarray(a["e_src"][e0:e0 + ne], dtype=np.int64)
    tgt = np.asarray(a["e_tgt"][e0:e0 + ne], dtype=np.int64)
    adj = np.zeros((n, n))
    T, nh, F = np.ones((n, n)), np.ones((n, n)), np.ones((n, n))
    adj[src, tgt] = a["e_sgn"][e0:e0 + ne]
    T[src, tgt] = a["ep_T"][p0:p0 + ne]
    nh[src, tgt] = a["ep_nh"][p0:p0 + ne]
    F[src, tgt] = a["ep_F"][p0:p0 + ne]
    return (adj, np.asarray(a["s_P"][si, :n], dtype=np.float64), np.asarray(a["s_K"][si, :n], dtype=np.float64),
            T, nh, F)


def edge_params(middle, sign, rng):
    """(T, nh, F) of a cross edge whose source has the expression-range middle `middle`."""
    T = float(np.clip(middle * 10.0 ** rng.uniform(-0.8, 0.8), 1e-3, 1e9))
    nh = float(rng.choice(5, p=HILL_WEIGHTS_SWITCH) + 1)
    lo, hi = (10.0, 100.0) if sign > 0 else (0.01, 0.2)
    return T, nh, float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def draw_pair(pool_a, pool_b, same_size, rng):
    if same_size:
        ia, ib = rng.choice(pool_a.size, size=2, replace=False)
        return int(pool_a[ia]), int(pool_a[ib])
    return int(pool_a[rng.integers(pool_a.size)]), int(pool_b[rng.integers(pool_b.size)])


def draw_cross_edges(na, nb, n_cross, rng):
    """n_cross distinct (source in A, target in B, sign) triples."""
    if n_cross > na * nb:
        raise ValueError(f"n_cross={n_cross} exceeds the {na * nb} possible A -> B edges")
    return [(int(p // nb), int(p % nb), float(rng.choice([-1.0, 1.0])))
            for p in rng.choice(na * nb, size=n_cross, replace=False)]


def compose(block_a, block_b, cross_edges, rng):
    """Full system of SCC_A -> SCC_B with fresh cross-edge parameters."""
    adj_a, P_a, K_a, T_a, nh_a, F_a = block_a
    adj_b, P_b, K_b, T_b, nh_b, F_b = block_b
    na, nb = P_a.shape[0], P_b.shape[0]
    n = na + nb
    adj = np.zeros((n, n))
    T, nh, F = np.ones((n, n)), np.ones((n, n)), np.ones((n, n))
    for M, ma, mb in ((adj, adj_a, adj_b), (T, T_a, T_b), (nh, nh_a, nh_b), (F, F_a, F_b)):
        M[:na, :na] = ma
        M[na:, na:] = mb
    gain_in = np.where(adj_a != 0, F_a, 1.0).prod(axis=0)     # fold-changes into every SCC_A gene
    for sa, tb, sg in cross_edges:
        adj[sa, na + tb] = sg
        T[sa, na + tb], nh[sa, na + tb], F[sa, na + tb] = edge_params(
            P_a[sa] / K_a[sa] * math.sqrt(gain_in[sa]), sg, rng)
    return adj, np.concatenate([P_a, P_b]), np.concatenate([K_a, K_b]), T, nh, F


def compose_dag(blocks, edges, n_cross, rng):
    """Full system of SCC blocks joined by n_cross cross edges along every DAG edge."""
    sizes = [b[1].shape[0] for b in blocks]
    off = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    n = int(off[-1])
    adj = np.zeros((n, n))
    T, nh, F = np.ones((n, n)), np.ones((n, n)), np.ones((n, n))
    for i, (adj_b, _, _, T_b, nh_b, F_b) in enumerate(blocks):
        s = slice(off[i], off[i + 1])
        adj[s, s], T[s, s], nh[s, s], F[s, s] = adj_b, T_b, nh_b, F_b
    P = np.concatenate([b[1] for b in blocks])
    K = np.concatenate([b[2] for b in blocks])
    for i, j in edges:
        ni, nj = sizes[i], sizes[j]
        if n_cross > ni * nj:
            raise ValueError(f"n_cross={n_cross} exceeds the {ni * nj} possible edges {i} -> {j}")
        for p in rng.choice(ni * nj, size=n_cross, replace=False):
            src, tgt = int(off[i] + p // nj), int(off[j] + p % nj)
            sg = float(rng.choice([-1.0, 1.0]))
            gain_in = float(np.where(adj[:, src] != 0, F[:, src], 1.0).prod())
            adj[src, tgt] = sg
            T[src, tgt], nh[src, tgt], F[src, tgt] = edge_params(P[src] / K[src] * math.sqrt(gain_in), sg, rng)
    return adj, P, K, T, nh, F


def solve_case(adj, P, K, T, nh, F, seed, device, scfg=LABEL_CONFIG):
    """(fp_state [k, n] float64, fp_stab [k] uint8, certified, solve result) of a full system."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    par = {"P": P[None], "K": K[None], "adj": adj[None], "T": T[None], "nh": nh[None], "F": F[None]}
    res = solve_draws(par, scfg, P.shape[0], gen, device)
    k = int(res["counts"][0])
    return res["state"][:k].astype(np.float64).reshape(k, P.shape[0]), res["stab"][:k].astype(np.uint8), \
        bool(res["cons"][0]), res


def solve_cases(systems, device, max_calls=5000):
    """[(fp_state, fp_stab, certified)] by interval branch and prune per SCC along the condensation DAG."""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "validation" / "scripts"))
    import validate
    out = []
    for first in range(0, len(systems), validate.SOLVE_SETS):
        chunk = systems[first:first + validate.SOLVE_SETS]
        for system, table in zip(chunk, validate.solve_walk(chunk, None, device, max_calls)):
            if table is None:
                raise RuntimeError(f"a case needs more than {max_calls} SCC solves")
            out.append(validate.assemble_case(system, table))
        print(f"  solved {len(out)}/{len(systems)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 2. Composition datasets
# ---------------------------------------------------------------------------
def new_rows():
    return {k: [] for k in CASE_FIELDS + ("n_fp", "n_cert", "source", "fp_state", "fp_stab")}


def add_case(rows, system, fps, stab, cert, source):
    rows["adj"].append(np.asarray(system[0]).astype(np.float32))
    for k, v in zip(CASE_FIELDS[1:], system[1:]):
        rows[k].append(np.asarray(v, dtype=np.float64))
    rows["n_fp"].append(fps.shape[0])
    rows["n_cert"].append(int(cert))
    rows["source"].append(source)
    rows["fp_state"].append(fps)
    rows["fp_stab"].append(stab)


def save_cases(out_dir, rows, n_genes, meta):
    ds = {k: np.stack(rows[k]) for k in CASE_FIELDS}
    ds["n_fp"] = np.asarray(rows["n_fp"], dtype=np.int32)
    ds["n_cert"] = np.asarray(rows["n_cert"], dtype=np.uint8)
    ds["source"] = np.asarray(rows["source"], dtype=np.int64)
    ds["fp_state"] = np.concatenate(rows["fp_state"]) if rows["fp_state"] else np.zeros((0, n_genes))
    ds["fp_stab"] = np.concatenate(rows["fp_stab"]) if rows["fp_stab"] else np.zeros(0, dtype=np.uint8)
    save_composition(out_dir, ds, meta=meta)
    n_fp = ds["n_fp"]
    print(f"\n{n_fp.size} cases, {int(n_fp.sum())} fixed points, Brouwer-certified {int(ds['n_cert'].sum())} "
          f"({ds['n_cert'].mean():.1%}), even or zero counts {int((n_fp % 2 == 0).sum())}")
    print("  counts: " + " ".join(f"{k}:{c}" for k, c in sorted(Counter(n_fp.tolist()).items())))
    print(f"saved to {out_dir}")


def device_of(no_cuda):
    return torch.device("cpu" if no_cuda or not torch.cuda.is_available() else "cuda")


def run_pair(args):
    na, nb = args.na, args.nb
    if na + nb > MAX_TOTAL_GENES:
        raise ValueError(f"na + nb = {na + nb} exceeds {MAX_TOTAL_GENES}")
    device = device_of(args.no_cuda)
    print(f"device {device}  SCC sizes {na}+{nb}  split {args.split}  seed {args.seed}")
    a = open_root_cache(args.corpus_cache)
    pool_a = split_samples(a, na, args.split)
    pool_b = pool_a if nb == na else split_samples(a, nb, args.split)
    rng = np.random.default_rng(args.seed)
    systems, sources = [], []
    for _ in range(args.n_cases):
        si_a, si_b = draw_pair(pool_a, pool_b, nb == na, rng)
        cross = draw_cross_edges(na, nb, args.n_cross, rng)
        systems.append(compose(scc_params(a, si_a), scc_params(a, si_b), cross, rng))
        sources.append((si_a, si_b))
    rows = new_rows()
    for system, source, (fps, stab, cert) in zip(systems, sources, solve_cases(systems, device)):
        add_case(rows, system, fps, np.asarray(stab, dtype=np.uint8), cert, source)
    save_cases(args.out_dir, rows, na + nb, {"generator": "compositions pair", **vars(args)})


def parse_edges(edges, n_scc):
    out = []
    for e in edges:
        i, j = (int(v) for v in e.split("-"))
        if not 0 <= i < j < n_scc:
            raise ValueError(f"edge {e}: need 0 <= i < j < {n_scc}")
        out.append((i, j))
    if len(set(out)) != len(out):
        raise ValueError("repeated edge")
    if n_scc > 1 and {v for e in out for v in e} != set(range(n_scc)):
        raise ValueError("every SCC must be the source or target of an edge")
    return sorted(out)


def draw_sccs(pools, sizes, rng):
    """Corpus A sample of every SCC; SCCs of the same size get distinct samples."""
    picks = {}
    for size in dict.fromkeys(sizes):
        m = sizes.count(size)
        pool = pools[size]
        if m > pool.size:
            raise RuntimeError(f"{m} SCCs of {size} genes but only {pool.size} samples")
        picks[size] = [int(v) for v in pool[rng.choice(pool.size, size=m, replace=False)]]
    return [picks[size].pop(0) for size in sizes]


def run_dag(args):
    sizes = list(args.sizes)
    if min(sizes) < 2:
        raise ValueError("Corpus A SCCs have at least 2 genes")
    if sum(sizes) > MAX_TOTAL_GENES:
        raise ValueError(f"{sum(sizes)} genes exceed {MAX_TOTAL_GENES}")
    edges = parse_edges(args.edges, len(sizes))
    device = device_of(args.no_cuda)
    if device.type == "cpu":
        torch.set_num_threads(1)
    print(f"device {device}  SCC sizes {sizes}  edges {edges}  split {args.split}  seed {args.seed}")
    a = open_root_cache(args.corpus_cache)
    pools = {size: split_samples(a, size, args.split) for size in dict.fromkeys(sizes)}
    rng = np.random.default_rng(args.seed)
    systems, sources = [], []
    for _ in range(args.n_cases):
        samples = draw_sccs(pools, sizes, rng)
        systems.append(compose_dag([scc_params(a, si) for si in samples], edges, args.n_cross, rng))
        sources.append(samples)
    rows = new_rows()
    for system, source, (fps, stab, cert) in zip(systems, sources, solve_cases(systems, device)):
        add_case(rows, system, fps, np.asarray(stab, dtype=np.uint8), cert, source)
    save_cases(args.out_dir, rows, sum(sizes), {"generator": "compositions dag", **vars(args)})


# ---------------------------------------------------------------------------
# 3. Whole-network corpus (Corpus A shard layout; pointers local to the shard, one graph and one
#    sample per case; g_pos_fb is the positive-loop flag of either SCC, s_phase the larger draw phase)
# ---------------------------------------------------------------------------
WHOLE_SHAPES = ((3, 3), (2, 4), (4, 2))
WHOLE_WEIGHTS = (4 / 6, 1 / 6, 1 / 6)
WHOLE_GENES = 6
RESULT_KEYS = ("counts", "cons", "xmax", "state", "charpoly", "stab", "bidx")


def draw_whole_cases(a, pools, n_cases, n_cross, rng):
    cases = []
    for s in rng.choice(len(WHOLE_SHAPES), size=n_cases, p=WHOLE_WEIGHTS):
        na, nb = WHOLE_SHAPES[int(s)]
        si_a, si_b = draw_pair(pools[na], pools[nb], na == nb, rng)
        cross = draw_cross_edges(na, nb, n_cross, rng)
        cases.append((si_a, si_b, compose(scc_params(a, si_a), scc_params(a, si_b), cross, rng)))
    return cases


def solve_whole_batch(cases, seed, device):
    par = {k: np.stack([c[2][j] for c in cases]) for j, k in enumerate(CASE_FIELDS)}
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    res = solve_draws(par, LABEL_CONFIG, WHOLE_GENES, gen, device)
    verify_batch(par, res, LABEL_CONFIG, device, max_points=64, seed=seed)
    return {k: np.asarray(res[k]) for k in RESULT_KEYS}


def whole_shard_arrays(a, cases, res, split_code):
    S, n = len(cases), WHOLE_GENES
    counts = res["counts"].astype(np.int64)
    M = int(counts.sum())
    s_graph_a = np.asarray(a["s_graph"]).astype(np.int64)
    pos_a = np.asarray(a["g_pos_fb"]).astype(bool)
    phase_a = np.asarray(a["s_phase"]).astype(np.int64)
    src, tgt, sgn, T, nh, F, n_edges, pos, phase = ([] for _ in range(9))
    for si_a, si_b, (adj_c, _P, _K, T_c, nh_c, F_c) in cases:
        s, t = np.nonzero(adj_c)                     # row-major (source, target) order
        src.append(s)
        tgt.append(t)
        sgn.append(adj_c[s, t])
        T.append(T_c[s, t])
        nh.append(nh_c[s, t])
        F.append(F_c[s, t])
        n_edges.append(s.size)
        pos.append(bool(pos_a[s_graph_a[si_a]]) or bool(pos_a[s_graph_a[si_b]]))
        phase.append(max(int(phase_a[si_a]), int(phase_a[si_b])))
    n_edges = np.asarray(n_edges, dtype=np.int64)
    edge_ptr = np.concatenate([[0], np.cumsum(n_edges)[:-1]]).astype(np.int64)

    def per_gene(values, fill, dtype):
        out = np.full((values.shape[0], N_MAX), fill, dtype=dtype)
        out[:, :n] = values
        return out

    return {
        "g_n": np.full(S, n, dtype=np.uint8), "g_n_edges": n_edges, "g_pos_fb": np.asarray(pos, dtype=bool),
        "g_split": np.full(S, split_code, dtype=np.uint8), "g_edge_ptr": edge_ptr,
        "e_src": np.concatenate(src).astype(np.uint8), "e_tgt": np.concatenate(tgt).astype(np.uint8),
        "e_sgn": np.concatenate(sgn).astype(np.int8),
        "s_graph": np.arange(S, dtype=np.int64),
        "s_P": per_gene(np.stack([c[2][1] for c in cases]), 1.0, np.float32),
        "s_K": per_gene(np.stack([c[2][2] for c in cases]), 1.0, np.float32),
        "s_xmax": per_gene(res["xmax"], 1.0, np.float32),
        "s_n_fp": counts, "s_cons": res["cons"].astype(bool), "s_phase": np.asarray(phase, dtype=np.uint8),
        "s_ep_ptr": edge_ptr.copy(), "s_fp_ptr": np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64),
        "ep_T": np.concatenate(T).astype(np.float32), "ep_nh": np.concatenate(nh).astype(np.float32),
        "ep_F": np.concatenate(F).astype(np.float32),
        "fp_state": per_gene(res["state"].reshape(M, n), 0.0, np.float64),
        "fp_charpoly": per_gene(np.nan_to_num(res["charpoly"].reshape(M, n)), 0.0, np.float32),
        "fp_stab": res["stab"].astype(np.uint8), "fp_bidx": res["bidx"].astype(np.int8),
        "_sizes": np.array([S, int(n_edges.sum()), S, int(n_edges.sum()), M], dtype=np.int64),
    }


def run_whole_corpus(args):
    shard_dir = Path(args.out_dir) / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    final = shard_dir / f"shard_{args.shard:04d}.npz"
    if final.exists():
        print(f"{final} exists; skipped")
        return
    device = device_of(args.no_cuda)
    print(f"device {device}  shard {args.shard}  split {args.split}  cases {args.n_cases}  seed {args.seed}",
          flush=True)
    t0 = time.time()
    a = open_root_cache(args.corpus_cache)
    pools = {n: split_samples(a, n, args.split) for n in sorted({n for s in WHOLE_SHAPES for n in s})}
    cases = draw_whole_cases(a, pools, args.n_cases, args.n_cross, np.random.default_rng(args.seed))
    parts = []
    for b0 in range(0, len(cases), args.batch):
        batch = cases[b0:b0 + args.batch]
        parts.append(solve_whole_batch(batch, args.seed * 1_000_003 + b0, device))
        print(f"  solved {b0 + len(batch)}/{len(cases)}  {time.time() - t0:.0f} s", flush=True)
    res = {k: np.concatenate([p[k] for p in parts], axis=0) for k in RESULT_KEYS}
    arrays = whole_shard_arrays(a, cases, res, SPLIT_CODES[args.split])
    tmp = shard_dir / f"shard_{args.shard:04d}.part.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, final)
    n_fp = arrays["s_n_fp"]
    print(f"wrote {final}: {len(cases)} cases, {int(n_fp.sum())} fixed points, certified {arrays['s_cons'].mean():.1%}, "
          f"zero {int((n_fp == 0).sum())}, even {int(((n_fp % 2 == 0) & (n_fp > 0)).sum())}, above 16 "
          f"{int((n_fp > 16).sum())}, {(time.time() - t0) / len(cases):.3f} s per case")


# ---------------------------------------------------------------------------
# 4. Gap gene networks. Toggles: T 0.3, n 4, F 0.01 (x_off = F P / K far below T far below x_on = P / K);
#    weak edges T 0.8, n 3, F 0.15; Hb -| Kr, Hb -| Gt; Hb autoactivation F 2.5. K = 1 for every gene.
# ---------------------------------------------------------------------------
GAP_GENES = {"A": ("Hb", "Kr", "Gt", "Kni"), "B": ("Hb", "Kni", "Kr", "Gt")}
GAP_P = {"37pct": {"Hb": 3.0, "Kr": 2.5, "Gt": 2.0, "Kni": 2.0},     # Hb / Kr boundary, Bcd dominant
         "45pct": {"Hb": 2.0, "Kr": 2.5, "Gt": 2.0, "Kni": 2.5},     # Kr / Kni boundary, balanced
         "55pct": {"Hb": 2.0, "Kr": 2.0, "Gt": 3.0, "Kni": 3.5}}     # Kni / Gt domain, Cad dominant
GAP_POSITIONS = tuple(GAP_P)
_TOGGLE, _WEAK = (0.30, 4.0, 0.01), (0.80, 3.0, 0.15)
_HB_KR, _HB_GT, _HB_SELF = (0.60, 3.0, 0.01), (0.60, 3.0, 0.05), (0.60, 3.0, 2.5)
_GAP_SHARED = (("Hb", "Kni", -1, _TOGGLE), ("Kni", "Hb", -1, _TOGGLE), ("Kr", "Gt", -1, _TOGGLE),
               ("Gt", "Kr", -1, _TOGGLE), ("Hb", "Kr", -1, _HB_KR), ("Hb", "Gt", -1, _HB_GT),
               ("Hb", "Hb", 1, _HB_SELF))
GAP_EDGES = {"A": _GAP_SHARED + (("Kr", "Hb", -1, _WEAK), ("Kni", "Kr", -1, _WEAK)), "B": _GAP_SHARED}
GAP_SCFG = SolverConfig(seeds=(96, 128, 160, 192, 224, 256), rounds=12, newton_steps=200, tol=1e-12,
                        accept_tol=1e-9, eps_box=0.05, max_corners=256, confirm=True)
GAP_AUDIT = replace(GAP_SCFG, seeds=tuple(4 * s for s in GAP_SCFG.seeds), rounds=6)


def gap_gene_network(model, position):
    """(adj, P, K, T, nh, F) of a gap gene model at an AP position."""
    genes = GAP_GENES[model]
    idx = {g: i for i, g in enumerate(genes)}
    P = np.array([GAP_P[position][g] for g in genes], dtype=np.float64)
    K = np.full(len(genes), 1.0, dtype=np.float64)
    adj = np.zeros((len(genes), len(genes)), dtype=np.float32)
    T, nh, F = (np.ones((len(genes), len(genes)), dtype=np.float64) for _ in range(3))
    for src, tgt, sign, (t, n, f) in GAP_EDGES[model]:
        adj[idx[src], idx[tgt]] = sign
        T[idx[src], idx[tgt]], nh[idx[src], idx[tgt]], F[idx[src], idx[tgt]] = t, n, f
    return adj, P, K, T, nh, F


def run_gap_gene(args):
    device = device_of(args.no_cuda)
    names = ("stable-node", "stable-spiral", "unstable-node", "unstable-spiral", "saddle", "non-hyperbolic")
    for m in (("A", "B") if args.model == "both" else (args.model,)):
        genes = GAP_GENES[m]
        print(f"\nModel {m} {genes}")
        rows = new_rows()
        for pos in GAP_POSITIONS:
            system = gap_gene_network(m, pos)
            fps, stab, cons, res = solve_case(*system, 42, device, GAP_SCFG)
            _, _, cons_audit, audit = solve_case(*system, 7, device, GAP_AUDIT)
            k = fps.shape[0]
            cert = cons and cons_audit and k == int(audit["counts"][0])
            P, K = system[1], system[2]
            print(f"  {pos}: {k} fixed points ({int((stab <= 1).sum())} stable), Brouwer sum {int(res['bsum'][0])}, "
                  f"audit {int(audit['counts'][0])}, certified {cert}")
            for j in range(k):
                on = [genes[g] for g in range(len(genes)) if fps[j, g] > 0.5 * P[g] / K[g]]
                print(f"    FP{j + 1} [{names[stab[j]]}]: ON={on}  x={[f'{v:.3f}' for v in fps[j]]}")
            add_case(rows, system, fps, stab, cert, (-1, -1))
        save_cases(Path(args.out_base) / f"gap_gene_model_{m.lower()}", rows, len(genes),
                   {"generator": "compositions gap_gene", "model": m, "gene_order": list(genes),
                    "ap_positions": list(GAP_POSITIONS)})


# ---------------------------------------------------------------------------
# 5. Command line
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Composed GRNs with every fixed point")
    sub = ap.add_subparsers(dest="command", required=True)

    def drawn(p, default_cases):
        p.add_argument("--corpus_cache", required=True, help="Corpus A cache directory")
        p.add_argument("--out_dir", required=True)
        p.add_argument("--split", required=True, choices=sorted(SPLIT_CODES), help="Corpus A topology split")
        p.add_argument("--n_cases", type=int, default=default_cases)
        p.add_argument("--n_cross", type=int, default=2, help="cross edges per SCC pair")
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--no_cuda", action="store_true")

    p = sub.add_parser("pair", help="SCC_A -> SCC_B evaluation dataset")
    drawn(p, 500)
    p.add_argument("--na", type=int, required=True)
    p.add_argument("--nb", type=int, required=True)
    p = sub.add_parser("dag", help="evaluation dataset on a DAG of SCCs")
    drawn(p, 500)
    p.add_argument("--sizes", type=int, nargs="+", required=True, help="genes per SCC, topological order")
    p.add_argument("--edges", nargs="+", required=True, help="DAG edges i-j, i < j")
    p = sub.add_parser("whole_corpus", help="one shard of the whole-network corpus")
    drawn(p, 2000)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--batch", type=int, default=250, help="cases per solve_draws call")
    p = sub.add_parser("gap_gene", help="gap gene datasets")
    p.add_argument("--out_base", required=True)
    p.add_argument("--model", choices=("A", "B", "both"), default="both")
    p.add_argument("--no_cuda", action="store_true")
    args = ap.parse_args(argv)
    {"pair": run_pair, "dag": run_dag, "whole_corpus": run_whole_corpus, "gap_gene": run_gap_gene}[args.command](args)


if __name__ == "__main__":
    main()
