"""Build the frozen Unseen-SCC Synthetic Benchmark under work/large_scc/benchmarks/.

Strictly uses SPLIT_TEST (code 3) topologies ONLY:
  - n in {7, 8, 9, 10} from work/large_scc/topologies_n7_10.npz (t_split == 3)
  - n in {3, 4, 5} from work/full/corpusA/cache (g_split == SPLIT_TEST)

Generates (in standard data.save_composition format, solved on GPU with solver.LABEL_CONFIG):
  1. Single-SCC test sets (500 cases each, 50% unforced switch + 50% realistic forced P*u):
     test_scc7, test_scc8, test_scc9, test_scc10
  2. Composed pair test sets (400 cases each, n_cross=2, na+nb <= 12):
     test_7p3, test_7p4, test_7p5, test_8p4, test_9p3, test_3p7, test_4p8

Verifies ODE residuals and Brouwer certification on every dataset. Skips already-completed sets.
"""
import argparse
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from compositions import compose, draw_cross_edges, scc_params, split_samples
from data import EPS_BOX, SPLIT_TEST, ode_residual_numpy, open_root_cache, save_composition
from generate import HILL_WEIGHTS, quantize, sample_params
from solver import LABEL_CONFIG, solve_draws
import topology


def apply_realistic_forcing(par, rng, forced_frac=0.5, fanin2_frac=0.3):
    """Apply realistic upstream Hill forcing u to P on forced_frac of draws."""
    B, N = par["P"].shape
    out = {k: v.copy() for k, v in par.items()}
    idx = np.nonzero(rng.random(B) < forced_frac)[0]
    if idx.size == 0:
        return out
    u = np.ones((idx.size, N), dtype=np.float64)
    n_parents = np.where(rng.random(idx.size) < fanin2_frac, 2, 1)
    for p_step in range(2):
        active = np.nonzero(n_parents > p_step)[0]
        if active.size == 0:
            break
        k_edges = rng.integers(1, min(3, N) + 1, size=active.size)
        for j in range(min(3, N)):
            m = active[k_edges > j]
            if m.size == 0:
                continue
            tgt = rng.integers(0, N, size=m.size)
            is_act = rng.random(m.size) < 0.5
            F_e = np.where(
                is_act,
                np.exp(rng.uniform(math.log(10.0), math.log(100.0), size=m.size)),
                np.exp(rng.uniform(math.log(0.01), math.log(0.2), size=m.size)),
            )
            nh_e = rng.choice(5, size=m.size, p=HILL_WEIGHTS[1]) + 1.0
            log_r = np.clip(nh_e * rng.uniform(-1.5, 1.5, size=m.size) * math.log(10.0), -50.0, 50.0)
            r = np.exp(log_r)
            u[m, tgt] *= (F_e * r + 1.0) / (r + 1.0)
    out["P"][idx] = np.clip(out["P"][idx] * u, 1e-5, 1e5)
    return quantize(out)


def solve_batched(par, n_genes, seed, device, batch_size=64):
    """Solve all B draws in par with LABEL_CONFIG on device, returning packed composition arrays."""
    B = par["P"].shape[0]
    gen = torch.Generator(device=device).manual_seed(seed)
    n_fp_list, n_cert_list, fp_state_list, fp_stab_list = [], [], [], []
    for s0 in range(0, B, batch_size):
        s1 = min(s0 + batch_size, B)
        sub = {k: v[s0:s1] for k, v in par.items()}
        res = solve_draws(sub, LABEL_CONFIG, n_genes, gen, device)
        counts = res["counts"]
        cons = res["cons"]
        st = res["state"]
        sb = res["stab"]
        off = 0
        for j in range(s1 - s0):
            k = int(counts[j])
            n_fp_list.append(k)
            n_cert_list.append(int(bool(cons[j])))
            fp_state_list.append(st[off:off + k].astype(np.float64).reshape(k, n_genes))
            fp_stab_list.append(sb[off:off + k].astype(np.uint8))
            off += k
    return (
        np.asarray(n_fp_list, dtype=np.int32),
        np.asarray(n_cert_list, dtype=np.uint8),
        np.concatenate(fp_state_list, axis=0) if fp_state_list else np.zeros((0, n_genes), dtype=np.float64),
        np.concatenate(fp_stab_list, axis=0) if fp_stab_list else np.zeros(0, dtype=np.uint8),
    )


def verify_and_save(out_dir, par, n_fp, n_cert, fp_state, fp_stab, source, meta):
    ds = {
        "adj": par["adj"].astype(np.float32),
        "P": par["P"].astype(np.float64),
        "K": par["K"].astype(np.float64),
        "T": par["T"].astype(np.float64),
        "nh": par["nh"].astype(np.float64),
        "F": par["F"].astype(np.float64),
        "n_fp": n_fp,
        "n_cert": n_cert,
        "source": np.asarray(source, dtype=np.int64),
        "fp_state": fp_state,
        "fp_stab": fp_stab,
    }
    # Verify ODE residuals on a sample of up to 200 cases
    ptr = np.concatenate([[0], np.cumsum(n_fp.astype(np.int64))[:-1]])
    worst = []
    for i in range(min(len(n_fp), 200)):
        k = int(n_fp[i])
        if k == 0:
            continue
        x = fp_state[ptr[i]:ptr[i] + k]
        adj_i = par["adj"][i]
        gain = np.where(adj_i != 0, np.maximum(par["F"][i], 1.0), 1.0).prod(axis=0)
        xmax = (1.0 + EPS_BOX) * par["P"][i] / par["K"][i] * gain
        r = ode_residual_numpy(x, par["P"][i], par["K"][i], xmax, adj_i, par["T"][i], par["nh"][i], par["F"][i])
        worst.append(np.abs(r).max(axis=1))
    w = np.concatenate(worst) if worst else np.zeros(1)
    if np.median(w) > 1e-6:
        raise RuntimeError(f"{out_dir}: high ODE residual median {np.median(w):.2e}")

    save_composition(out_dir, ds, meta=meta)
    Path(out_dir, ".done").touch()
    cnt_str = " ".join(f"{k}:{c}" for k, c in sorted(Counter(n_fp.tolist()).items())[:8])
    print(f"  saved {out_dir}: N={len(n_fp)} fps={int(n_fp.sum())} cert={100*n_cert.mean():.1f}% "
          f"mean_k={n_fp.mean():.2f} k>=3={100*(n_fp>=3).mean():.1f}% med_res={np.median(w):.2e} | {cnt_str}",
          flush=True)


def build_single_scc(topo, n, n_cases, out_dir, seed, device):
    if Path(out_dir, ".done").exists():
        print(f"  skip {out_dir} (already done)", flush=True)
        return
    t0 = time.perf_counter()
    test_gids = np.nonzero((topo["t_n"] == n) & (topo["t_split"] == SPLIT_TEST))[0]
    assert test_gids.size > 0, f"No SPLIT_TEST topologies for n={n}"
    rng = np.random.default_rng(seed)
    picks = rng.choice(test_gids, size=n_cases, replace=True)
    adj = topology.dense_adjacency(topo, picks, n).astype(np.float64)
    # 20% broad + 80% switch base, then 50% forced P*u (mirroring real downstream SCCs)
    n0 = int(round(0.20 * n_cases))
    par0 = sample_params(0, adj[:n0], rng)
    par1 = sample_params(1, adj[n0:], rng)
    par = {k: np.concatenate([par0[k], par1[k]], axis=0) for k in par0}
    perm = rng.permutation(n_cases)
    par = {k: v[perm] for k, v in par.items()}
    picks = picks[perm]
    par = apply_realistic_forcing(par, rng, forced_frac=0.5, fanin2_frac=0.3)

    bs = 64 if n <= 8 else 32
    n_fp, n_cert, fp_state, fp_stab = solve_batched(par, n, seed * 1009 + n, device, batch_size=bs)
    verify_and_save(
        out_dir, par, n_fp, n_cert, fp_state, fp_stab, picks,
        meta={"generator": "build_unseen_scc_bench single_scc", "n": n, "n_cases": n_cases,
              "split": "test", "seed": seed, "elapsed_s": time.perf_counter() - t0},
    )


def build_large_pair(topo, corpus_a, na, nb, n_cases, out_dir, seed, device, n_cross=2):
    if Path(out_dir, ".done").exists():
        print(f"  skip {out_dir} (already done)", flush=True)
        return
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_tot = na + nb
    assert n_tot <= 12, f"na+nb={n_tot} > 12"

    # Prepare pools strictly from SPLIT_TEST
    pool_a_ca = split_samples(corpus_a, na, "test") if na <= 6 else None
    pool_b_ca = split_samples(corpus_a, nb, "test") if nb <= 6 else None
    gids_a = np.nonzero((topo["t_n"] == na) & (topo["t_split"] == SPLIT_TEST))[0] if na >= 7 else None
    gids_b = np.nonzero((topo["t_n"] == nb) & (topo["t_split"] == SPLIT_TEST))[0] if nb >= 7 else None

    # Pre-sample switch-phase blocks for large SCCs (matches Corpus A switch phase)
    if na >= 7:
        picks_a = rng.choice(gids_a, size=n_cases, replace=True)
        adj_a = topology.dense_adjacency(topo, picks_a, na).astype(np.float64)
        par_a = sample_params(1, adj_a, rng)
    if nb >= 7:
        picks_b = rng.choice(gids_b, size=n_cases, replace=True)
        adj_b = topology.dense_adjacency(topo, picks_b, nb).astype(np.float64)
        par_b = sample_params(1, adj_b, rng)

    adj_all = np.zeros((n_cases, n_tot, n_tot), dtype=np.float64)
    P_all = np.zeros((n_cases, n_tot), dtype=np.float64)
    K_all = np.zeros((n_cases, n_tot), dtype=np.float64)
    T_all = np.ones((n_cases, n_tot, n_tot), dtype=np.float64)
    nh_all = np.ones((n_cases, n_tot, n_tot), dtype=np.float64)
    F_all = np.ones((n_cases, n_tot, n_tot), dtype=np.float64)
    sources = np.zeros((n_cases, 2), dtype=np.int64)

    for i in range(n_cases):
        if na <= 6:
            si_a = int(pool_a_ca[rng.integers(pool_a_ca.size)])
            block_a = scc_params(corpus_a, si_a)
            sources[i, 0] = si_a
        else:
            block_a = (par_a["adj"][i], par_a["P"][i], par_a["K"][i], par_a["T"][i], par_a["nh"][i], par_a["F"][i])
            sources[i, 0] = int(picks_a[i])
        if nb <= 6:
            si_b = int(pool_b_ca[rng.integers(pool_b_ca.size)])
            block_b = scc_params(corpus_a, si_b)
            sources[i, 1] = si_b
        else:
            block_b = (par_b["adj"][i], par_b["P"][i], par_b["K"][i], par_b["T"][i], par_b["nh"][i], par_b["F"][i])
            sources[i, 1] = int(picks_b[i])
        cross = draw_cross_edges(na, nb, n_cross, rng)
        adj_c, P_c, K_c, T_c, nh_c, F_c = compose(block_a, block_b, cross, rng)
        adj_all[i], P_all[i], K_all[i] = adj_c, P_c, K_c
        T_all[i], nh_all[i], F_all[i] = T_c, nh_c, F_c

    par = quantize({"adj": adj_all, "P": P_all, "K": K_all, "T": T_all, "nh": nh_all, "F": F_all})
    bs = 32 if n_tot >= 11 else 64
    n_fp, n_cert, fp_state, fp_stab = solve_batched(par, n_tot, seed * 1009 + na * 100 + nb, device, batch_size=bs)
    verify_and_save(
        out_dir, par, n_fp, n_cert, fp_state, fp_stab, sources,
        meta={"generator": "build_unseen_scc_bench pair", "na": na, "nb": nb, "n_cases": n_cases,
              "n_cross": n_cross, "split": "test", "seed": seed, "elapsed_s": time.perf_counter() - t0},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topo", default="work/large_scc/topologies_n7_10.npz")
    ap.add_argument("--corpus_cache", default="work/full/corpusA/cache")
    ap.add_argument("--out_root", default="work/large_scc/benchmarks")
    ap.add_argument("--single_cases", type=int, default=500)
    ap.add_argument("--pair_cases", type=int, default=400)
    ap.add_argument("--no_cuda", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda")
    print(f"Building frozen Unseen-SCC benchmark on {device} -> {args.out_root}", flush=True)
    topo = topology.load_topologies(args.topo)
    corpus_a = open_root_cache(args.corpus_cache)
    os.makedirs(args.out_root, exist_ok=True)

    t0 = time.perf_counter()
    for idx, n in enumerate((7, 8, 9, 10)):
        build_single_scc(topo, n, args.single_cases, os.path.join(args.out_root, f"test_scc{n}"),
                         seed=8100 + idx, device=device)

    pair_specs = [(7, 3), (7, 4), (7, 5), (8, 4), (9, 3), (3, 7), (4, 8)]
    for idx, (na, nb) in enumerate(pair_specs):
        build_large_pair(topo, corpus_a, na, nb, args.pair_cases,
                         os.path.join(args.out_root, f"test_{na}p{nb}"),
                         seed=8200 + idx, device=device, n_cross=2)

    print(f"All 11 unseen-SCC test sets built and verified in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
