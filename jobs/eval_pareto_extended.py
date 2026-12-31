"""Extended interleaved single-case GPU Pareto benchmark adding 128, 256, 512 random seeds (R=15 & R=60),
All Conv. (exact converged roots without parity fallback), Multi-Round GPU DAG Newton, and true
Interval Krawczyk DAG (validate.box_roots) across 100 cases per architecture.

Writes logs/eval_final/external/latency_pareto_v2.{json,csv} incrementally per target.

Usage:
    PYTHONPATH=$REPO/src:$REPO/src/validation/scripts python jobs/eval_pareto_extended.py
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "src" / "validation" / "scripts"))

import baselines  # noqa: E402
import real_grn  # noqa: E402
import solver  # noqa: E402
import validate  # noqa: E402
from assemble import assemble_global_fps, decompose_grn, walk_dag  # noqa: E402
from data import CASE_KEYS, EPS_BOX, case_fixed_points, load_composition, n_cases  # noqa: E402
from evaluate import case_metrics  # noqa: E402


def krawczyk_dag(adj, P, K, T, nh, F, device):
    """Exact GPU interval branch-and-prune Krawczyk certification along the condensation DAG."""
    adj, P, K, T, nh, F = (np.asarray(a, dtype=np.float64) for a in (adj, P, K, T, nh, F))
    dag = decompose_grn(adj, P, K, T, nh, F)

    def infer(scc, u):
        g = np.asarray(scc.genes)
        if scc.n == 1:
            i = int(g[0])
            return real_grn.one_gene_points(P[i] * float(u[0]), K[i], adj[i, i], T[i, i], nh[i, i], F[i, i])
        blk = np.ix_(g, g)
        par = {
            "P": (P[g] * u)[None], "K": K[g][None], "adj": adj[blk][None],
            "T": T[blk][None], "nh": nh[blk][None], "F": F[blk][None],
        }
        y, owner, _ = validate.box_roots(par, device)
        roots = [solver.cluster_roots(np.exp(y[owner == 0]))]
        pr = solver.root_properties(roots, solver.prepare_params(par, EPS_BOX, device))
        k = int(pr["counts"][0])
        st = np.asarray(pr["state"][:k], dtype=np.float64).reshape(k, scc.n)
        sb = np.asarray(pr["stab"][:k], dtype=np.int64)
        return [(st[j], int(sb[j]), 1.0) for j in range(k)]

    asm = assemble_global_fps(dag, walk_dag(dag, T, nh, F, infer, dtype=np.float64))
    return asm["fps"].astype(np.float64), asm["stab"].astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_cases", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--hd_tol", type=float, default=0.5)
    ap.add_argument("--out_json", type=Path, default=REPO / "logs/eval_final/external/latency_pareto_v2.json")
    ap.add_argument("--no_cuda", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda")
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)

    rel = REPO / "release"
    ckpts = [str(rel / f"ours_full_seed{i}.pt") for i in range(3)]

    p1_r0 = real_grn.RealPipeline([ckpts[0]], device, 0, max_calls=20000, verify_brouwer=True)
    p1_ac = real_grn.RealPipeline([ckpts[0]], device, 15, max_calls=20000, verify_brouwer=False, keep_converged=True)
    p1_r15 = real_grn.RealPipeline([ckpts[0]], device, 15, max_calls=20000, verify_brouwer=True)
    p3_r0 = real_grn.RealPipeline(ckpts, device, 0, max_calls=20000, verify_brouwer=True)
    p3_ac = real_grn.RealPipeline(ckpts, device, 15, max_calls=20000, verify_brouwer=False, keep_converged=True)
    p3_r15 = real_grn.RealPipeline(ckpts, device, 15, max_calls=20000, verify_brouwer=True)

    def mk_gen(s):
        g = torch.Generator(device=device)
        g.manual_seed(s)
        return g

    methods = [
        ("ours_1s_r0", lambda c, i: p1_r0.predict(*c)),
        ("ours_1s_r15_allconv", lambda c, i: p1_ac.predict(*c)),
        ("ours_1s_r15", lambda c, i: p1_r15.predict(*c)),
        ("ours_3s_r0", lambda c, i: p3_r0.predict(*c)),
        ("ours_3s_r15_allconv", lambda c, i: p3_ac.predict(*c)),
        ("ours_3s_r15", lambda c, i: p3_r15.predict(*c)),
        ("log_newton_whole_16", lambda c, i: baselines.predict_random_log_newton_whole(*c, 16, 15, mk_gen(3000 + i), device)),
        ("log_newton_dag_16", lambda c, i: baselines.RandomLogNewtonDag(16, 15, mk_gen(1000 + i), device).predict(*c)),
        ("log_newton_dag_64", lambda c, i: baselines.RandomLogNewtonDag(64, 15, mk_gen(2000 + i), device).predict(*c)),
        ("log_newton_dag_64_s200", lambda c, i: baselines.RandomLogNewtonDag(64, 200, mk_gen(2000 + i), device).predict(*c)),
        ("log_newton_dag_128", lambda c, i: baselines.RandomLogNewtonDag(128, 15, mk_gen(2100 + i), device).predict(*c)),
        ("log_newton_dag_256", lambda c, i: baselines.RandomLogNewtonDag(256, 15, mk_gen(2200 + i), device).predict(*c)),
        ("log_newton_dag_512", lambda c, i: baselines.RandomLogNewtonDag(512, 15, mk_gen(2300 + i), device).predict(*c)),
        ("log_newton_dag_512_s60", lambda c, i: baselines.RandomLogNewtonDag(512, 60, mk_gen(2300 + i), device).predict(*c)),
        ("ode_32ic", lambda c, i: baselines.ode_integrate_baseline(*c, mk_gen(4000 + i), device, n_ic=32, tau_max=50.0)),
        ("gpu_newton_dag_full", lambda c, i: baselines._solve_dag_with_1g(*c, solver.LABEL_CONFIG, mk_gen(5000 + i), device)),
        ("krawczyk_dag", lambda c, i: krawczyk_dag(*c, device)),
    ]

    comp = REPO / "work/full/compositions"
    targets = [
        ("test_6p6", comp / "test_6p6"),
        ("test_dag_diamond3333", comp / "test_dag_diamond3333"),
        ("test_scc10", REPO / "work/large_scc/benchmarks/test_scc10"),
        ("racipe_shin", REPO / "work/validation/racipe/all/shin2025"),
        ("test_3p3", comp / "test_3p3"),
        ("test_4p4", comp / "test_4p4"),
        ("test_5p5", comp / "test_5p5"),
    ]

    ds0 = load_composition(targets[0][1])
    c0 = tuple(np.asarray(ds0[k][0], dtype=np.float64) for k in CASE_KEYS)
    for _, fn in methods:
        for _ in range(args.warmup):
            fn(c0, 0)
    sync()
    print(f"warmup done ({len(methods)} methods on {device})", flush=True)

    stats = {}
    all_rows = []
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_json.with_suffix(".csv")
    if args.out_json.exists():
        prev = json.loads(args.out_json.read_text())
        stats = prev.get("stats", {})
    if out_csv.exists():
        with open(out_csv, newline="") as fh:
            all_rows = list(csv.DictReader(fh))

    for label, dpath in targets:
        if label in stats:
            print(f"skip {label} (already in {args.out_json})", flush=True)
            continue
        t_start = time.perf_counter()
        ds = load_composition(dpath)
        N = min(n_cases(ds), args.max_cases)
        per_m = {m: [] for m, _ in methods}
        for i in range(N):
            if (i + 1) % 25 == 0:
                print(f"  [{label}] {i+1}/{N} ({time.perf_counter()-t_start:.1f}s)", flush=True)
            c = tuple(np.asarray(ds[k][i], dtype=np.float64) for k in CASE_KEYS)
            gt_fps, gt_stab = case_fixed_points(ds, i)
            shift = i % len(methods)
            order = methods[shift:] + methods[:shift]
            for m, fn in order:
                sync()
                t0 = time.perf_counter()
                fps, stab = fn(c, i)
                sync()
                ms = (time.perf_counter() - t0) * 1000.0
                met = case_metrics(fps, stab, gt_fps, gt_stab, args.hd_tol)
                sc = baselines._stable_counts(fps, stab, gt_fps, gt_stab, args.hd_tol)
                rec = {
                    "target": label, "case": i, "method": m, "ms": ms,
                    "n_gt": met["n_gt"], "n_pred": met["n_pred"],
                    "count_exact": met["count_exact"], "set_exact": met["set_exact"],
                    "fp_hits": met["fp_hits"], "stable_acc": met["stable_acc"],
                    "stable_gt": sc["stable_gt"], "stable_hits": sc["stable_hits"],
                }
                per_m[m].append(rec)
                all_rows.append(rec)

        stats[label] = {}
        print(f"\n=== {label} (N={N}, {time.perf_counter()-t_start:.1f}s) ===", flush=True)
        for m, _ in methods:
            rs = per_m[m]
            t = np.array([r["ms"] for r in rs])
            ngt = sum(r["n_gt"] for r in rs)
            npred = sum(r["n_pred"] for r in rs)
            sgt = sum(r["stable_gt"] for r in rs)
            k3 = [r for r in rs if r["n_gt"] >= 3]
            ngt3 = sum(r["n_gt"] for r in k3)
            st = {
                "n": len(rs),
                "median_ms": float(np.median(t)),
                "mean_ms": float(np.mean(t)),
                "p25_ms": float(np.percentile(t, 25)),
                "p75_ms": float(np.percentile(t, 75)),
                "count_exact": float(np.mean([r["count_exact"] for r in rs])),
                "set_exact": float(np.mean([r["set_exact"] for r in rs])),
                "fp_hd": sum(r["fp_hits"] for r in rs) / max(ngt, 1),
                "precision": sum(r["fp_hits"] for r in rs) / max(npred, 1),
                "stable_acc": float(np.nanmean([r["stable_acc"] for r in rs])),
                "stable_recall": sum(r["stable_hits"] for r in rs) / max(sgt, 1),
                "n_k3": len(k3),
                "k3_count_exact": float(np.mean([r["count_exact"] for r in k3])) if k3 else float("nan"),
                "k3_set_exact": float(np.mean([r["set_exact"] for r in k3])) if k3 else float("nan"),
                "k3_fp_hd": sum(r["fp_hits"] for r in k3) / max(ngt3, 1) if k3 else float("nan"),
            }
            stats[label][m] = st
            print(f"  {m:<24} med={st['median_ms']:7.1f}ms | set={st['set_exact']:.3f} cnt={st['count_exact']:.3f} "
                  f"rec={st['fp_hd']:.3f} prec={st['precision']:.3f} srec={st['stable_recall']:.3f} | "
                  f"k3_set={st['k3_set_exact']:.3f}", flush=True)

        args.out_json.write_text(json.dumps({"device": str(device), "max_cases": args.max_cases, "stats": stats}, indent=2))
        with open(out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
    print(f"\nDONE -> {args.out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    main()
