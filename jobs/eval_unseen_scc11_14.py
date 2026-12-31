"""Build and evaluate strictly unseen isolated SCC benchmarks n = 11, 12, 13, 14 (500 interval-certified
circuits per size, 2,000 total) matching the exact protocol of work/large_scc/benchmarks/test_scc{7..10}.

    PYTHONPATH=$REPO python jobs/eval_unseen_scc11_14.py

Outputs:
  - work/large_scc/benchmarks/test_scc{11,12,13,14}/   (standard composition format, 100% interval-certified)
  - logs/eval_final/r15_verified/scc11_14_summary.json (all metrics, k>=3 subsets, 10k bootstrap CIs, tol=0.5 & 0.1)
  - paper/results/table_scc11_14.csv
"""
import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "src" / "validation" / "scripts"))

import baselines  # noqa: E402
import data  # noqa: E402
import evaluate  # noqa: E402
import solver  # noqa: E402
import topology  # noqa: E402
import validate  # noqa: E402
from assemble import Pipeline, decompose_grn, infer_scc_batch  # noqa: E402
from data import CASE_KEYS, EPS_BOX, case_fixed_points, load_composition, n_cases, save_composition  # noqa: E402
from evaluate import case_metrics, match_fixed_points, seeded_generator  # noqa: E402
from generate import sample_params  # noqa: E402
from jobs.build_unseen_scc_bench import apply_realistic_forcing  # noqa: E402
from model import load_scc_net  # noqa: E402


def certify_batch(par_slice, device):
    """Interval branch-and-prune Krawczyk certification + exact Jacobian properties."""
    y, owner, resolved = validate.box_roots(par_slice, device)
    B = par_slice["P"].shape[0]
    n = par_slice["P"].shape[1]
    roots = [solver.cluster_roots(np.exp(y[owner == b])) for b in range(B)]
    pr = solver.root_properties(roots, solver.prepare_params(par_slice, EPS_BOX, device))
    ends = np.cumsum(pr["counts"])
    out = []
    for b in range(B):
        sl = slice(ends[b] - pr["counts"][b], ends[b])
        fps = np.asarray(pr["state"][sl], dtype=np.float64).reshape(-1, n)
        stab = np.asarray(pr["stab"][sl], dtype=np.uint8)
        ok = bool(pr["cons"][b] and resolved[b] and len(fps) > 0)
        out.append((fps, stab, ok))
    return out


def build_scc_set(n, target_cases, out_dir, seed, device, batch_size=25):
    out_dir = Path(out_dir)
    if (out_dir / ".done").exists():
        ds = load_composition(out_dir)
        print(f"  skip {out_dir} (present: N={n_cases(ds)}, cert={100*ds['n_cert'].mean():.1f}%)", flush=True)
        return
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    pool = topology.sample_graphs(n, 250, set(), rng)
    signs = np.stack([g["sign"].astype(np.float64) for g in pool], axis=0)

    kept_par = {k: [] for k in CASE_KEYS}
    kept_fps, kept_stab, kept_nfp, kept_src = [], [], [], []
    drawn, dropped = 0, 0

    while len(kept_nfp) < target_cases:
        need = target_cases - len(kept_nfp)
        chunk = max(batch_size, min(need + 10, 100))
        picks = rng.integers(0, len(signs), size=chunk)
        adj = signs[picks]
        n0 = int(round(0.20 * chunk))
        par0 = sample_params(0, adj[:n0], rng) if n0 > 0 else None
        par1 = sample_params(1, adj[n0:], rng) if chunk - n0 > 0 else None
        if par0 is not None and par1 is not None:
            par = {k: np.concatenate([par0[k], par1[k]], axis=0) for k in par0}
        else:
            par = par0 if par0 is not None else par1
        perm = rng.permutation(chunk)
        par = {k: v[perm] for k, v in par.items()}
        picks = picks[perm]
        par = apply_realistic_forcing(par, rng, forced_frac=0.5, fanin2_frac=0.3)

        for start in range(0, chunk, batch_size):
            if len(kept_nfp) >= target_cases:
                break
            sl = slice(start, min(start + batch_size, chunk))
            sub = {k: v[sl] for k, v in par.items()}
            cert = certify_batch(sub, device)
            for j, (fps, stab, ok) in enumerate(cert):
                if len(kept_nfp) >= target_cases:
                    break
                drawn += 1
                if not ok:
                    dropped += 1
                    continue
                idx = start + j
                for k in CASE_KEYS:
                    kept_par[k].append(par[k][idx])
                kept_fps.append(fps)
                kept_stab.append(stab)
                kept_nfp.append(len(fps))
                kept_src.append(int(picks[idx]))

    ds_par = {k: np.stack(kept_par[k], axis=0) for k in CASE_KEYS}
    n_fp = np.asarray(kept_nfp, dtype=np.int32)
    n_cert = np.ones(len(kept_nfp), dtype=np.uint8)
    fp_state = np.concatenate(kept_fps, axis=0)
    fp_stab = np.concatenate(kept_stab, axis=0).astype(np.uint8)

    # Sanity-check ODE residuals
    ptr = np.concatenate([[0], np.cumsum(n_fp.astype(np.int64))[:-1]])
    worst = []
    for i in range(min(len(n_fp), 200)):
        k = int(n_fp[i])
        x = fp_state[ptr[i]:ptr[i] + k]
        adj_i = ds_par["adj"][i]
        gain = np.where(adj_i != 0, np.maximum(ds_par["F"][i], 1.0), 1.0).prod(axis=0)
        xmax = (1.0 + EPS_BOX) * ds_par["P"][i] / ds_par["K"][i] * gain
        r = data.ode_residual_numpy(x, ds_par["P"][i], ds_par["K"][i], xmax, adj_i,
                                    ds_par["T"][i], ds_par["nh"][i], ds_par["F"][i])
        worst.append(np.abs(r).max(axis=1))
    med_res = float(np.median(np.concatenate(worst)))
    assert med_res < 1e-6, f"high ODE residual {med_res}"

    ds = {
        "adj": ds_par["adj"].astype(np.float32),
        "P": ds_par["P"].astype(np.float64),
        "K": ds_par["K"].astype(np.float64),
        "T": ds_par["T"].astype(np.float64),
        "nh": ds_par["nh"].astype(np.float64),
        "F": ds_par["F"].astype(np.float64),
        "n_fp": n_fp,
        "n_cert": n_cert,
        "source": np.asarray(kept_src, dtype=np.int64),
        "fp_state": fp_state,
        "fp_stab": fp_stab,
    }
    meta = {
        "generator": "eval_unseen_scc11_14 interval_certified",
        "n": n, "n_cases": target_cases, "drawn": drawn, "dropped_uncert": dropped,
        "raw_cert_rate": (drawn - dropped) / max(drawn, 1),
        "split": "test", "seed": seed, "elapsed_s": time.perf_counter() - t0,
    }
    save_composition(out_dir, ds, meta=meta)
    (out_dir / ".done").touch()
    cnt_str = " ".join(f"{k}:{c}" for k, c in sorted(Counter(n_fp.tolist()).items())[:7])
    print(f"  built {out_dir}: N={target_cases} (drawn={drawn}, uncert={dropped}, rate={100*meta['raw_cert_rate']:.1f}%) "
          f"mean_k={n_fp.mean():.2f} k>=3={100*(n_fp>=3).mean():.1f}% med_res={med_res:.2e} "
          f"({meta['elapsed_s']:.1f}s) | {cnt_str}", flush=True)


def score_predictions(ds, preds, tols=(0.5, 0.1)):
    """Return per-case metric rows for each tolerance."""
    out = {tol: [] for tol in tols}
    N = n_cases(ds)
    for i in range(N):
        gt_fps, gt_stab = case_fixed_points(ds, i)
        p_fps, p_stab = preds[i]
        for tol in tols:
            m = case_metrics(p_fps, p_stab, gt_fps, gt_stab, tol)
            m["case"] = i
            out[tol].append(m)
    return out


def bootstrap_summary(rows, draws=10000, seed=0):
    rng = np.random.default_rng(seed)
    N = len(rows)
    if N == 0:
        return {}
    cnt = np.array([r["count_exact"] for r in rows], dtype=np.float64)
    se = np.array([r["set_exact"] for r in rows], dtype=np.float64)
    hits = np.array([r["fp_hits"] for r in rows], dtype=np.float64)
    ngt = np.array([r["n_gt"] for r in rows], dtype=np.float64)
    stab = np.array([r["stable_acc"] for r in rows], dtype=np.float64)
    maj = float(np.mean(ngt == 1))
    idx = rng.integers(0, N, (draws, N))

    def ci(arr):
        b = arr[idx].mean(axis=1)
        return float(arr.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    fp_b = hits[idx].sum(axis=1) / np.maximum(ngt[idx].sum(axis=1), 1.0)
    fp_v = float(hits.sum() / np.maximum(ngt.sum(), 1.0))
    c_v, c_lo, c_hi = ci(cnt)
    s_v, s_lo, s_hi = ci(se)
    st_v, st_lo, st_hi = ci(stab)
    return {
        "N": N, "majority": maj,
        "count": c_v, "count_lo": c_lo, "count_hi": c_hi,
        "set_exact": s_v, "set_exact_lo": s_lo, "set_exact_hi": s_hi,
        "fp_hd": fp_v, "fp_hd_lo": float(np.percentile(fp_b, 2.5)), "fp_hd_hi": float(np.percentile(fp_b, 97.5)),
        "stab_acc": st_v, "stab_acc_lo": st_lo, "stab_acc_hi": st_hi,
    }


def eval_pipeline_ds(ds, ckpts, refine_steps, device):
    pipe = Pipeline(ckpts, device, refine_steps=refine_steps, verify_brouwer=(refine_steps > 0))
    N = n_cases(ds)
    preds = []
    for i in range(N):
        case = [ds[k][i] for k in CASE_KEYS]
        out = pipe.predict(*case, confidence=False)
        preds.append((out["fps"], out["stab"]))
    return preds


def eval_whole_gnn_ds(ds, ckpt, refine_steps, device):
    net = load_scc_net(ckpt, device)
    N = n_cases(ds)
    preds = []
    for i in range(N):
        case = [ds[k][i] for k in CASE_KEYS]
        scc = decompose_grn(*case).sccs[0]
        pts = infer_scc_batch(scc, np.ones((1, scc.n), dtype=np.float32), net, device,
                              refine_steps, verify_brouwer=(refine_steps > 0))[0]
        if pts:
            fps = np.stack([p[0] for p in pts]).astype(np.float64)
            stab = np.array([int(p[1]) for p in pts], dtype=np.int64)
        else:
            fps = np.zeros((0, scc.n), dtype=np.float64)
            stab = np.zeros(0, dtype=np.int64)
        preds.append((fps, stab))
    return preds


def eval_rnd_log_newton_ds(ds, budget, steps, device, batch_size=50):
    gen = seeded_generator(device, 0)
    N = n_cases(ds)
    n = ds["P"].shape[1]
    preds = []
    for start in range(0, N, batch_size):
        sl = slice(start, min(start + batch_size, N))
        res = baselines.random_log_newton_batch(
            ds["P"][sl], ds["K"][sl], ds["adj"][sl], ds["T"][sl], ds["nh"][sl], ds["F"][sl],
            budget=budget, steps=steps, gen=gen, device=device,
        )
        for pts in res:
            if pts:
                preds.append((np.stack([p[0] for p in pts]).astype(np.float64),
                              np.array([int(p[1]) for p in pts], dtype=np.int64)))
            else:
                preds.append((np.zeros((0, n), dtype=np.float64), np.zeros(0, dtype=np.int64)))
    return preds


def eval_ode_ds(ds, device, batch_size=50):
    gen = seeded_generator(device, 0)
    N = n_cases(ds)
    n = ds["P"].shape[1]
    preds = []
    for start in range(0, N, batch_size):
        sl = slice(start, min(start + batch_size, N))
        res = baselines.ode_integrate_batch(
            ds["P"][sl], ds["K"][sl], ds["adj"][sl], ds["T"][sl], ds["nh"][sl], ds["F"][sl],
            n_ic=32, gen=gen, device=device,
        )
        for pts in res:
            if pts:
                preds.append((np.stack([p[0] for p in pts]).astype(np.float64),
                              np.array([int(p[1]) for p in pts], dtype=np.int64)))
            else:
                preds.append((np.zeros((0, n), dtype=np.float64), np.zeros(0, dtype=np.int64)))
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench_root", type=Path, default=ROOT_DIR / "work" / "large_scc" / "benchmarks")
    ap.add_argument("--sizes", type=int, nargs="+", default=[11, 12, 13, 14])
    ap.add_argument("--n_cases", type=int, default=500)
    ap.add_argument("--no_cuda", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda")
    print(f"Running strictly unseen SCC 11*-14* benchmark on {device}", flush=True)

    # 1. Build 500 interval-certified cases per size
    for idx, n in enumerate(args.sizes):
        build_scc_set(n, args.n_cases, args.bench_root / f"test_scc{n}", seed=9100 + idx, device=device)

    # 2. Evaluate all methods on n = 11..14
    rel = ROOT_DIR / "release"
    full_ckpts = [str(rel / f"ours_full_seed{i}.pt") for i in range(3)]
    scratch_ckpts = [str(rel / f"ours_from_scratch_025x_seed{i}.pt") for i in range(3)]
    whole_ckpt = str(rel / "baseline_whole_gnn.pt")

    methods = [
        ("Ours (Full, R=0, 3-seed)", 0, lambda ds: eval_pipeline_ds(ds, full_ckpts, 0, device)),
        ("Ours (Full, R=15, 3-seed)", 15, lambda ds: eval_pipeline_ds(ds, full_ckpts, 15, device)),
        ("Ours (From-Scratch 0.25x, R=15, 3-seed)", 15, lambda ds: eval_pipeline_ds(ds, scratch_ckpts, 15, device)),
        ("Whole-Network GNN (R=0)", 0, lambda ds: eval_whole_gnn_ds(ds, whole_ckpt, 0, device)),
        ("Whole-Network GNN (R=15)", 15, lambda ds: eval_whole_gnn_ds(ds, whole_ckpt, 15, device)),
        ("Rnd Log-Newton DAG (16s, R=15)", 15, lambda ds: eval_rnd_log_newton_ds(ds, 16, 15, device)),
        ("Rnd Log-Newton DAG (16s, R=200)", 200, lambda ds: eval_rnd_log_newton_ds(ds, 16, 200, device)),
        ("Rnd Log-Newton DAG (64s, R=15)", 15, lambda ds: eval_rnd_log_newton_ds(ds, 64, 15, device)),
        ("Rnd Log-Newton DAG (64s, R=200)", 200, lambda ds: eval_rnd_log_newton_ds(ds, 64, 200, device)),
        ("ODE Integration (32-IC)", 0, lambda ds: eval_ode_ds(ds, device)),
    ]

    datasets = {n: load_composition(args.bench_root / f"test_scc{n}") for n in args.sizes}
    all_rows = {m[0]: {tol: {} for tol in (0.5, 0.1)} for m in methods}

    for mname, R, fn in methods:
        t0 = time.perf_counter()
        for n in args.sizes:
            preds = fn(datasets[n])
            scored = score_predictions(datasets[n], preds, tols=(0.5, 0.1))
            for tol in (0.5, 0.1):
                all_rows[mname][tol][n] = scored[tol]
        dt = time.perf_counter() - t0
        s11 = bootstrap_summary(all_rows[mname][0.5][11], draws=1000)
        s14 = bootstrap_summary(all_rows[mname][0.5][14], draws=1000)
        print(f"  {mname:40s} ({dt:5.1f}s) | n=11 cnt={s11['count']*100:4.1f}% pos={s11['fp_hd']*100:4.1f}% "
              f"| n=14 cnt={s14['count']*100:4.1f}% pos={s14['fp_hd']*100:4.1f}%", flush=True)

    # 3. Aggregate per-size AND grouped (SCC 11-12*, SCC 13-14*, SCC 11-14*)
    groups = [
        ("SCC 11*", [11]),
        ("SCC 12*", [12]),
        ("SCC 13*", [13]),
        ("SCC 14*", [14]),
        ("SCC 11-12*", [11, 12]),
        ("SCC 13-14*", [13, 14]),
        ("SCC 11-14*", [11, 12, 13, 14]),
    ]
    summary = {"tol_0.5": {}, "tol_0.1": {}, "metas": {}}
    for n in args.sizes:
        summary["metas"][str(n)] = json.loads((args.bench_root / f"test_scc{n}" / "meta.json").read_text())

    csv_rows = []
    for tol in (0.5, 0.1):
        tkey = f"tol_{tol}"
        for mname, R, _ in methods:
            summary[tkey][mname] = {}
            for gname, ns in groups:
                rows = [r for n in ns for r in all_rows[mname][tol][n]]
                rows_k3 = [r for r in rows if r["n_gt"] >= 3]
                st = bootstrap_summary(rows)
                st_k3 = bootstrap_summary(rows_k3)
                entry = {**st, "N_k3": len(rows_k3),
                         "count_k3": st_k3.get("count", float("nan")),
                         "set_exact_k3": st_k3.get("set_exact", float("nan")),
                         "fp_hd_k3": st_k3.get("fp_hd", float("nan")),
                         "stab_acc_k3": st_k3.get("stab_acc", float("nan"))}
                summary[tkey][mname][gname] = entry
                if tol == 0.5:
                    csv_rows.append({
                        "method": mname, "R": R, "benchmark": gname,
                        "N": entry["N"], "N_k3": entry["N_k3"],
                        "majority": f"{entry['majority']:.4f}",
                        "count": f"{entry['count']:.4f}",
                        "count_lo": f"{entry['count_lo']:.4f}",
                        "count_hi": f"{entry['count_hi']:.4f}",
                        "count_k3": f"{entry['count_k3']:.4f}",
                        "set_exact": f"{entry['set_exact']:.4f}",
                        "set_exact_lo": f"{entry['set_exact_lo']:.4f}",
                        "set_exact_hi": f"{entry['set_exact_hi']:.4f}",
                        "set_exact_k3": f"{entry['set_exact_k3']:.4f}",
                        "fp_hd": f"{entry['fp_hd']:.4f}",
                        "fp_hd_lo": f"{entry['fp_hd_lo']:.4f}",
                        "fp_hd_hi": f"{entry['fp_hd_hi']:.4f}",
                        "fp_hd_k3": f"{entry['fp_hd_k3']:.4f}",
                        "stab_acc": f"{entry['stab_acc']:.4f}",
                        "stab_acc_lo": f"{entry['stab_acc_lo']:.4f}",
                        "stab_acc_hi": f"{entry['stab_acc_hi']:.4f}",
                        "stab_acc_k3": f"{entry['stab_acc_k3']:.4f}",
                    })

    out_json = ROOT_DIR / "logs" / "eval_final" / "r15_verified" / "scc11_14_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))
    out_csv = ROOT_DIR / "paper" / "results" / "table_scc11_14.csv"
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"Wrote {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    main()
