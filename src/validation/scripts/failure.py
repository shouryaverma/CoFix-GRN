"""Failure analysis of the biological validation: which ground-truth fixed points CoFix-GRN finds and
which it misses, against random starts with the same Newton budget.

    PYTHONPATH=$REPO python validation/scripts/failure.py run \
        --data_dir work/validation/racipe/all --networks krumsiek2011 shin2025 \
        --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
        --out_dir logs/validation/bio_validation_full/failure_v2/all --tols 0.5 0.1
    PYTHONPATH=$REPO python validation/scripts/failure.py plot \
        --out_dir logs/validation/bio_validation_full/failure_v2/all --tol 0.1
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
_REPO_DIR = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_DIR not in sys.path:
    sys.path.insert(0, _REPO_DIR)

import baselines  # noqa: E402
import evaluate  # noqa: E402
import validate  # noqa: E402
from data import CASE_KEYS, case_fixed_points, load_composition, n_cases  # noqa: E402
from evaluate import match_fixed_points, seeded_generator  # noqa: E402
from model import hill_jacobian  # noqa: E402
from network import torch_device  # noqa: E402
from solver import prepare_params  # noqa: E402

METHODS = ("raw", "gnn", "gnn_random")
LABELS = {"raw": "Pure ML (R=0)", "gnn": "CoFix-GRN (R=15)", "gnn_random": "Rnd Log-Newton DAG (16s, R=15)"}
STABLE = validate.STABLE
SIZE_BINS = ((1, 8, "1-8"), (9, 16, "9-16"), (17, 45, "17-45"), (46, 100, "46-100"), (101, 10 ** 9, ">100"))


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def spectrum(case, gt, device):
    """(unstable_dirs [m], margin [m]) of the ground-truth points from the exact Jacobian."""
    if not len(gt):
        return np.zeros(0, int), np.zeros(0)
    par = {k: np.asarray(v, dtype=np.float64)[None] for k, v in zip(CASE_KEYS, case)}
    p = prepare_params(par, 0.05, device)
    X = torch.as_tensor(gt, dtype=torch.float64, device=device)[None]
    J = hill_jacobian(X, p["P"], p["K"], p["adj"], p["T"], p["nh"], p["F"])[0].cpu().numpy()
    ev = np.linalg.eigvals(J)
    return (ev.real > 0).sum(axis=1), np.abs(ev.real).min(axis=1) / np.abs(ev).max(axis=1)


def random_points(case, n_seeds, steps, gen, device):
    """Converged roots of matched-budget 16-seed corner+random log-space relative Newton on a single SCC."""
    n = np.asarray(case[0]).shape[0]
    budget = int(n_seeds) if int(n_seeds) > 0 else 16
    pts = baselines.random_log_newton_batch(
        np.asarray(case[1], dtype=np.float64)[None],
        np.asarray(case[2], dtype=np.float64)[None],
        np.asarray(case[0], dtype=np.float64)[None],
        np.asarray(case[3], dtype=np.float64)[None],
        np.asarray(case[4], dtype=np.float64)[None],
        np.asarray(case[5], dtype=np.float64)[None],
        budget=budget, steps=steps, gen=gen, device=device,
    )[0]
    if not pts:
        return np.zeros((0, n), dtype=np.float64)
    return np.stack([x for x, _, _ in pts]).astype(np.float64)


def random_dag_points(case, dag_solver, n):
    """Converged roots of matched-budget 16-seed/SCC RandomLogNewtonDag along the condensation DAG."""
    try:
        fps, _ = dag_solver.predict(*case)
    except Exception:
        return np.zeros((0, n), dtype=np.float64)
    return np.asarray(fps, dtype=np.float64).reshape(-1, n)


def tag(tol):
    return f"{tol:g}"


def predicted(pipe, case, n):
    try:
        fps, stab = pipe.predict(*case)
    except validate.real_grn.TooManyCalls:
        return np.zeros((0, n)), np.zeros(0, int)
    return np.asarray(fps, dtype=np.float64).reshape(-1, n), np.asarray(stab)


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def run(args):
    device = torch_device(args.no_cuda)
    gen = seeded_generator(device, args.seed)
    base = validate.real_grn.RealPipeline(
        args.ckpts, device, args.refine_steps, args.max_calls,
        verify_brouwer=not args.no_brouwer, keep_converged=args.keep_converged,
        log_update=not args.update_x,
    )
    # Reuse the exact same loaded ensemble weights for R=0 to save GPU memory
    raw = validate.real_grn.RealPipeline.__new__(validate.real_grn.RealPipeline)
    raw.model, raw.recorder = base.model, base.recorder
    raw.device, raw.refine_steps, raw.max_calls = device, 0, args.max_calls
    raw.verify_brouwer, raw.keep_converged, raw.log_update, raw.calls = False, False, True, 0

    dag_rand = baselines.RandomLogNewtonDag(16, args.refine_steps, gen, device, max_calls=args.max_calls)
    tols = sorted(set(args.tols), reverse=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for net in args.networks:
        if (args.out_dir / f"{net}_models.csv").exists():
            print(f"{net}: present")
            continue
        d = args.data_dir / net
        ds = load_composition(d)
        n = json.loads((d / "meta.json").read_text())["n_genes"]
        cases = range(min(n_cases(ds), args.max_cases or 10 ** 9))
        points, models = [], []
        t0 = time.time()
        for i in cases:
            case = [ds[k][i] for k in CASE_KEYS]
            gt, gst = (np.asarray(a) for a in case_fixed_points(ds, i))
            gt = gt.reshape(-1, n)
            dirs, margin = spectrum(case, gt, device)
            out, cost = {}, {}
            t = time.time()
            out["raw"] = predicted(raw, case, n)[0]
            cost["raw"] = (time.time() - t, 0)
            t = time.time()
            out["gnn"] = predicted(base, case, n)[0]
            cost["gnn"] = (time.time() - t, len(out["gnn"]))
            t = time.time()
            out["gnn_random"] = random_dag_points(case, dag_rand, n)
            cost["gnn_random"] = (time.time() - t, 16)
            row = {"case": i, "n_gt": len(gt), "stable_gt": int(sum(int(s) in STABLE for s in gst))}
            for m in METHODS:
                row[f"n_pred_{m}"] = len(out[m])
                row[f"seconds_{m}"] = round(cost[m][0], 4)
                row[f"newton_starts_{m}"] = cost[m][1]
            found = {(m, tol): {a for a, _ in match_fixed_points(gt, out[m], tol)} for m in METHODS for tol in tols}
            for tol in tols:
                for m in METHODS:
                    row[f"found_{m}_{tag(tol)}"] = len(found[m, tol])
                row[f"count_exact_gnn_{tag(tol)}"] = int(len(out["gnn"]) == len(gt) == len(found["gnn", tol]))
                row[f"count_only_gnn_{tag(tol)}"] = int(len(out["gnn"]) == len(gt))
            models.append(row)
            for a in range(len(gt)):
                points.append({"case": i, "point": a, "stable": int(int(gst[a]) in STABLE),
                               "unstable_dirs": int(dirs[a]), "margin": float(margin[a]), "n_gt": len(gt),
                               **{f"found_{m}_{tag(tol)}": int(a in found[m, tol]) for m in METHODS
                                  for tol in tols}})
            if (i + 1) % 200 == 0:
                print(f"{net}: {i + 1}/{len(cases)} models ({time.time() - t0:.0f} s)", flush=True)
        write_csv(args.out_dir / f"{net}_points.csv", points)
        write_csv(args.out_dir / f"{net}_models.csv", models)
        print(f"{net}: wrote {len(models)} models, {len(points)} points ({time.time() - t0:.0f} s)", flush=True)


# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------
def read(path, tol):
    """Rows with found_<method> and count_exact_gnn taken at matching tolerance tol."""
    with open(path) as fh:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    key = f"found_gnn_{tag(tol)}"
    if rows and key not in rows[0]:
        if tol == 0.5 and "found_gnn" in rows[0]:
            return rows
        have = sorted({k.rsplit("_", 1)[1] for k in rows[0] if k.startswith("found_gnn_")})
        raise SystemExit(f"{path} has no results at tol {tol:g} (has: {', '.join(have) or '0.5'})")
    for r in rows:
        for m in METHODS:
            r[f"found_{m}"] = r[f"found_{m}_{tag(tol)}"]
        if f"count_exact_gnn_{tag(tol)}" in r:
            r["count_exact_gnn"] = r[f"count_exact_gnn_{tag(tol)}"]
        if f"count_only_gnn_{tag(tol)}" in r:
            r["count_only_gnn"] = r[f"count_only_gnn_{tag(tol)}"]
    return rows


def recall(points, method, mask=None, draws=1000, seed=0):
    """(recall, low, high): found / total over the selected points, bootstrapped over models."""
    sel = [p for p in points if mask is None or mask(p)]
    if not sel:
        return float("nan"), float("nan"), float("nan")
    cases = sorted({p["case"] for p in sel})
    idx = {c: j for j, c in enumerate(cases)}
    hit, tot = np.zeros(len(cases)), np.zeros(len(cases))
    for p in sel:
        hit[idx[p["case"]]] += p[f"found_{method}"]
        tot[idx[p["case"]]] += 1
    pick = np.random.default_rng(seed).integers(0, len(cases), (draws, len(cases)))
    boot = hit[pick].sum(axis=1) / np.maximum(tot[pick].sum(axis=1), 1)
    return float(hit.sum() / tot.sum()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import portraits as pt

    nets = sorted(p.name[:-len("_points.csv")] for p in args.out_dir.glob("*_points.csv"))
    if not nets:
        raise SystemExit(f"no *_points.csv in {args.out_dir}; run first")
    data = {n: (read(args.out_dir / f"{n}_points.csv", args.tol), read(args.out_dir / f"{n}_models.csv", args.tol))
            for n in nets}
    src, args.out_dir = args.out_dir, args.out_dir / f"tol_{tag(args.tol)}"
    args.out_dir.mkdir(exist_ok=True)
    names = {"krumsiek2011": "Myeloid (Krumsiek 2011)", "shin2025": "Colorectal (Shin 2025)"}
    colors = {"raw": "#9dc8f7", "gnn": pt.BLUE, "gnn_random": pt.GHOST}
    control = {"gnn_random"}
    summary = {}

    def bars(ax, groups, values, title):
        w = 0.8 / len(METHODS)
        for k, m in enumerate(METHODS):
            x = np.arange(len(groups)) + (k - (len(METHODS) - 1) / 2) * w
            v = np.array([values[g][m] for g in groups])
            ax.bar(x, v[:, 0], w * 0.92, color=colors[m], alpha=1.0,
                   hatch="///" if m in control else None, edgecolor="white", linewidth=0, label=LABELS[m])
            ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=pt.MUTED,
                        elinewidth=0.8, capsize=0)
        ax.set_xticks(range(len(groups)), groups)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, loc="left")
        ax.yaxis.grid(True, color=pt.GRID, lw=0.6)
        ax.set_axisbelow(True)

    # by class
    fig, axes = plt.subplots(1, len(nets), figsize=(3.6 * len(nets), 3.0), sharey=True, squeeze=False)
    for ax, net in zip(axes[0], nets):
        points = data[net][0]
        classes = {"stable": lambda p: p["unstable_dirs"] == 0,
                   "saddle\n(1 unstable)": lambda p: p["unstable_dirs"] == 1,
                   "2+ unstable": lambda p: p["unstable_dirs"] >= 2}
        vals = {g: {m: recall(points, m, f) for m in METHODS} for g, f in classes.items()}
        vals_all = {m: recall(points, m) for m in METHODS}
        summary[net] = {"recall_all": vals_all, "recall_by_class": {g.replace("\n", " "): v for g, v in vals.items()},
                        "points": len(points), "points_by_class": {g.replace("\n", " "): sum(f(p) for p in points)
                                                                   for g, f in classes.items()}}
        bars(ax, list(classes), vals, names.get(net, net))
        n_by = summary[net]["points_by_class"]
        ax.set_xticks(range(len(classes)), [f"{g}\nn = {n_by[g.replace(chr(10), ' ')]}" for g in classes])
        ax.set_xlabel("eigenvalues with Re λ > 0")
    axes[0, 0].set_ylabel("share of true fixed points found")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    pt.save(fig, args.out_dir / "fig_failure_by_class")

    # by size
    fig, axes = plt.subplots(1, len(nets), figsize=(3.6 * len(nets), 3.0), sharey=True, squeeze=False)
    for ax, net in zip(axes[0], nets):
        points = data[net][0]
        groups = [b for b in SIZE_BINS if any(b[0] <= p["n_gt"] <= b[1] for p in points)]
        vals = {b[2]: {m: recall(points, m, lambda p, b=b: b[0] <= p["n_gt"] <= b[1]) for m in METHODS}
                for b in groups}
        summary[net]["recall_by_model_size"] = vals
        summary[net]["models_by_size"] = {b[2]: sum(b[0] <= r["n_gt"] <= b[1] for r in data[net][1]) for b in groups}
        bars(ax, [b[2] for b in groups], vals, names.get(net, net))
        ax.set_xlabel("fixed points of the model")
    axes[0, 0].set_ylabel("share of true fixed points found")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.05))
    pt.save(fig, args.out_dir / "fig_failure_by_size")

    # partial credit
    fig, axes = plt.subplots(1, len(nets), figsize=(3.6 * len(nets), 3.0), sharey=True, squeeze=False)
    grid = np.linspace(0, 1, 101)
    for ax, net in zip(axes[0], nets):
        models = data[net][1]
        for m in METHODS:
            share = np.array([r[f"found_{m}"] / r["n_gt"] for r in models])
            ax.plot(grid, [(share >= g).mean() for g in grid], color=colors[m], lw=1.8,
                    ls="--" if m in control else "-", label=LABELS[m])
        share = np.array([r["found_gnn"] / r["n_gt"] for r in models])
        exact = np.array([r["count_exact_gnn"] for r in models], dtype=bool)
        summary[net]["models"] = len(models)
        summary[net]["gnn_count_exact"] = float(exact.mean())
        if "count_only_gnn" in models[0]:
            summary[net]["gnn_count_only_exact"] = float(np.mean([r["count_only_gnn"] for r in models]))
        summary[net]["gnn_models_80pct_found_but_count_wrong"] = float(((share >= 0.8) & ~exact).mean())
        summary[net]["median_share_found"] = {m: float(np.median([r[f"found_{m}"] / r["n_gt"] for r in models]))
                                              for m in METHODS}
        ax.set_title(names.get(net, net), loc="left")
        ax.set_xlabel("share of the model's fixed points found, at least")
        ax.yaxis.grid(True, color=pt.GRID, lw=0.6)
    axes[0, 0].set_ylabel("share of models")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.05))
    pt.save(fig, args.out_dir / "fig_failure_partial")

    for net in nets:
        models = data[net][1]
        if "seconds_gnn" in models[0]:
            summary[net]["cost_median_per_model"] = {
                m: {"seconds": float(np.median([r[f"seconds_{m}"] for r in models])),
                    "newton_starts": float(np.median([r[f"newton_starts_{m}"] for r in models]))} for m in METHODS}
    summary["matching_tolerance_decades"] = args.tol
    summary["source"] = str(src)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"matching tolerance {args.tol:g} decades -> {args.out_dir}")
    for net in nets:
        s = summary[net]
        line = " | ".join(f"{m} {s['recall_all'][m][0]:.3f}" for m in METHODS)
        st = " | ".join(f"{m} {s['recall_by_class']['stable'][m][0]:.3f}" for m in METHODS)
        print(f"{net}: recall {line}\n{' ' * len(net)}  stable {st}\n{' ' * len(net)}  set exact "
              f"{s['gnn_count_exact']:.3f}, count exact {s.get('gnn_count_only_exact', float('nan')):.3f}, "
              f">=80% found not exact {s['gnn_models_80pct_found_but_count_wrong']:.3f}")


def update_random(args):
    """Refresh only the gnn_random columns in existing *_models.csv and *_points.csv using the fair
    matched-budget 16-seed/SCC RandomLogNewtonDag baseline without re-running raw/gnn."""
    device = torch_device(args.no_cuda)
    gen = seeded_generator(device, args.seed)
    dag_rand = baselines.RandomLogNewtonDag(16, args.refine_steps, gen, device, max_calls=args.max_calls)
    tols = sorted(set(args.tols), reverse=True)
    for net in args.networks:
        mpath = args.out_dir / f"{net}_models.csv"
        ppath = args.out_dir / f"{net}_points.csv"
        if not mpath.exists() or not ppath.exists():
            print(f"{net}: missing csvs in {args.out_dir}, skipping")
            continue
        with open(mpath) as fh:
            mrows = list(csv.DictReader(fh))
        with open(ppath) as fh:
            prows = list(csv.DictReader(fh))
        by_case = {}
        for pr in prows:
            by_case.setdefault(int(pr["case"]), []).append(pr)
        d = args.data_dir / net
        ds = load_composition(d)
        n = json.loads((d / "meta.json").read_text())["n_genes"]
        t0 = time.time()
        for idx, mr in enumerate(mrows):
            i = int(mr["case"])
            case = [ds[k][i] for k in CASE_KEYS]
            gt, _ = (np.asarray(a) for a in case_fixed_points(ds, i))
            gt = gt.reshape(-1, n)
            t = time.time()
            pts = random_dag_points(case, dag_rand, n)
            dt = time.time() - t
            mr["n_pred_gnn_random"] = len(pts)
            mr["seconds_gnn_random"] = round(dt, 4)
            mr["newton_starts_gnn_random"] = 16
            for tol in tols:
                hit = {a for a, _ in match_fixed_points(gt, pts, tol)}
                mr[f"found_gnn_random_{tag(tol)}"] = len(hit)
                for pr in by_case.get(i, ()):
                    pr[f"found_gnn_random_{tag(tol)}"] = int(int(pr["point"]) in hit)
            if (idx + 1) % 250 == 0:
                print(f"{net} update_random: {idx + 1}/{len(mrows)} ({time.time() - t0:.0f} s)", flush=True)
        write_csv(mpath, mrows)
        write_csv(ppath, prows)
        print(f"{net}: updated gnn_random for {len(mrows)} models ({time.time() - t0:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Failure analysis of the biological validation")
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data_dir", type=Path, required=True)
    r.add_argument("--networks", nargs="+", required=True)
    r.add_argument("--ckpts", nargs="+", required=True)
    r.add_argument("--out_dir", type=Path, required=True)
    r.add_argument("--refine_steps", type=int, default=15)
    r.add_argument("--no_brouwer", action="store_true")
    r.add_argument("--keep_converged", action="store_true")
    r.add_argument("--update_x", action="store_true")
    r.add_argument("--max_calls", type=int, default=20000)
    r.add_argument("--max_cases", type=int, default=0, help="0: all")
    r.add_argument("--tols", type=float, nargs="+", default=[0.5, 0.1, 0.01])
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--no_cuda", action="store_true")
    u = sub.add_parser("update_random")
    u.add_argument("--data_dir", type=Path, required=True)
    u.add_argument("--networks", nargs="+", required=True)
    u.add_argument("--out_dir", type=Path, required=True)
    u.add_argument("--refine_steps", type=int, default=15)
    u.add_argument("--max_calls", type=int, default=20000)
    u.add_argument("--tols", type=float, nargs="+", default=[0.5, 0.1])
    u.add_argument("--seed", type=int, default=0)
    u.add_argument("--no_cuda", action="store_true")
    p = sub.add_parser("plot")
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--tol", type=float, default=0.1)
    args = ap.parse_args()
    {"run": run, "update_random": update_random, "plot": plot}[args.command](args)


if __name__ == "__main__":
    main()
