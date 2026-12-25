"""Controlled SCC size sweep: SCC size against parameter distribution and multistability.

    PYTHONPATH=$REPO python validation/scripts/size_sweep.py synthetic \
        --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
        --out_dir logs/validation/bio_validation_full/size_sweep
    PYTHONPATH=$REPO python validation/scripts/size_sweep.py real \
        --data_dir work/validation/racipe/all --networks krumsiek2011 shin2025 \
        --table_cache_dir work/validation/racipe/_tables_all \
        --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
        --out_dir logs/validation/bio_validation_full/size_sweep
    PYTHONPATH=$REPO python validation/scripts/size_sweep.py plot \
        --out_dir logs/validation/bio_validation_full/size_sweep --tol 0.1
"""
import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
_REPO_DIR = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_DIR not in sys.path:
    sys.path.insert(0, _REPO_DIR)

import validate  # noqa: E402
from assemble import decompose_grn, infer_scc, infer_scc_batch  # noqa: E402
from data import CASE_KEYS, load_composition, n_cases  # noqa: E402
from evaluate import match_fixed_points, seeded_generator  # noqa: E402
from network import torch_device  # noqa: E402

STABLE = validate.STABLE
TRAIN_SIZES = (2, 8)               # unified CoFix-GRN full model trained on n = 2..8
TRAIN_PHASES = (0.30, 0.50)        # generate.PHASE_FRACS without the boundary phase


# ---------------------------------------------------------------------------
# Shared evaluation of one SCC call
# ---------------------------------------------------------------------------
def sub_case(scc, u):
    return [scc.adj_intra.astype(np.float64), (scc.P * u).astype(np.float64), scc.K.astype(np.float64),
            scc.T.astype(np.float64), scc.nh.astype(np.float64), scc.F.astype(np.float64)]


def as_arrays(points, n):
    return (np.asarray([p[0] for p in points], dtype=np.float64).reshape(-1, n),
            np.asarray([int(p[1]) for p in points], dtype=np.int64))


def score_call_outputs(scc, u, gt, gst, raw_pts, gnn_pts, args, gen, device, rnd_pts=None):
    """(call row, point rows) given precomputed raw (R=0), gnn (R=refine_steps), and optional rnd_pts."""
    import failure
    case = sub_case(scc, u)
    dirs, _ = failure.spectrum(case, gt, device)
    out = {"raw": as_arrays(raw_pts, scc.n), "gnn": as_arrays(gnn_pts, scc.n)}
    if rnd_pts is None:
        rnd = failure.random_points(case, 16, args.refine_steps, gen, device)
    else:
        rnd = as_arrays(rnd_pts, scc.n)[0]
    out["random"] = (rnd, np.zeros(len(rnd), dtype=np.int64))
    call = {"n": scc.n, "m": len(gt), "stable": int(sum(int(s) in STABLE for s in gst)),
            "k_raw": len(out["raw"][0]), "k_gnn": len(out["gnn"][0])}
    found = {}
    for tag in ("raw", "gnn", "random"):
        pairs = match_fixed_points(gt, out[tag][0], args.tol)
        found[tag] = {i for i, _ in pairs}
        call[f"found_{tag}"] = len(pairs)
        if tag != "random":
            wrong = sum((int(gst[i]) in STABLE) != (int(out[tag][1][j]) in STABLE) for i, j in pairs)
            call[f"exact_{tag}"] = int(len(out[tag][0]) == len(gt) == len(pairs) and wrong == 0)
            call[f"wrong_stability_{tag}"] = wrong
    raw = out["raw"][0]
    points = []
    for a in range(len(gt)):
        d = float(np.abs(np.log10(np.clip(raw, 1e-30, None))
                         - np.log10(np.clip(gt[a], 1e-30, None))).max(axis=1).min()) if len(raw) else float("nan")
        points.append({"n": scc.n, "m": len(gt), "stable": int(int(gst[a]) in STABLE),
                       "unstable_dirs": int(dirs[a]), "raw_distance": d,
                       **{f"found_{t}": int(a in found[t]) for t in ("raw", "gnn", "random")}})
    return call, points


def evaluate_call(scc, u, gt, gst, pipe, args, gen, device):
    raw_pts = infer_scc(scc, u, pipe.model, device, 0, verify_brouwer=False, keep_converged=False, log_update=True)
    gnn_pts = infer_scc(scc, u, pipe.model, device, args.refine_steps,
                        verify_brouwer=pipe.verify_brouwer, keep_converged=pipe.keep_converged,
                        log_update=pipe.log_update)
    return score_call_outputs(scc, u, gt, gst, raw_pts, gnn_pts, args, gen, device)


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def pipeline(args, device):
    return validate.real_grn.RealPipeline(
        args.ckpts, device, args.refine_steps, 20000,
        verify_brouwer=not args.no_brouwer, keep_converged=args.keep_converged,
        log_update=not args.update_x,
    )


# ---------------------------------------------------------------------------
# synthetic
# ---------------------------------------------------------------------------
def graphs(n, count, rng):
    import topology
    pool = topology.enumerate_exhaustive(n, set()) if n <= 3 else topology.sample_graphs(n, count, set(), rng)
    pick = rng.choice(len(pool), size=count, replace=len(pool) < count)
    return [pool[i]["sign"].astype(np.float64) for i in pick]


def training_params(sign, draws, rng):
    import generate
    phases = rng.choice(2, size=draws, p=np.array(TRAIN_PHASES) / sum(TRAIN_PHASES))
    out = []
    for ph in (0, 1):
        b = int((phases == ph).sum())
        if b:
            par = generate.sample_params(ph, np.repeat(sign[None], b, axis=0), rng)
            out += [[par[k][i] for k in CASE_KEYS] for i in range(b)]
    return out


def racipe_params(sign, draws, rng):
    import racipe
    n = sign.shape[0]
    net = SimpleNamespace(genes=[f"g{i}" for i in range(n)],
                          regulators=[[int(j) for j in np.flatnonzero(sign[:, i])] for i in range(n)],
                          signs=[[int(sign[j, i]) for j in np.flatnonzero(sign[:, i])] for i in range(n)])
    net.adjacency = lambda: sign.astype(np.int8)
    ranges = racipe.threshold_ranges(net, racipe.RACIPE, rng)
    raw_par, _ = racipe.sample_models(net, ranges, draws, racipe.RACIPE, rng)
    par, _ = racipe.change_units(raw_par)
    par["adj"] = par["adj"].astype(np.float64)
    return [[par[k][i] for k in CASE_KEYS] for i in range(draws)]


def run_synthetic(args):
    import portraits as pt
    device = torch_device(args.no_cuda)
    pipe, gen = pipeline(args, device), seeded_generator(device, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for regime, sampler in (("training", training_params), ("racipe", racipe_params)):
        src = f"synthetic_{regime}"
        cpath = args.out_dir / f"{src}_calls.csv"
        ppath = args.out_dir / f"{src}_points.csv"
        ncpath = args.out_dir / f"{src}_not_certified.json"
        calls, points, not_certified = [], [], {}
        done_sizes = set()
        if cpath.exists() and ppath.exists():
            with open(cpath) as fh:
                calls = list(csv.DictReader(fh))
            with open(ppath) as fh:
                points = list(csv.DictReader(fh))
            done_sizes = {int(float(r["n"])) for r in calls}
            if ncpath.exists():
                not_certified = {int(k): v for k, v in json.loads(ncpath.read_text()).items()}
        todo = [n for n in args.sizes if n not in done_sizes]
        if not todo:
            print(f"{src}: all requested sizes {args.sizes} present")
            continue
        rng = np.random.default_rng(args.seed + (0 if regime == "training" else 1) + (1000 if done_sizes else 0))
        t0 = time.time()
        for n in todo:
            cases = []
            for g, sign in enumerate(graphs(n, args.graphs, rng)):
                cases += [(g, c) for c in sampler(sign, args.draws, rng)]
            certified = []
            for s in range(0, len(cases), args.batch):
                certified += pt.certified([c for _, c in cases[s:s + args.batch]], device)
            dropped = 0
            for (g, case), (gt, gst, ok) in zip(cases, certified):
                if not ok or not len(gt):
                    dropped += 1
                    continue
                scc = decompose_grn(*case).sccs[0]
                assert scc.n == n, "a synthetic graph is one SCC"
                call, pts = evaluate_call(scc, np.ones(n), gt, gst, pipe, args, gen, device)
                calls.append({"source": src, "graph": g, **call})
                points += [{"source": src, **p} for p in pts]
            print(f"{src}: n = {n}, {len(cases) - dropped} calls, {dropped} not certified "
                  f"({time.time() - t0:.0f} s)", flush=True)
            not_certified[n] = dropped
        ncpath.write_text(json.dumps({str(k): v for k, v in sorted(not_certified.items())}))
        write_csv(cpath, calls)
        write_csv(ppath, points)


# ---------------------------------------------------------------------------
# real
# ---------------------------------------------------------------------------
def run_real(args):
    device = torch_device(args.no_cuda)
    pipe, gen = pipeline(args, device), seeded_generator(device, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for net in args.networks:
        if (args.out_dir / f"{net}_calls.csv").exists():
            print(f"{net}: present")
            continue
        ds = load_composition(args.data_dir / net)
        n_lim = min(n_cases(ds), args.max_cases or 10 ** 9)
        cases = [[ds[k][i] for k in CASE_KEYS] for i in range(n_lim)]
        tables = None
        if args.table_cache_dir is not None:
            tpath = args.table_cache_dir / f"{net}_tables.pkl"
            if tpath.exists():
                with open(tpath, "rb") as fh:
                    tables = pickle.load(fh)[:n_lim]
                print(f"{net}: loaded cached ground-truth tables from {tpath}", flush=True)
        if tables is None:
            tables = validate.solve_walk(cases, seeded_generator(device, args.seed), device, 20000)
        calls, points, t0 = [], [], time.time()
        for i, table in enumerate(tables):
            if table is None:
                continue
            dag = decompose_grn(*cases[i])
            by_sid = {}
            for (sid, ub), (pts, _) in table.items():
                scc = dag.sccs[sid]
                if scc.n < 2:
                    continue
                u = np.frombuffer(ub, dtype=np.float64).copy() if len(ub) == 8 * scc.n else \
                    np.frombuffer(ub, dtype=np.float32).astype(np.float64)
                by_sid.setdefault(sid, []).append((u, pts))
            for sid, entries in by_sid.items():
                scc = dag.sccs[sid]
                u_batch = np.stack([e[0] for e in entries])
                B = len(entries)
                raw_batch = infer_scc_batch(scc, u_batch, pipe.model, device, 0,
                                            verify_brouwer=False, keep_converged=False, log_update=True)
                gnn_batch = infer_scc_batch(scc, u_batch, pipe.model, device, args.refine_steps,
                                            verify_brouwer=pipe.verify_brouwer,
                                            keep_converged=pipe.keep_converged,
                                            log_update=pipe.log_update)
                import baselines
                rnd_batch = baselines.random_log_newton_batch(
                    scc.P[None, :].astype(np.float64) * u_batch,
                    np.repeat(scc.K[None, :].astype(np.float64), B, axis=0),
                    np.repeat(scc.adj_intra[None, :, :].astype(np.float64), B, axis=0),
                    np.repeat(scc.T[None, :, :].astype(np.float64), B, axis=0),
                    np.repeat(scc.nh[None, :, :].astype(np.float64), B, axis=0),
                    np.repeat(scc.F[None, :, :].astype(np.float64), B, axis=0),
                    budget=16, steps=args.refine_steps, gen=gen, device=device,
                )
                for (u, pts), raw_pts, gnn_pts, rnd_pts in zip(entries, raw_batch, gnn_batch, rnd_batch):
                    gt, gst = as_arrays(pts, scc.n)
                    call, prow = score_call_outputs(scc, u, gt, gst, raw_pts, gnn_pts, args, gen, device,
                                                    rnd_pts=rnd_pts)
                    calls.append({"source": net, "graph": i, **call})
                    points += [{"source": net, **p} for p in prow]
            if (i + 1) % 200 == 0:
                print(f"{net}: {i + 1}/{n_lim} models ({time.time() - t0:.0f} s)", flush=True)
        write_csv(args.out_dir / f"{net}_calls.csv", calls)
        write_csv(args.out_dir / f"{net}_points.csv", points)
        print(f"{net}: {len(calls)} SCC calls, {len(points)} points ({time.time() - t0:.0f} s)", flush=True)


# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------
def read(path):
    with open(path) as fh:
        return [{k: (v if k == "source" else float(v)) for k, v in r.items()} for r in csv.DictReader(fh)]


def share(points, key, draws=1000, seed=0):
    """(found / total, low, high), bootstrapped over points."""
    v = np.array([p[key] for p in points], dtype=float)
    if not len(v):
        return float("nan"), float("nan"), float("nan")
    boot = v[np.random.default_rng(seed).integers(0, len(v), (draws, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import portraits as pt

    srcs = sorted(p.name[:-len("_points.csv")] for p in args.out_dir.glob("*_points.csv"))
    if not srcs:
        raise SystemExit(f"no *_points.csv in {args.out_dir}")
    P = {s: read(args.out_dir / f"{s}_points.csv") for s in srcs}
    C = {s: read(args.out_dir / f"{s}_calls.csv") for s in srcs}
    synth = [s for s in ("synthetic_training", "synthetic_racipe") if s in srcs]
    real = [s for s in srcs if not s.startswith("synthetic")]
    color = {"synthetic_training": pt.BLUE, "synthetic_racipe": "#f47230"}
    label = {"synthetic_training": "random SCCs, training parameters",
             "synthetic_racipe": "random SCCs, RACIPE parameters",
             "krumsiek2011": "myeloid SCCs", "shin2025": "colorectal SCCs"}
    marker = {"krumsiek2011": "D", "shin2025": "s"}
    sizes = sorted({int(p["n"]) for s in srcs for p in P[s]})
    summary = {"matching_tolerance_decades": args.tol, "sources": {}}

    def shade(ax):
        ax.axvspan(TRAIN_SIZES[0] - 0.5, TRAIN_SIZES[1] + 0.5, color="#efefef", zorder=0)
        ax.text(TRAIN_SIZES[0] - 0.4, 1.02, f"training sizes (2-{TRAIN_SIZES[1]})",
                fontsize=7, color=pt.MUTED, va="bottom")
        ax.set_xticks(sizes)
        ax.set_xlim(min(sizes) - 0.5, max(sizes) + 0.5)
        ax.set_xlabel("SCC size (genes)")
        ax.yaxis.grid(True, color=pt.GRID, lw=0.6)
        ax.set_axisbelow(True)

    def series(ax, rows_by_n, key, c, ls="-", lab=None, mk="o", lw=1.8):
        xs = [n for n in sizes if rows_by_n.get(n)]
        v = np.array([share(rows_by_n[n], key) for n in xs])
        if not len(xs):
            return {}
        ax.plot(xs, v[:, 0], ls=ls, color=c, lw=lw, marker=mk, ms=4, label=lab, zorder=3)
        ax.fill_between(xs, v[:, 1], v[:, 2], color=c, alpha=0.15, lw=0, zorder=2)
        return {int(n): [float(a) for a in v[k]] for k, n in enumerate(xs)}

    def by_n(rows, cond=None):
        out = {}
        for r in rows:
            if cond is None or cond(r):
                out.setdefault(int(r["n"]), []).append(r)
        return out

    # 1. recall against size
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    for ax, (key, title) in zip(axes, (("found_gnn", "CoFix-GRN (R=15)"), ("found_raw", "Pure ML (R=0)"))):
        shade(ax)
        for s in synth:
            summary["sources"].setdefault(s, {})[key] = series(ax, by_n(P[s]), key, color[s], lab=label[s])
            if key == "found_gnn":
                summary["sources"][s]["found_random"] = series(ax, by_n(P[s]), "found_random", color[s], ls=":",
                                                               lab=f"{label[s]}: 16-seed random log-Newton",
                                                               mk="", lw=1.2)
        for s in real:
            g = by_n(P[s])
            for n, rows in g.items():
                v = share(rows, key)
                ax.errorbar([n], [v[0]], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt=marker.get(s, "^"), ms=7,
                            mfc=pt.INK, mec="white", ecolor=pt.INK, zorder=5,
                            label=label.get(s, s) if n == min(g) else None)
            summary["sources"].setdefault(s, {})[key] = {int(n): share(r, key) for n, r in g.items()}
        ax.set_ylim(0, 1.05)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("share of true fixed points found")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.02), fontsize=7)
    pt.save(fig, args.out_dir / "fig_size_recall")

    # 2. count
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for s in synth + real:
        g = by_n(C[s])
        xs = [n for n in sizes if g.get(n)]
        ratio = [sum(r["k_gnn"] for r in g[n]) / max(sum(r["m"] for r in g[n]), 1) for n in xs]
        exact = [share(g[n], "exact_gnn") for n in xs]
        style = dict(color=color.get(s, pt.INK), marker=marker.get(s, "o"), ms=5 if s in real else 4,
                     ls="-" if s in synth else "", label=label.get(s, s))
        axes[0].plot(xs, ratio, **style)
        axes[1].plot(xs, [e[0] for e in exact], **style)
        summary["sources"].setdefault(s, {})["gnn_count_over_true"] = dict(zip(map(int, xs), ratio))
        summary["sources"][s]["exact_gnn"] = {int(n): e for n, e in zip(xs, exact)}
    for ax in axes:
        shade(ax)
    axes[0].axhline(1.0, color=pt.MUTED, lw=0.8, ls="--")
    axes[0].set_ylabel("predicted count / true count")
    axes[1].set_ylabel("calls with the exact set\n(count, positions, stability)")
    axes[1].set_ylim(0, 1.05)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.02),
               fontsize=7)
    pt.save(fig, args.out_dir / "fig_size_count")

    # 3. raw position error
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for k, s in enumerate(synth + real):
        g = by_n(P[s])
        xs = [n for n in sizes if g.get(n)]
        q = np.array([np.nanpercentile([r["raw_distance"] for r in g[n]], (25, 50, 75)) for n in xs])
        off = (k - (len(synth + real) - 1) / 2) * 0.12
        ax.errorbar(np.array(xs) + off, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]],
                    fmt=marker.get(s, "o"), color=color.get(s, pt.INK), ms=4, label=label.get(s, s))
        summary["sources"].setdefault(s, {})["raw_distance_quartiles"] = {int(n): q[i].tolist() for i, n in enumerate(xs)}
    shade(ax)
    ax.set_yscale("log")
    ax.axhline(args.tol, color=pt.MUTED, lw=0.8, ls="--")
    ax.text(max(sizes) + 0.4, args.tol, "matching tolerance", fontsize=7, color=pt.MUTED, ha="right", va="bottom")
    ax.set_ylabel("Pure ML (R=0): distance of nearest slot\nto each true point (decades)")
    ax.legend(fontsize=7, loc="lower right")
    pt.save(fig, args.out_dir / "fig_size_position")

    # 4. by class
    classes = (("stable", lambda r: r["unstable_dirs"] == 0), ("saddle (1 unstable)", lambda r: r["unstable_dirs"] == 1),
               ("2+ unstable", lambda r: r["unstable_dirs"] >= 2))
    panels = synth + (["real"] if real else [])
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.2), sharey=True, squeeze=False)
    shades = ("#0e3d7e", "#257de0", "#9dc8f7")
    for ax, s in zip(axes[0], panels):
        rows = [p for r in real for p in P[r]] if s == "real" else P[s]
        for (name, f), c in zip(classes, shades):
            summary["sources"].setdefault(s, {})[f"found_gnn_{name}"] = series(ax, by_n(rows, f), "found_gnn", c, lab=name)
        shade(ax)
        ax.set_ylim(0, 1.05)
        ax.set_title("biological SCCs" if s == "real" else label[s], loc="left", fontsize=8)
    axes[0, 0].set_ylabel("share found, CoFix-GRN (R=15)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    pt.save(fig, args.out_dir / "fig_size_by_class")

    # 5. by number of fixed points, small against large SCCs
    bins = ((1, 1, "1"), (2, 3, "2-3"), (4, 7, "4-7"), (8, 16, "8-16"), (17, 10 ** 9, ">16"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.2), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], panels):
        rows = [p for r in real for p in P[r]] if s == "real" else P[s]
        for (lo, hi, c, lab) in ((2, 6, pt.BLUE, "SCC of 2-6 genes"), (7, 99, "#f47230", "SCC of 7+ genes")):
            xs, v = [], []
            for k, (a, b, name) in enumerate(bins):
                sel = [r for r in rows if lo <= r["n"] <= hi and a <= r["m"] <= b]
                if len(sel) >= 10:
                    xs.append(k)
                    v.append(share(sel, "found_gnn"))
            if xs:
                v = np.array(v)
                ax.plot(xs, v[:, 0], color=c, marker="o", ms=4, label=lab)
                ax.fill_between(xs, v[:, 1], v[:, 2], color=c, alpha=0.15, lw=0)
                summary["sources"].setdefault(s, {})[f"by_count_{lab}"] = {bins[x][2]: v[i].tolist() for i, x in enumerate(xs)}
        ax.set_xticks(range(len(bins)), [b[2] for b in bins])
        ax.set_xlabel("true fixed points in the SCC call")
        ax.set_ylim(0, 1.05)
        ax.yaxis.grid(True, color=pt.GRID, lw=0.6)
        ax.set_title("biological SCCs" if s == "real" else label[s], loc="left", fontsize=8)
    axes[0, 0].set_ylabel("share found, CoFix-GRN (R=15)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    pt.save(fig, args.out_dir / "fig_size_by_count")

    for s in srcs:
        summary["sources"].setdefault(s, {})["calls"] = len(C[s])
        summary["sources"][s]["points"] = len(P[s])
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for s in synth + real:
        g = by_n(P[s])
        print(f"{s:20s} " + "  ".join(f"n={n}: {share(g[n], 'found_raw')[0]:.2f}/{share(g[n], 'found_gnn')[0]:.2f}"
                                       f"/{share(g[n], 'found_random')[0]:.2f}" for n in sizes if g.get(n))
              + "   (Pure ML / CoFix-GRN / random)")


def main():
    ap = argparse.ArgumentParser(description="SCC size against parameter distribution")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("synthetic", "real"):
        r = sub.add_parser(name)
        r.add_argument("--ckpts", nargs="+", required=True)
        r.add_argument("--out_dir", type=Path, required=True)
        r.add_argument("--refine_steps", type=int, default=15)
        r.add_argument("--no_brouwer", action="store_true")
        r.add_argument("--keep_converged", action="store_true")
        r.add_argument("--update_x", action="store_true")
        r.add_argument("--tol", type=float, default=0.1, help="matching tolerance, decades in every gene")
        r.add_argument("--seed", type=int, default=0)
        r.add_argument("--no_cuda", action="store_true")
        if name == "synthetic":
            r.add_argument("--sizes", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8, 9, 10])
            r.add_argument("--graphs", type=int, default=60, help="topologies per size")
            r.add_argument("--draws", type=int, default=5, help="parameter draws per topology and distribution")
            r.add_argument("--batch", type=int, default=25, help="certified solves per batch")
        else:
            r.add_argument("--data_dir", type=Path, required=True)
            r.add_argument("--networks", nargs="+", required=True)
            r.add_argument("--table_cache_dir", type=Path, default=None)
            r.add_argument("--max_cases", type=int, default=0, help="0: all models")
    p = sub.add_parser("plot")
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--tol", type=float, default=0.1)
    args = ap.parse_args()
    {"synthetic": run_synthetic, "real": run_real, "plot": plot}[args.command](args)


if __name__ == "__main__":
    main()
