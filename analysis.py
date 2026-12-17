"""Bootstrap intervals, risk-controlled deferral of the count, and wall-clock time against the solver.

    python analysis.py bootstrap --log_root logs/eval --final ensemble --reference seed0 \
        --out logs/eval/bootstrap_ensemble_seed0.txt
    python analysis.py select --log_root logs/eval --runs seed0 seed1 seed2 ensemble --alphas 0.05 0.1 \
        --delta 0.1 --out logs/eval/select
    python analysis.py timing --root release/root_seed0.pt --forced release/forced_seed0.pt \
        --ensemble_root release/root_seed0.pt release/root_seed1.pt release/root_seed2.pt \
        --ensemble_forced release/forced_seed0.pt release/forced_seed1.pt release/forced_seed2.pt \
        --whole_ckpt release/whole.pt --data_root work/full/compositions \
        --sets test_3p3 test_4p4 test_5p5 test_6p6 --max_cases 100 --devices cuda cpu --out logs/timing/timing

bootstrap reads <log_root>/<run>/<set>_r<R>.csv (evaluate.py) for R = 0 and 15; cases are
resampled with replacement, every run with the same indices, so run differences are paired.

select: the count of a network is accepted when its confidence is at least a threshold, otherwise the
network goes to the solver. Learn then Test with Bonferroni over the fixed grid 0.95, 0.90, ..., 0.00:
H0 "P(count wrong | accepted) > alpha" is tested at each threshold with the exact binomial p-value at
level delta / len(GRID); the lowest rejected threshold is kept (none: defer everything). Calibration
set of each test set: cal_<shape>, generated like test_<shape> with other seeds. AURC is the mean
selective risk over all coverages of the test risk-coverage curve.

timing: every case solved on its own (batch 1). pipeline_r*: one model; ensemble_r*: three; R Newton
steps per SCC; the time covers decomposition, network calls and assembly. whole_r*: whole-network
baseline. solver_r8/32/128: one round of the label solver with that many random seeds;
solver_label: the label solver on the full system with another seed; solver_dag: the label solver SCC
by SCC along the DAG. CUDA times include synchronisation; every method and device solves the first
case --warmup times untimed. Rows already in <out>.csv are kept, so a killed run resumes.
"""
import argparse
import csv
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binom

from assemble import Pipeline, solve_dag
from data import case_fixed_points, load_composition, n_cases
from evaluate import case_metrics, predict_whole
from model import load_root_net
from solver import LABEL_CONFIG, SolverConfig, solve_draws

TRAIN_SHAPES = ("3p3", "2p4", "4p2")
UNSEEN_SHAPES = ("3p4", "4p3", "4p4", "3p5", "5p3", "4p5", "5p5", "6p6")


# ---------------------------------------------------------------------------
# 1. Bootstrap
# ---------------------------------------------------------------------------
BOOT_FIELDS = ("n_gt", "count_exact", "fp_hits", "fp_hits_random", "stable_acc", "stable_count_exact", "certified")


def load_boot_rows(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in BOOT_FIELDS}


def load_group(log_root, run, sets, R):
    parts = [load_boot_rows(os.path.join(log_root, run, f"{s}_r{R}.csv")) for s in sets]
    return {k: np.concatenate([p[k] for p in parts]) for k in BOOT_FIELDS}


def boot_stats(d, idx):
    """Metrics of every resample; idx [B, n] holds the cases of one resample per row."""
    ngt = np.maximum(d["n_gt"][idx].sum(1), 1.0)
    return {"count": d["count_exact"][idx].mean(1), "majority": (d["n_gt"][idx] == 1).mean(1),
            "fp_hd": d["fp_hits"][idx].sum(1) / ngt, "random": d["fp_hits_random"][idx].sum(1) / ngt,
            "stab_acc": np.nanmean(d["stable_acc"][idx], axis=1), "stab_cnt": d["stable_count_exact"][idx].mean(1)}


def bootstrap(runs, n_boot, rng, chunk=1000):
    n = runs[0]["n_gt"].shape[0]
    point = [{k: float(v[0]) for k, v in boot_stats(d, np.arange(n)[None]).items()} for d in runs]
    reps = [{k: [] for k in point[0]} for _ in runs]
    for start in range(0, n_boot, chunk):
        idx = rng.integers(0, n, (min(chunk, n_boot - start), n))
        for d, rep in zip(runs, reps):
            for k, v in boot_stats(d, idx).items():
                rep[k].append(v)
    return point, [{k: np.concatenate(v) for k, v in rep.items()} for rep in reps]


def ci(point, reps):
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return f"{point:6.3f} [{lo:6.3f},{hi:6.3f}]"


def run_bootstrap(args):
    rng = np.random.default_rng(args.seed)
    train = tuple("test_" + s for s in TRAIN_SHAPES)
    unseen = tuple("test_" + s for s in UNSEEN_SHAPES)
    groups = [(s, (s,)) for s in train + unseen] + [("pool_train", train), ("pool_unseen", unseen)]
    width = 23
    lines = [f"final {args.final}  reference {args.reference or '-'}  subset {args.subset}  "
             f"bootstrap {args.n_boot}, 95% percentile intervals"]
    for R in (0, 15):
        t1 = [f"\nR={R}  final run", f"{'set':<12} {'cases':>5} {'maj':>6} " + " ".join(
            f"{h:<{width}}" for h in ("count", "count-maj", "fp_hd", "fp_hd-rand", "stab_acc", "stab_cnt"))]
        t2 = [f"\nR={R}  {args.final} minus {args.reference}",
              f"{'set':<12} {'cases':>5} " + " ".join(f"{h:<{width}}" for h in ("d count", "d fp_hd", "d stab_acc"))]
        for name, sets in groups:
            runs = [load_group(args.log_root, args.final, sets, R)]
            if args.reference:
                runs.append(load_group(args.log_root, args.reference, sets, R))
                if not np.array_equal(runs[0]["n_gt"], runs[1]["n_gt"]):
                    raise RuntimeError(f"{name}: the runs did not evaluate the same cases")
            if args.subset == "certified":
                mask = runs[0]["certified"] == 1
                runs = [{k: v[mask] for k, v in d.items()} for d in runs]
            point, reps = bootstrap(runs, args.n_boot, rng)
            f, fr = point[0], reps[0]
            t1.append(f"{name:<12} {runs[0]['n_gt'].shape[0]:5d} {f['majority']:6.3f} " + " ".join(
                f"{c:<{width}}" for c in (
                    ci(f["count"], fr["count"]), ci(f["count"] - f["majority"], fr["count"] - fr["majority"]),
                    ci(f["fp_hd"], fr["fp_hd"]), ci(f["fp_hd"] - f["random"], fr["fp_hd"] - fr["random"]),
                    ci(f["stab_acc"], fr["stab_acc"]), ci(f["stab_cnt"], fr["stab_cnt"]))))
            if args.reference:
                r, rr = point[1], reps[1]
                t2.append(f"{name:<12} {runs[0]['n_gt'].shape[0]:5d} " + " ".join(f"{c:<{width}}" for c in (
                    ci(f["count"] - r["count"], fr["count"] - rr["count"]),
                    ci(f["fp_hd"] - r["fp_hd"], fr["fp_hd"] - rr["fp_hd"]),
                    ci(f["stab_acc"] - r["stab_acc"], fr["stab_acc"] - rr["stab_acc"]))))
        lines += t1 + (t2 if args.reference else [])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {args.out}")


# ---------------------------------------------------------------------------
# 2. Selective count
# ---------------------------------------------------------------------------
GRID = tuple(round(1.0 - 0.05 * k, 2) for k in range(1, 21))        # 0.95, 0.90, ..., 0.00


def load_scores(path):
    """(confidence [n], error [n] in {0, 1}) of a per-case CSV."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    return (np.array([float(r["confidence"]) for r in rows]),
            np.array([1 - int(r["count_exact"]) for r in rows], dtype=np.int64))


def ltt_threshold(conf, err, alpha, delta):
    """Lowest grid threshold whose H0 is rejected at level delta / len(GRID); inf when none is."""
    level = delta / len(GRID)
    rejected = []
    for lam in GRID:
        acc = conf >= lam
        n_acc = int(acc.sum())
        if n_acc and binom.cdf(int(err[acc].sum()), n_acc, alpha) <= level:
            rejected.append(lam)
    return min(rejected) if rejected else np.inf


def selective(conf, err, thr):
    """(coverage, selective risk, accepted, errors among accepted) at threshold thr."""
    acc = conf >= thr
    n_acc = int(acc.sum())
    n_err = int(err[acc].sum())
    return acc.mean(), (n_err / n_acc if n_acc else float("nan")), n_acc, n_err


def aurc(conf, err):
    order = np.argsort(-conf, kind="stable")
    return float(np.mean(np.cumsum(err[order]) / np.arange(1, conf.size + 1)))


def run_select(args):
    root = Path(args.log_root)
    lines = [f"selective count: Learn then Test, Bonferroni over {len(GRID)} thresholds "
             f"({GRID[0]:.2f} .. {GRID[-1]:.2f}), delta {args.delta}; risk = P(count wrong | accepted)",
             f"{'run':<9} {'R':>2} {'set':<12} {'alpha':>5} {'threshold':>10} {'cal cov':>7} {'cal risk':>8} "
             f"{'test cov':>8} {'test risk':>9} {'deferred':>8} {'accepted':>8}"]
    rank_lines = [f"\n{'run':<9} {'R':>2} {'set':<12} {'error':>7} {'AURC':>7}"]
    for run in args.runs:
        if not (root / run).is_dir():
            continue
        for R in (0, 15):
            for alpha in args.alphas:
                pooled = {"train": [0, 0, 0], "unseen": [0, 0, 0]}        # cases, accepted, errors
                for shape in TRAIN_SHAPES + UNSEEN_SHAPES:
                    cal_path = root / run / f"cal_{shape}_r{R}.csv"
                    test_path = root / run / f"test_{shape}_r{R}.csv"
                    if not (cal_path.exists() and test_path.exists()):
                        continue
                    cc, ce = load_scores(cal_path)
                    tc, te = load_scores(test_path)
                    thr = ltt_threshold(cc, ce, alpha, args.delta)
                    c_cov, c_risk, _, _ = selective(cc, ce, thr)
                    t_cov, t_risk, n_acc, n_err = selective(tc, te, thr)
                    pool = pooled["train" if shape in TRAIN_SHAPES else "unseen"]
                    pool[0] += tc.size
                    pool[1] += n_acc
                    pool[2] += n_err
                    lines.append(f"{run:<9} {R:>2} {'test_' + shape:<12} {alpha:5.2f} {thr:10.2f} {c_cov:7.3f} "
                                 f"{c_risk:8.3f} {t_cov:8.3f} {t_risk:9.3f} {1.0 - t_cov:8.3f} {n_acc:8d}")
                for name, (n, n_acc, n_err) in pooled.items():
                    if n:
                        lines.append(f"{run:<9} {R:>2} {'pool_' + name:<12} {alpha:5.2f} {'':>10} {'':>7} {'':>8} "
                                     f"{n_acc / n:8.3f} {(n_err / n_acc if n_acc else float('nan')):9.3f} "
                                     f"{1.0 - n_acc / n:8.3f} {n_acc:8d}")
            for shape in TRAIN_SHAPES + UNSEEN_SHAPES:
                test_path = root / run / f"test_{shape}_r{R}.csv"
                if test_path.exists():
                    tc, te = load_scores(test_path)
                    rank_lines.append(f"{run:<9} {R:>2} {'test_' + shape:<12} {te.mean():7.3f} {aurc(tc, te):7.4f}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines + rank_lines) + "\n"
    out.with_suffix(".txt").write_text(text)
    print(text)


# ---------------------------------------------------------------------------
# 3. Timing
# ---------------------------------------------------------------------------
SOLVER_BUDGETS = {"solver_r8": (8, 16), "solver_r32": (32, 32), "solver_r128": (128, 64)}
METHOD_ORDER = ("pipeline_r0", "pipeline_r15", "ensemble_r0", "ensemble_r15", "whole_r0", "whole_r15",
                "solver_r8", "solver_r32", "solver_r128", "solver_label", "solver_dag")
ML_METHODS = METHOD_ORDER[:6]
SPEED_REFERENCES = {"solver_label": ML_METHODS + ("solver_dag",), "solver_dag": ML_METHODS}
TIME_FIELDS = {"set": str, "genes": int, "case": int, "method": str, "device": str, "seconds": float,
               "n_gt": int, "n_pred": int, "count_exact": int, "fp_hits": int, "stable_acc": float}
HD_TOL = 0.5


def solver_round(n_rand, corners):
    """One round of the label solver with n_rand random seeds (solve_draws uses seeds[n - 2] // 2)."""
    return SolverConfig(seeds=(2 * n_rand,) * 11, rounds=1, newton_steps=60, tol=1e-12, accept_tol=1e-9,
                        eps_box=0.05, max_corners=corners, confirm=False)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(fn, device):
    sync(device)
    t0 = time.perf_counter()
    fps, stab = fn()
    sync(device)
    return fps, stab, time.perf_counter() - t0


def solver_points(scfg, case, seed, device):
    adj, P, K, T, nh, F = case
    n = P.shape[0]
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    res = solve_draws({"P": P[None], "K": K[None], "adj": adj[None], "T": T[None], "nh": nh[None],
                       "F": F[None]}, scfg, n, gen, device)
    k = int(res["counts"][0])
    return res["state"][:k].reshape(k, n), res["stab"][:k]


def dag_points(case, seed, device):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    fps, stab, _ = solve_dag(*case, LABEL_CONFIG, gen, device)
    return fps, stab


def pipeline_points(pipe, case):
    out = pipe.predict(*case, confidence=False)
    return out["fps"], out["stab"]


def build_methods(args):
    """{(method, device type): callable(case, case index) -> (fps, stab, seconds)}."""
    methods = {}
    for dev in (torch.device(d) for d in args.devices):
        for R in (0, 15):
            pipe = Pipeline([args.root], [args.forced], dev, R)
            methods[(f"pipeline_r{R}", dev.type)] = lambda c, i, p=pipe, d=dev: timed(lambda: pipeline_points(p, c), d)
            if args.ensemble_root:
                ens = Pipeline(args.ensemble_root, args.ensemble_forced, dev, R)
                methods[(f"ensemble_r{R}", dev.type)] = (
                    lambda c, i, p=ens, d=dev: timed(lambda: pipeline_points(p, c), d))
        if args.whole_ckpt:
            whole = load_root_net(args.whole_ckpt, dev)
            for R in (0, 15):
                methods[(f"whole_r{R}", dev.type)] = (
                    lambda c, i, w=whole, r=R, d=dev: timed(lambda: predict_whole(w, *c, r, d), d))
        for name, (n_rand, corners) in SOLVER_BUDGETS.items():
            methods[(name, dev.type)] = (lambda c, i, s=solver_round(n_rand, corners), d=dev:
                                         timed(lambda: solver_points(s, c, 20_000_003 + i, d), d))
        methods[("solver_label", dev.type)] = (
            lambda c, i, d=dev: timed(lambda: solver_points(LABEL_CONFIG, c, 10_000_019 + i, d), d))
        methods[("solver_dag", dev.type)] = lambda c, i, d=dev: timed(lambda: dag_points(c, 30_000_001 + i, d), d)
    return methods


def load_time_rows(path):
    """Complete rows of an earlier run; a row cut off by a kill fails to parse and is dropped."""
    if not path.exists():
        return []
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                rows.append({k: t(r[k]) for k, t in TIME_FIELDS.items()})
            except (TypeError, ValueError, KeyError):
                continue
    return rows


def time_summary(rows, devices):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["set"], r["method"], r["device"])].append(r)
    lines = [f"{'set':<10} {'genes':>5} {'method':<13} {'device':<6} {'cases':>5} {'median s':>10} "
             f"{'mean s':>10} {'count':>7} {'fp_hd':>7} {'fp_prec':>7} {'stab_acc':>8}"]
    medians = {}
    sets = list(dict.fromkeys(r["set"] for r in rows))
    for s in sets:
        for dev in devices:
            for m in METHOD_ORDER:
                g = groups.get((s, m, dev))
                if not g:
                    continue
                t = np.array([r["seconds"] for r in g])
                hits = sum(r["fp_hits"] for r in g)
                sa = [r["stable_acc"] for r in g if not np.isnan(r["stable_acc"])]
                medians[(s, m, dev)] = float(np.median(t))
                lines.append(f"{s:<10} {g[0]['genes']:5d} {m:<13} {dev:<6} {len(g):5d} {np.median(t):10.4f} "
                             f"{t.mean():10.4f} {np.mean([r['count_exact'] for r in g]):7.3f} "
                             f"{hits / max(sum(r['n_gt'] for r in g), 1):7.3f} "
                             f"{hits / max(sum(r['n_pred'] for r in g), 1):7.3f} "
                             f"{(np.mean(sa) if sa else float('nan')):8.3f}")
    for ref_m, compared in SPEED_REFERENCES.items():
        lines.append(f"\nmedian time of {ref_m} / median time of the method, same device")
        for s in sets:
            for dev in devices:
                ref = medians.get((s, ref_m, dev))
                if ref is not None:
                    lines.append(f"  {s:<10} {dev:<6} " + "  ".join(
                        f"{m} x{ref / medians[(s, m, dev)]:.1f}" for m in compared if (s, m, dev) in medians))
    return lines


def run_timing(args):
    if len(args.ensemble_root) != len(args.ensemble_forced):
        raise ValueError("--ensemble_root and --ensemble_forced need the same number of checkpoints")
    torch.set_num_threads(args.cpu_threads)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    methods = build_methods(args)
    datasets = {s: load_composition(str(Path(args.data_root) / s)) for s in args.sets}

    def case_arrays(ds, i):
        return tuple(np.asarray(ds[k][i], dtype=np.float64) for k in ("adj", "P", "K", "T", "nh", "F"))

    warm = case_arrays(datasets[args.sets[0]], 0)
    for fn in methods.values():
        for _ in range(args.warmup):
            fn(warm, 0)
    print(f"warmup done: {len(methods)} method-device pairs", flush=True)

    csv_path = out.with_suffix(".csv")
    rows = load_time_rows(csv_path)
    done = {(r["set"], r["case"], r["method"], r["device"]) for r in rows}
    if rows:
        print(f"resumed: {len(rows)} rows kept from {csv_path}", flush=True)
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(TIME_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
        fh.flush()
        for s in args.sets:
            ds = datasets[s]
            N = min(n_cases(ds), args.max_cases)
            for i in range(N):
                todo = [key for key in methods if (s, i) + key not in done]
                if todo:
                    case = case_arrays(ds, i)
                    gt_fps, gt_stab = case_fixed_points(ds, i)
                    for m, dev in todo:
                        fps, stab, sec = methods[(m, dev)](case, i)
                        met = case_metrics(np.asarray(fps), np.asarray(stab), gt_fps, gt_stab, HD_TOL)
                        row = {"set": s, "genes": int(case[1].shape[0]), "case": i, "method": m, "device": dev,
                               "seconds": sec, **{k: met[k] for k in ("n_gt", "n_pred", "count_exact", "fp_hits",
                                                                      "stable_acc")}}
                        writer.writerow(row)
                        rows.append(row)
                    fh.flush()
                if (i + 1) % 20 == 0:
                    print(f"{s}: {i + 1}/{N} cases", flush=True)
    lines = time_summary(rows, [torch.device(d).type for d in args.devices])
    with open(out.with_suffix(".txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {csv_path} and {out.with_suffix('.txt')}", flush=True)


# ---------------------------------------------------------------------------
# 4. Command line
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Intervals, deferral and timing")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("bootstrap")
    p.add_argument("--log_root", default="logs/eval")
    p.add_argument("--final", required=True, help="run directory under log_root")
    p.add_argument("--reference", default="", help="run to compare with")
    p.add_argument("--subset", default="all", choices=("all", "certified"))
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("select")
    p.add_argument("--log_root", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.1])
    p.add_argument("--delta", type=float, default=0.1)
    p.add_argument("--out", required=True)
    p = sub.add_parser("timing")
    p.add_argument("--root", required=True)
    p.add_argument("--forced", required=True)
    p.add_argument("--ensemble_root", nargs="*", default=[])
    p.add_argument("--ensemble_forced", nargs="*", default=[])
    p.add_argument("--whole_ckpt", default="")
    p.add_argument("--data_root", required=True)
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--max_cases", type=int, default=100)
    p.add_argument("--devices", nargs="+", default=["cuda", "cpu"], choices=["cuda", "cpu"])
    p.add_argument("--cpu_threads", type=int, default=1)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    {"bootstrap": run_bootstrap, "select": run_select, "timing": run_timing}[args.command](args)


if __name__ == "__main__":
    main()
