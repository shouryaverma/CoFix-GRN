"""Scores of the methods against the labels of composition datasets.

    python evaluate.py pipeline --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
        --eval_dir work/full/compositions/test_6p6 --refine_steps 0 \
        --out_csv logs/eval/ensemble/test_6p6_r0.csv
    python evaluate.py whole --ckpt release/baseline_whole_gnn.pt --eval_dir work/full/compositions/test_6p6 \
        --refine_steps 0 --out_csv logs/eval/whole/test_6p6_r0.csv
    python evaluate.py gap_gene --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
        --data_base work/full/real_grn --refine_steps 0 --out_json logs/eval/ensemble/gap_gene_r0.json
    python evaluate.py homotopy --data_root work/full/compositions --hc_root work/homotopy \
        --sets test_3p3 test_4p4 test_5p5 test_6p6 --max_cases 100 --out logs/homotopy/summary

A prediction recovers a ground-truth point when the two agree within tol decades in every gene; the
pairing is one-to-one (minimum-cost assignment that maximises the pairs within tol). Per case:
count_exact, fp_hits, fp_hd = fp_hits / n_gt, stable_acc (stability agreement of the pairs over
max(n_gt, n_pred)), stable_count_exact, fp_hits_random (as many random solver seeds as predicted
points, after refine_steps Newton steps on the full system). Pipeline rows add confidence (product
over the network calls of the probability of the decoded count) and n_calls. Every summary is given
on all cases and on the Brouwer-certified ones.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from assemble import Pipeline, SccNode, infer_scc
from compositions import GAP_GENES, GAP_POSITIONS
from data import CASE_KEYS, case_fixed_points, load_composition, n_cases
from model import load_scc_net, newton_refine
from solver import cluster_roots, make_seeds, prepare_params, root_properties

STABLE_CLASSES = (0, 1)
STAB_NAMES = ("stable-node", "stable-spiral", "unstable-node", "unstable-spiral", "saddle", "non-hyperbolic",
              "unknown")
_INFEASIBLE = 1e6       # larger than the summed cost of any set of feasible pairs


# ---------------------------------------------------------------------------
# 1. Metrics
# ---------------------------------------------------------------------------
def _log10(x):
    return np.log10(np.clip(np.asarray(x, dtype=np.float64), 1e-12, None))


def match_fixed_points(gt_fps, pred_fps, tol):
    """One-to-one pairs (i_gt, j_pred) whose L-infinity log10 distance is at most tol."""
    gt_fps, pred_fps = np.asarray(gt_fps), np.asarray(pred_fps)
    if gt_fps.shape[0] == 0 or pred_fps.shape[0] == 0:
        return []
    d = np.abs(_log10(gt_fps)[:, None, :] - _log10(pred_fps)[None, :, :]).max(axis=-1)
    rows, cols = linear_sum_assignment(np.where(d <= tol, d, _INFEASIBLE))
    return [(int(i), int(j)) for i, j in zip(rows, cols) if d[i, j] <= tol]


def _is_stable(s):
    return int(s) in STABLE_CLASSES


def case_metrics(pred_fps, pred_stab, gt_fps, gt_stab, tol):
    n_gt, n_pred = len(gt_fps), len(pred_fps)
    if len(pred_stab) != n_pred:
        raise ValueError("pred_fps and pred_stab differ in length")
    pairs = match_fixed_points(gt_fps, pred_fps, tol)
    agree = sum(_is_stable(gt_stab[i]) == _is_stable(pred_stab[j]) for i, j in pairs)
    denom = max(n_gt, n_pred)
    return {
        "n_gt": n_gt,
        "n_pred": n_pred,
        "count_exact": int(n_pred == n_gt),
        "set_exact": int(n_pred == n_gt == len(pairs)),
        "fp_hits": len(pairs),
        "fp_hd": len(pairs) / n_gt if n_gt else float("nan"),
        "stable_acc": agree / denom if denom else float("nan"),
        "stable_count_exact": int(sum(map(_is_stable, gt_stab)) == sum(map(_is_stable, pred_stab))),
    }


def random_seed_hits(adj, P, K, T, nh, F, n_points, steps, gt_fps, tol, gen, device):
    """Ground-truth points recovered by n_points solver seeds after `steps` Newton steps on the full system."""
    if n_points <= 0 or len(gt_fps) == 0:
        return 0
    par = {"P": np.asarray(P)[None], "K": np.asarray(K)[None], "adj": np.asarray(adj)[None],
           "T": np.asarray(T)[None], "nh": np.asarray(nh)[None], "F": np.asarray(F)[None]}
    p = prepare_params(par, 0.05, device)
    x = make_seeds(p, int(n_points), gen, 0)
    node_mask = torch.ones(1, x.shape[-1], dtype=torch.bool, device=x.device)
    x = newton_refine(x, p["P"], p["K"], p["xmax"], p["adj"], p["T"], p["nh"], p["F"], node_mask, steps)
    return len(match_fixed_points(gt_fps, x[0].cpu().numpy(), tol))


def summarize(rows):
    """Means over cases; fp_hd and fp_hd_random as total hits over total ground-truth points."""
    if not rows:
        return {"cases": 0}

    def mean(key):
        v = [float(r[key]) for r in rows if not np.isnan(float(r[key]))]
        return float(np.mean(v)) if v else float("nan")

    n_gt = sum(int(r["n_gt"]) for r in rows)
    out = {"cases": len(rows), "count_exact": mean("count_exact"),
           "fp_hd": sum(int(r["fp_hits"]) for r in rows) / n_gt if n_gt else float("nan"),
           "stable_acc": mean("stable_acc"), "stable_count_exact": mean("stable_count_exact")}
    if "set_exact" in rows[0]:
        out["set_exact"] = mean("set_exact")
    if "fp_hits_random" in rows[0]:
        out["fp_hd_random"] = sum(int(r["fp_hits_random"]) for r in rows) / n_gt if n_gt else float("nan")
    return out


# ---------------------------------------------------------------------------
# 2. Composition datasets: pipeline and whole-network baseline
# ---------------------------------------------------------------------------
def pick_device(no_cuda):
    return torch.device("cpu" if no_cuda or not torch.cuda.is_available() else "cuda")


def seeded_generator(device, seed):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return gen


def case_row(ds, i, fps, stab, args, gen, device):
    adj, P, K, T, nh, F = (ds[k][i] for k in CASE_KEYS)
    gt_fps, gt_stab = case_fixed_points(ds, i)
    row = {"case": i, "certified": int(ds["n_cert"][i]) if "n_cert" in ds else -1}
    row.update(case_metrics(fps, stab, gt_fps, gt_stab, args.hd_tol))
    row["fp_hits_random"] = random_seed_hits(adj, P, K, T, nh, F, row["n_pred"], args.refine_steps,
                                             gt_fps, args.hd_tol, gen, device)
    return row


def print_summary(name, s):
    if s["cases"] == 0:
        print(f"  {name:<10} no cases")
        return
    print(f"  {name:<10} cases {s['cases']:5d} | count_exact {s['count_exact']:.4f} | fp_hd {s['fp_hd']:.4f} "
          f"(random seeds {s['fp_hd_random']:.4f}) | stable_acc {s['stable_acc']:.4f} | "
          f"stable_count_exact {s['stable_count_exact']:.4f}")


def write_rows(rows, ds, args):
    """Per-case CSV and a JSON summary next to it."""
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary = {"all": summarize(rows)}
    if "n_cert" in ds:
        summary["certified"] = summarize([r for r in rows if r["certified"] == 1])
    summary["config"] = vars(args)
    for name in ("all", "certified"):
        if name in summary:
            print_summary(name, summary[name])
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(out_csv.with_suffix(".json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"wrote {out_csv} and {out_csv.with_suffix('.json')}")


def load_cases(args):
    ds = load_composition(args.eval_dir)
    N = n_cases(ds) if args.max_cases is None else min(n_cases(ds), args.max_cases)
    print(f"{args.eval_dir}: {N} cases, {int(ds['n_fp'][:N].sum())} ground-truth fixed points, "
          f"refine_steps {args.refine_steps}")
    return ds, N


def run_pipeline(args):
    device = pick_device(args.no_cuda)
    pipe = Pipeline(args.ckpts, device, args.refine_steps, verify_brouwer=not args.no_brouwer,
                    keep_converged=args.keep_converged, log_update=not args.update_x)
    ds, N = load_cases(args)
    gen = seeded_generator(device, args.baseline_seed)
    rows = []
    for i in range(N):
        out = pipe.predict(*(ds[k][i] for k in CASE_KEYS))
        row = case_row(ds, i, out["fps"], out["stab"], args, gen, device)
        row.update(confidence=out["confidence"], n_calls=out["n_calls"])
        rows.append(row)
    write_rows(rows, ds, args)


def predict_whole(model, adj, P, K, T, nh, F, refine_steps, device, verify_brouwer=True,
                  keep_converged=False, log_update=True):
    """(fps [k, n] float32, stab [k]) of the whole-network baseline: the whole GRN as one SCC."""
    n = int(np.asarray(P).shape[0])
    node = SccNode(scc_id=0, genes=list(range(n)), n=n, adj_intra=np.asarray(adj).copy(),
                   P=np.asarray(P).astype(np.float32), K=np.asarray(K).astype(np.float32),
                   T=np.asarray(T).astype(np.float32), nh=np.asarray(nh).astype(np.float32),
                   F=np.asarray(F).astype(np.float32))
    kept = infer_scc(node, np.ones(n, dtype=np.float32), model, device, refine_steps,
                     verify_brouwer=verify_brouwer, keep_converged=keep_converged, log_update=log_update)
    if not kept:
        return np.zeros((0, n), dtype=np.float32), np.zeros(0, dtype=np.int64)
    return np.stack([x for x, _, _ in kept]).astype(np.float32), np.array([s for _, s, _ in kept], dtype=np.int64)


def run_whole(args):
    device = pick_device(args.no_cuda)
    model = load_scc_net(args.ckpt, device)
    ds, N = load_cases(args)
    gen = seeded_generator(device, args.baseline_seed)
    rows = []
    for i in range(N):
        fps, stab = predict_whole(model, *(ds[k][i] for k in CASE_KEYS), args.refine_steps, device,
                                  verify_brouwer=not args.no_brouwer, keep_converged=args.keep_converged,
                                  log_update=not args.update_x)
        rows.append(case_row(ds, i, fps, stab, args, gen, device))
    write_rows(rows, ds, args)


# ---------------------------------------------------------------------------
# 3. Gap gene networks (compositions.py gap_gene): one case per AP position, so each model is one
#    qualitative test, not three independent ones
# ---------------------------------------------------------------------------
def _state_line(tag, j, x, s, genes, P, K):
    on = [genes[g] for g in range(len(genes)) if x[g] > 0.5 * P[g] / K[g]]   # ON above half of P / K
    return f"    {tag} FP{j + 1} [{STAB_NAMES[int(s)]}]: ON={on}  x={[f'{v:.3f}' for v in x]}"


def run_gap_gene(args):
    device = pick_device(args.no_cuda)
    pipe = Pipeline(args.ckpts, device, args.refine_steps, verify_brouwer=not args.no_brouwer,
                    keep_converged=args.keep_converged, log_update=not args.update_x)
    gen = seeded_generator(device, args.baseline_seed)
    out = {"config": vars(args), "models": {}}
    for m in (("A", "B") if args.model == "both" else (args.model,)):
        ds = load_composition(Path(args.data_base) / f"gap_gene_model_{m.lower()}")
        if n_cases(ds) != len(GAP_POSITIONS):
            raise RuntimeError(f"model {m}: {n_cases(ds)} cases for {len(GAP_POSITIONS)} AP positions")
        genes = GAP_GENES[m]
        print(f"\nModel {m} {genes}, refine_steps {args.refine_steps}\n"
              f"  {'AP pos':<8} {'cert':>4} {'GT':>3} {'Pred':>4} {'count':>5} {'fp_hd':>6} {'random':>6} "
              f"{'stab_acc':>8} {'stab_cnt':>8}")
        rows = []
        for i, ap in enumerate(GAP_POSITIONS):
            res = pipe.predict(*(ds[k][i] for k in CASE_KEYS))
            row = {"model": m, "ap_position": ap, **case_row(ds, i, res["fps"], res["stab"], args, gen, device)}
            rows.append(row)
            print(f"  {ap:<8} {row['certified']:>4} {row['n_gt']:>3} {row['n_pred']:>4} {row['count_exact']:>5} "
                  f"{row['fp_hd']:>6.3f} {row['fp_hits_random'] / max(row['n_gt'], 1):>6.3f} "
                  f"{row['stable_acc']:>8.3f} {row['stable_count_exact']:>8}")
            P, K = ds["P"][i], ds["K"][i]
            gt_fps, gt_stab = case_fixed_points(ds, i)
            for j, (x, s) in enumerate(zip(res["fps"], res["stab"])):
                print(_state_line("pred", j, x, s, genes, P, K))
            for j, (x, s) in enumerate(zip(gt_fps, gt_stab)):
                print(_state_line("GT  ", j, x, s, genes, P, K))
        s = summarize(rows)
        print(f"  model {m}: count_exact {s['count_exact']:.3f}  fp_hd {s['fp_hd']:.3f} (random seeds "
              f"{s['fp_hd_random']:.3f})  stable_acc {s['stable_acc']:.3f}  stable_count_exact "
              f"{s['stable_count_exact']:.3f}")
        out["models"][m] = {"rows": rows, "summary": s}
    path = Path(args.out_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {path}")


# ---------------------------------------------------------------------------
# 4. Homotopy continuation (homotopy/solve_hc.jl). Positive real roots (imaginary part below 1e-6
#    relative) are merged and classified like the labels; fp_hits_loose uses the roots with
#    imaginary part below 1e-3. A case whose mixed volume exceeded the path cap is unsolved and has
#    no points. extra = roots matching no label (the label solver missed them). Projected seconds:
#    measured when solved, mixed volume times the set's median seconds per path otherwise.
# ---------------------------------------------------------------------------
HC_KEYS = ("mixed_volume", "paths", "success", "diverged", "failed", "singular", "solved")
HC_FIELDS = ["set", "genes", "case", "certified", "solved", "mixed_volume", "paths", "success", "diverged",
             "failed", "singular", "seconds", "projected_seconds", "n_gt", "n_pred", "count_exact", "fp_hits",
             "fp_hits_loose", "stable_acc", "extra"]


def _merged(x, n):
    x = np.asarray(x, dtype=np.float64).reshape(-1, n)
    return cluster_roots(x) if x.shape[0] > 0 else x


def score_homotopy_set(name, ds_dir, hc_dir, max_cases, tol, device):
    ds = load_composition(ds_dir)
    n = ds["P"].shape[1]
    rows = []
    for i in range(min(n_cases(ds), max_cases)):
        f = hc_dir / f"case_{i:04d}.npz"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing: the homotopy run of {name} is incomplete")
        z = np.load(f)
        roots, loose = _merged(z["x"], n), _merged(z["x_loose"], n)
        par = {k: np.asarray(ds[k][i], dtype=np.float64)[None] for k in ("P", "K", "adj", "T", "nh", "F")}
        stab = root_properties([roots], prepare_params(par, 0.05, device))["stab"]
        gt_fps, gt_stab = case_fixed_points(ds, i)
        met = case_metrics(roots, stab, gt_fps, gt_stab, tol)
        rows.append({"set": name, "genes": n, "case": i, "certified": int(ds["n_cert"][i]) if "n_cert" in ds else -1,
                     **{k: int(z[k][0]) for k in HC_KEYS}, "seconds": float(z["seconds"][0]),
                     "projected_seconds": float("nan"), "n_gt": met["n_gt"], "n_pred": met["n_pred"],
                     "count_exact": met["count_exact"], "fp_hits": met["fp_hits"],
                     "fp_hits_loose": len(match_fixed_points(gt_fps, loose, tol)),
                     "stable_acc": met["stable_acc"], "extra": met["n_pred"] - met["fp_hits"]})
    solved = [r for r in rows if r["solved"] and r["paths"] > 0]
    sec_per_path = float(np.median([r["seconds"] / r["paths"] for r in solved])) if solved else float("nan")
    for r in rows:
        r["projected_seconds"] = r["seconds"] if r["solved"] else r["mixed_volume"] * sec_per_path
    return rows, sec_per_path


def homotopy_line(name, genes, subset, g, sec_per_path):
    if not g:
        return f"{name:<10} {genes:5d} {subset:<7} {0:5d}"
    nan = float("nan")
    n_gt = sum(r["n_gt"] for r in g)
    sa = [r["stable_acc"] for r in g if not np.isnan(r["stable_acc"])]
    sec = np.array([r["seconds"] for r in g if r["solved"]])
    proj = np.array([r["projected_seconds"] for r in g])
    paths = sum(r["paths"] for r in g)
    return (f"{name:<10} {genes:5d} {subset:<7} {len(g):5d} {np.mean([r['solved'] for r in g]):6.3f} "
            f"{np.mean([r['count_exact'] for r in g]):6.3f} {sum(r['fp_hits'] for r in g) / max(n_gt, 1):6.3f} "
            f"{sum(r['fp_hits_loose'] for r in g) / max(n_gt, 1):6.3f} {(np.mean(sa) if sa else nan):6.3f} "
            f"{sum(r['extra'] > 0 for r in g):5d} {(np.median(sec) if sec.size else nan):9.1f} "
            f"{(sec.mean() if sec.size else nan):9.1f} {1e3 * sec_per_path:7.2f} {np.median(proj):11.3g} "
            f"{proj.max():11.3g} {int(np.median([r['mixed_volume'] for r in g])):10d} "
            f"{(sum(r['diverged'] for r in g) / paths if paths else nan):6.3f} "
            f"{(sum(r['failed'] for r in g) / paths if paths else nan):6.3f}")


def run_homotopy(args):
    device = torch.device("cpu")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, rates = [], {}
    for s in args.sets:
        r, rates[s] = score_homotopy_set(s, str(Path(args.data_root) / s), Path(args.hc_root) / s,
                                         args.max_cases, args.hd_tol, device)
        rows += r
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=HC_FIELDS)
        w.writeheader()
        w.writerows(rows)
    lines = [f"{'set':<10} {'genes':>5} {'subset':<7} {'cases':>5} {'solved':>6} {'count':>6} {'fp_hd':>6} "
             f"{'fp_lse':>6} {'stab':>6} {'extra':>5} {'median s':>9} {'mean s':>9} {'ms/path':>7} "
             f"{'proj med s':>11} {'proj max s':>11} {'med paths':>10} {'diverg':>6} {'failed':>6}"]
    for s in args.sets:
        g = [r for r in rows if r["set"] == s]
        lines.append(homotopy_line(s, g[0]["genes"], "all", g, rates[s]))
        lines.append(homotopy_line(s, g[0]["genes"], "solved", [r for r in g if r["solved"]], rates[s]))
    lines.append("\nfp_lse: fp_hd with roots of imaginary part below 1e-3; extra: cases with a positive real root "
                 "that matches no label; diverg / failed: shares of tracked paths that diverged / failed; proj: "
                 "measured seconds, or mixed volume x ms/path for unsolved cases")
    with open(out.with_suffix(".txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------------------
# 5. Command line
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Scores against composition labels")
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--refine_steps", type=int, required=True, help="Newton steps per SCC (0: pure ML)")
        p.add_argument("--no_brouwer", action="store_true",
                       help="disable Brouwer-verified count selection when refine_steps > 0 (keep neural count head)")
        p.add_argument("--keep_converged", action="store_true",
                       help="keep all converged roots when refine_steps > 0 without the Brouwer index check")
        p.add_argument("--update_x", action="store_true",
                       help="update x instead of log x during Newton refinement")
        p.add_argument("--hd_tol", type=float, default=0.5, help="recovery tolerance in decades, every gene")
        p.add_argument("--baseline_seed", type=int, default=0)
        p.add_argument("--no_cuda", action="store_true")

    p = sub.add_parser("pipeline", help="unified SCC network (one model or an ensemble)")
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--max_cases", type=int, default=None)
    common(p)
    p = sub.add_parser("whole", help="whole-network baseline")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--max_cases", type=int, default=None)
    common(p)
    p = sub.add_parser("gap_gene", help="Drosophila gap gene networks")
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--data_base", required=True, help="directory with gap_gene_model_a/ and gap_gene_model_b/")
    p.add_argument("--model", choices=("A", "B", "both"), default="both")
    p.add_argument("--out_json", required=True)
    common(p)
    p = sub.add_parser("homotopy", help="homotopy continuation results")
    p.add_argument("--data_root", required=True)
    p.add_argument("--hc_root", required=True)
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--max_cases", type=int, default=100)
    p.add_argument("--hd_tol", type=float, default=0.5)
    p.add_argument("--out", required=True)

    args = ap.parse_args(argv)
    {"pipeline": run_pipeline, "whole": run_whole, "gap_gene": run_gap_gene, "homotopy": run_homotopy}[args.command](args)


if __name__ == "__main__":
    main()
