"""Aggregate evaluation outputs under logs/eval_final/ into the JSON summaries read by paper/figures.py.

Writes:
  - logs/eval_final/metadata/training_timings.json
  - logs/eval_final/metadata/active_yield_stats.json
  - logs/eval_final/metadata/coord_error_diagnosis.json
  - logs/eval_final/r15_verified/select_ltt_full.json
  - logs/eval_final/r15_verified/decoding_ablation/decoding_ablation_summary.json
  - logs/eval_final/r15_verified/from_scratch_3seed_bootstrap.json

Usage:
    PYTHONPATH=$PWD python jobs/aggregate_results.py
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

REPO = Path(__file__).resolve().parent.parent
for _p in (REPO / "src", REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analysis
import assemble
import data

N_BOOT = 10000
BOOT_SEED = 0
ALPHAS = (0.05, 0.10, 0.15, 0.20)
DELTA = 0.10

SYNTH_GROUPS = {
    "train": ("pairs_dags", ["test_3p3", "test_2p4", "test_4p2"]),
    "4p4": ("pairs_dags", ["test_4p4"]),
    "5p5": ("pairs_dags", ["test_5p5"]),
    "6p6": ("pairs_dags", ["test_6p6"]),
    "unseen": ("pairs_dags", ["test_3p4", "test_4p3", "test_4p4", "test_3p5",
                              "test_5p3", "test_4p5", "test_5p5", "test_6p6"]),
    "dags": ("pairs_dags", ["test_dag_chain333", "test_dag_chain444", "test_dag_chain3333",
                            "test_dag_fanout333", "test_dag_fanin333", "test_dag_diamond3333"]),
    "scc_7_8": ("unseen_scc", ["test_scc7", "test_scc8"]),
    "pairs_7_8": ("unseen_scc", ["test_7p3", "test_7p4", "test_7p5", "test_8p4", "test_3p7", "test_4p8"]),
    "scc_9_10": ("unseen_scc", ["test_scc9", "test_scc10"]),
    "9p3": ("unseen_scc", ["test_9p3"]),
}


def read_json(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")
    print(f"wrote {path}", flush=True)


def parse_timing(run_dir):
    run_dir = Path(run_dir)
    log_csv = run_dir / "log.csv"
    cfg_path = run_dir / "config.json"
    if not (log_csv.exists() and cfg_path.exists()):
        return None
    cfg = json.loads(cfg_path.read_text())
    with open(log_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    best_score, best_epoch = -1.0, 0
    steps = 0
    main_epochs = int(cfg.get("epochs", 0))
    spe = int(cfg.get("steps_per_epoch", 0))
    csteps = int(cfg.get("calib_steps", 0))
    for r in rows:
        ep = int(float(r["epoch"]))
        score = float(r["val/count_exact"]) + float(r["val/fp_recall"])
        if score > best_score:
            best_score, best_epoch = score, ep
        if r.get("train/steps"):
            steps += int(round(float(r["train/steps"])))
        else:
            steps += spe if ep <= main_epochs else csteps
    elapsed_file = run_dir / "elapsed_s.txt"
    if elapsed_file.exists():
        elapsed_s = int(round(float(elapsed_file.read_text().strip())))
    else:
        elapsed_s = max(0, int(round(os.path.getmtime(log_csv) - os.path.getmtime(cfg_path))))
    return {
        "elapsed_s": elapsed_s,
        "best_epoch": best_epoch,
        "best_score": round(best_score, 6),
        "total_steps": int(steps),
    }


def collect_timings(eval_root):
    out_path = eval_root / "metadata/training_timings.json"
    tim = read_json(out_path)
    for s in (0, 1, 2):
        ck_path = REPO / f"release/ours_uniform_n6_seed{s}.pt"
        if ck_path.exists():
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            cfg = ck["cfg"]
            key = f"ours_uniform_n6_seed{s}"
            prev = tim.get(key, {})
            tim[key] = {
                "elapsed_s": prev.get("elapsed_s"),
                "best_epoch": int(ck.get("epoch", 0)),
                "best_score": round(float(ck.get("best", 0.0)), 6),
                "total_steps": int(cfg["epochs"]) * int(cfg["steps_per_epoch"]),
            }
    abl_arms = ("random_n6", "active_n6", "active_ib_n6", "random_n8", "active_n8", "active_ib_n8", "active_n8_calib")
    for arm in abl_arms:
        for s in (0, 1, 2):
            rec = parse_timing(REPO / f"work/train/ours_{arm}_seed{s}")
            if rec is not None:
                tim[f"ours_{arm}_seed{s}"] = rec
    for kind in ("active", "random"):
        for s in (0, 1, 2):
            run_dir = REPO / f"work/active_025x/run_{kind}_seed{s}"
            rec = parse_timing(run_dir)
            if rec is not None:
                key = f"from_scratch_{kind}_025x_seed{s}"
                if kind == "active" and not (run_dir / "elapsed_s.txt").exists() and key in tim:
                    rec["elapsed_s"] = tim[key]["elapsed_s"]
                tim[key] = rec
    for s in (0, 1, 2):
        rec = parse_timing(REPO / f"work/train/ours_full_seed{s}")
        if rec is not None and f"unified_seed{s}" not in tim:
            tim[f"unified_seed{s}"] = rec
    write_json(out_path, tim)
    return tim


def merge_yields(metas):
    by_n = {}
    n_train = sum(int(m["n_train"]) for m in metas)
    n_val = sum(int(m.get("n_val", 0)) for m in metas)
    for m in metas:
        for nk, st in m.get("by_n", {}).items():
            cur = by_n.setdefault(nk, {"drawn": 0, "kept": 0, "fp_sum": 0.0, "k3_sum": 0.0,
                                       "score_s": 0.0, "solve_s": 0.0})
            kept = int(st["kept"])
            cur["drawn"] += int(st["drawn"])
            cur["kept"] += kept
            cur["fp_sum"] += float(st["mean_k"]) * kept
            cur["k3_sum"] += float(st["frac_k_ge_3"]) * kept
            cur["score_s"] += float(st.get("score_s", 0.0))
            cur["solve_s"] += float(st.get("solve_s", 0.0))
    out_n = {}
    for nk in sorted(by_n, key=int):
        c = by_n[nk]
        k = max(c["kept"], 1)
        out_n[nk] = {
            "drawn": c["drawn"],
            "kept": c["kept"],
            "mean_k": c["fp_sum"] / k,
            "frac_k_ge_3": c["k3_sum"] / k,
            "score_s": c["score_s"],
            "solve_s": c["solve_s"],
        }
    return {"n_train": n_train, "n_val": n_val, "by_n": out_n}


def collect_yields(eval_root):
    out_path = eval_root / "metadata/active_yield_stats.json"
    yld = read_json(out_path)
    act_work = REPO / "work/train/unified_active_data"
    mapping = {
        "n6_active_400k": act_work / "active_n6/cache/meta.json",
        "n6_random_400k": act_work / "random_n6/cache/meta.json",
        "n8_active_round1": act_work / "round1/cache/meta.json",
        "n8_active_round2": act_work / "round2/cache/meta.json",
        "n8_random_round1": act_work / "random_n8_round1/cache/meta.json",
        "n8_random_round2": act_work / "random_n8_round2/cache/meta.json",
        "from_scratch_active_025x": REPO / "work/active_025x/cache_active/meta.json",
        "from_scratch_random_025x": REPO / "work/active_025x/cache_random/meta.json",
    }
    for key, mp in mapping.items():
        if mp.exists():
            m = json.loads(mp.read_text())
            yld[key] = {"n_train": m["n_train"], "n_val": m.get("n_val", 0), "by_n": m["by_n"]}
    if "n8_active_round1" in yld and "n8_active_round2" in yld:
        yld["n8_active_matched"] = merge_yields([yld["n8_active_round1"], yld["n8_active_round2"]])
    if "n8_random_round1" in yld and "n8_random_round2" in yld:
        yld["n8_random_matched"] = merge_yields([yld["n8_random_round1"], yld["n8_random_round2"]])
    write_json(out_path, yld)
    return yld


def curve_points(conf, err, max_points=200):
    order = np.argsort(-conf, kind="stable")
    n = conf.size
    cov = np.arange(1, n + 1, dtype=np.float64) / float(n)
    risk = np.cumsum(err[order], dtype=np.float64) / np.arange(1, n + 1, dtype=np.float64)
    if n > max_points:
        idx = np.unique(np.round(np.linspace(0, n - 1, max_points)).astype(np.int64))
        cov, risk = cov[idx], risk[idx]
    return {"cov": cov.tolist(), "risk": risk.tolist()}


def score_ltt(eval_root):
    arms = (
        ("ours_uniform_n6", "ours_uniform_n6_ens"),
        ("ours_full", "ours_full_ens"),
        ("from_scratch_active_025x_ens", "from_scratch_active_025x_ens"),
        ("from_scratch_random_025x_ens", "from_scratch_random_025x_ens"),
    )
    out = {"alphas": list(ALPHAS), "delta": DELTA, "ltt": {}, "rc_curves": {}, "aurc": {}}
    for key, run_dir in arms:
        out["ltt"][key], out["rc_curves"][key], out["aurc"][key] = {}, {}, {}
        for R in (0, 15):
            rk = str(R)
            base = (eval_root / "r15_verified/pairs_dags" if R == 15 else eval_root / "pairs_dags") / run_dir
            if not base.is_dir():
                continue
            out["ltt"][key][rk] = {}
            for alpha in ALPHAS:
                ak = f"{alpha:.2f}"
                per_shape = {}
                pooled = {"train": [0, 0, 0], "unseen": [0, 0, 0]}
                for shape in analysis.TRAIN_SHAPES + analysis.UNSEEN_SHAPES:
                    cc, ce = analysis.load_scores(base / f"cal_{shape}_r{R}.csv")
                    tc, te = analysis.load_scores(base / f"test_{shape}_r{R}.csv")
                    thr = analysis.ltt_threshold(cc, ce, alpha, DELTA)
                    c_cov, c_risk, _, _ = analysis.selective(cc, ce, thr)
                    t_cov, t_risk, n_acc, n_err = analysis.selective(tc, te, thr)
                    per_shape[shape] = {
                        "threshold": float(thr) if np.isfinite(thr) else None,
                        "cal_cov": float(c_cov),
                        "cal_risk": float(c_risk) if not np.isnan(c_risk) else None,
                        "test_cov": float(t_cov),
                        "test_risk": float(t_risk) if not np.isnan(t_risk) else None,
                        "accepted": int(n_acc),
                        "errors": int(n_err),
                        "n": int(tc.size),
                    }
                    pool = pooled["train" if shape in analysis.TRAIN_SHAPES else "unseen"]
                    pool[0] += int(tc.size)
                    pool[1] += int(n_acc)
                    pool[2] += int(n_err)
                entry = {"per_shape": per_shape}
                for pname, (n_tot, n_acc, n_err) in pooled.items():
                    entry[f"pool_{pname}"] = {
                        "cov": float(n_acc / n_tot) if n_tot else float("nan"),
                        "risk": float(n_err / n_acc) if n_acc else float("nan"),
                        "accepted": int(n_acc),
                        "errors": int(n_err),
                        "n": int(n_tot),
                    }
                out["ltt"][key][rk][ak] = entry

            out["rc_curves"][key][rk], out["aurc"][key][rk] = {}, {}
            for pname, shapes in (("train", analysis.TRAIN_SHAPES), ("unseen", analysis.UNSEEN_SHAPES)):
                confs, errs = [], []
                for shape in shapes:
                    tc, te = analysis.load_scores(base / f"test_{shape}_r{R}.csv")
                    confs.append(tc)
                    errs.append(te)
                c_all, e_all = np.concatenate(confs), np.concatenate(errs)
                out["rc_curves"][key][rk][pname] = curve_points(c_all, e_all)
                out["aurc"][key][rk][pname] = {"aurc": float(analysis.aurc(c_all, e_all)), "n": int(c_all.size)}
    write_json(eval_root / "r15_verified/select_ltt_full.json", out)
    return out


def summarize_csv(path, racipe=False):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    n = len(rows)
    ngt = sum(int(r["n_gt"]) for r in rows)
    npred = sum(int(r["n_pred"]) for r in rows)
    hits = sum(int(r["fp_hits"]) for r in rows)
    sa = [float(r["stable_acc"]) for r in rows if not np.isnan(float(r["stable_acc"]))]
    out = {
        "n": n,
        "count_exact": float(np.mean([int(r["count_exact"]) for r in rows])),
        "set_exact": float(np.mean([int(r["set_exact"]) for r in rows])),
        "fp_hd": float(hits / ngt) if ngt else float("nan"),
        "precision": float(hits / npred) if npred else float("nan"),
        "stable_acc": float(np.mean(sa)) if sa else float("nan"),
    }
    if racipe:
        sgt = sum(int(r["stable_gt"]) for r in rows)
        shits = sum(int(r["stable_hits"]) for r in rows)
        out["stable_recall"] = float(shits / sgt) if sgt else float("nan")
    return out


def summarize_decoding(eval_root):
    r15 = eval_root / "r15_verified"
    ddir = r15 / "decoding_ablation"
    paths = {
        "test_6p6": {
            "pure_ml_r0": eval_root / "pairs_dags/ours_full_ens/test_6p6_r0.csv",
            "update_x_r15": ddir / "test_6p6_update_x.csv",
            "log_newton_exact_stab_r15": ddir / "test_6p6_nobrouwer.csv",
            "log_newton_keep_converged_r15": ddir / "test_6p6_keep_converged.csv",
            "brouwer_verified_r15": r15 / "pairs_dags/ours_full_ens/test_6p6_r15.csv",
        },
        "test_scc10": {
            "pure_ml_r0": eval_root / "unseen_scc/ours_full_ens/test_scc10_r0.csv",
            "update_x_r15": ddir / "test_scc10_update_x.csv",
            "log_newton_exact_stab_r15": ddir / "test_scc10_nobrouwer.csv",
            "log_newton_keep_converged_r15": ddir / "test_scc10_keep_converged.csv",
            "brouwer_verified_r15": r15 / "unseen_scc/ours_full_ens/test_scc10_r15.csv",
        },
        "racipe_krumsiek": {
            "pure_ml_r0": eval_root / "bio_ops/racipe/ours_full_all_r0/krumsiek2011.csv",
            "update_x_r15": ddir / "racipe_update_x/krumsiek2011.csv",
            "log_newton_exact_stab_r15": ddir / "racipe_nobrouwer/krumsiek2011.csv",
            "log_newton_keep_converged_r15": ddir / "racipe_keep_converged/krumsiek2011.csv",
            "brouwer_verified_r15": r15 / "bio_ops/racipe/ours_full_all_r15/krumsiek2011.csv",
        },
        "racipe_shin": {
            "pure_ml_r0": eval_root / "bio_ops/racipe/ours_full_all_r0/shin2025.csv",
            "update_x_r15": ddir / "racipe_update_x/shin2025.csv",
            "log_newton_exact_stab_r15": ddir / "racipe_nobrouwer/shin2025.csv",
            "log_newton_keep_converged_r15": ddir / "racipe_keep_converged/shin2025.csv",
            "brouwer_verified_r15": r15 / "bio_ops/racipe/ours_full_all_r15/shin2025.csv",
        },
    }
    summary = {}
    for bench, rungs in paths.items():
        is_rac = bench.startswith("racipe_")
        summary[bench] = {k: summarize_csv(p, racipe=is_rac) for k, p in rungs.items()}
    write_json(ddir / "decoding_ablation_summary.json", summary)
    return summary


def load_real(eval_root, arm_tag, R, names):
    base = eval_root / "r15_verified" if R == 15 else eval_root
    d = base / f"bio_ops/real_grn/{arm_tag}_r{R}"
    out = {k: [] for k in analysis.BOOT_FIELDS}
    for nm in names:
        with open(d / f"{nm}.csv", newline="") as fh:
            for r in csv.DictReader(fh):
                for k in analysis.BOOT_FIELDS:
                    out[k].append(float(r[k]))
    return {k: np.array(v, dtype=np.float64) for k, v in out.items()}


def load_racipe(eval_root, arm_tag, subset, R, nets):
    base = eval_root / "r15_verified" if R == 15 else eval_root
    d = base / f"bio_ops/racipe/{arm_tag}_{subset}_r{R}"
    cols = ("count_exact", "set_exact", "fp_hits", "n_gt", "n_pred",
            "stable_hits", "stable_gt", "stable_pred", "pattern_hits", "patterns")
    out = {k: [] for k in cols}
    for net in nets:
        with open(d / f"{net}.csv", newline="") as fh:
            for r in csv.DictReader(fh):
                for k in cols:
                    out[k].append(float(r[k]))
    return {k: np.array(v, dtype=np.float64) for k, v in out.items()}


def racipe_stats(d, idx):
    ngt = np.maximum(d["n_gt"][idx].sum(1), 1.0)
    npred = np.maximum(d["n_pred"][idx].sum(1), 1.0)
    sgt = np.maximum(d["stable_gt"][idx].sum(1), 1.0)
    pats = np.maximum(d["patterns"][idx].sum(1), 1.0)
    return {
        "count": d["count_exact"][idx].mean(1),
        "set_exact": d["set_exact"][idx].mean(1),
        "recall": d["fp_hits"][idx].sum(1) / ngt,
        "precision": d["fp_hits"][idx].sum(1) / npred,
        "stable_recall": d["stable_hits"][idx].sum(1) / sgt,
        "pattern_recall": d["pattern_hits"][idx].sum(1) / pats,
    }


def boot_block(arr_map, pairs, stats_fn, metrics):
    single, delta = {}, {}
    arms = list(arr_map.keys())
    n = arr_map[arms[0]]["n_gt"].size
    for a in arms[1:]:
        if not np.array_equal(arr_map[a]["n_gt"], arr_map[arms[0]]["n_gt"]):
            raise RuntimeError(f"ground-truth mismatch between {arms[0]} and {a}")
    ar = np.arange(n)[None]
    pts = {a: {k: float(v[0]) for k, v in stats_fn(arr_map[a], ar).items()} for a in arms}
    reps = {a: {m: [] for m in metrics} for a in arms}
    rng = np.random.default_rng(BOOT_SEED)
    for start in range(0, N_BOOT, 1000):
        idx = rng.integers(0, n, (min(1000, N_BOOT - start), n))
        for a in arms:
            st = stats_fn(arr_map[a], idx)
            for m in metrics:
                reps[a][m].append(st[m])
    reps = {a: {m: np.concatenate(reps[a][m]) for m in metrics} for a in arms}
    for a in arms:
        single[a] = {}
        for m in metrics:
            lo, hi = np.percentile(reps[a][m], [2.5, 97.5])
            single[a][m] = {"val": pts[a][m], "lo": float(lo), "hi": float(hi)}
    for pname, arm_a, arm_b in pairs:
        delta[pname] = {}
        for m in metrics:
            d = reps[arm_a][m] - reps[arm_b][m]
            lo, hi = np.percentile(d, [2.5, 97.5])
            delta[pname][m] = {"delta": float(pts[arm_a][m] - pts[arm_b][m]),
                               "ci_lo": float(lo), "ci_hi": float(hi)}
    return single, delta


def bootstrap_arms(eval_root):
    arms = (
        ("ours_uniform_n6_ens", "ours_uniform_n6"),
        ("ours_full_ens", "ours_full"),
        ("from_scratch_active_025x_ens", "from_scratch_active_025x_ens"),
        ("from_scratch_random_025x_ens", "from_scratch_random_025x_ens"),
        ("ours_uniform_n6_seed0", "ours_uniform_n6_seed0"),
        ("ours_full_seed0", "ours_full_seed0"),
        ("from_scratch_active_025x_seed0", "from_scratch_active_025x_seed0"),
        ("from_scratch_random_025x_seed0", "from_scratch_random_025x_seed0"),
    )
    pair_specs = (
        ("ens025_vs_uniform1x_ens", "from_scratch_active_025x_ens", "ours_uniform_n6_ens"),
        ("ens025_vs_random025_ens", "from_scratch_active_025x_ens", "from_scratch_random_025x_ens"),
        ("ens025_vs_random025_s0", "from_scratch_active_025x_ens", "from_scratch_random_025x_seed0"),
        ("ens025_vs_active025_s0", "from_scratch_active_025x_ens", "from_scratch_active_025x_seed0"),
        ("ens025_vs_full_ens", "from_scratch_active_025x_ens", "ours_full_ens"),
    )
    std_metrics = ("count", "set_exact", "fp_hd", "stab_acc")
    rac_metrics = ("count", "set_exact", "recall", "precision", "stable_recall", "pattern_recall")

    with open(eval_root / "bio_ops/real_grn/ours_full_r0/summary.csv", newline="") as fh:
        rrows = list(csv.DictReader(fh))
    real_groups = {
        "real_all": [r["name"] for r in rrows],
        "real_scc_2_6": [r["name"] for r in rrows if 2 <= int(r["max_scc"]) <= 6],
        "real_scc_7_10": [r["name"] for r in rrows if 7 <= int(r["max_scc"]) <= 10],
        "real_scc_9_10": [r["name"] for r in rrows if int(r["max_scc"]) in (9, 10)],
    }
    rac_groups = {
        "pooled_all": ("all", ["krumsiek2011", "shin2025"]),
        "krumsiek2011": ("all", ["krumsiek2011"]),
        "shin2025": ("all", ["shin2025"]),
        "matched_krumsiek2011": ("matched", ["krumsiek2011"]),
        "matched_shin2025": ("matched", ["shin2025"]),
    }

    out = {k: {"0": {}, "15": {}} for k in ("synthetic", "paired_synthetic", "real_grn",
                                            "paired_real_grn", "racipe", "paired_racipe")}
    for R in (0, 15):
        rk = str(R)
        base = eval_root / "r15_verified" if R == 15 else eval_root
        for gkey, (kind, sets) in SYNTH_GROUPS.items():
            arr_map = {aid: analysis.load_group(str(base / kind), aid, sets, R) for aid, _ in arms}
            s, d = boot_block(arr_map, pair_specs, analysis.boot_stats, std_metrics)
            out["synthetic"][rk][gkey], out["paired_synthetic"][rk][gkey] = s, d

        for gkey, nms in real_groups.items():
            arr_map = {aid: load_real(eval_root, btag, R, nms) for aid, btag in arms}
            s, d = boot_block(arr_map, pair_specs, analysis.boot_stats, std_metrics)
            out["real_grn"][rk][gkey], out["paired_real_grn"][rk][gkey] = s, d

        for gkey, (sub, nets) in rac_groups.items():
            # Seed-0 arms are scored on all/; matched/ is scored on 3-seed ensembles
            use_arms = arms if sub == "all" else arms[:4]
            use_pairs = pair_specs if sub == "all" else (
                pair_specs[0], pair_specs[1], pair_specs[4],
            )
            arr_map = {aid: load_racipe(eval_root, btag, sub, R, nets) for aid, btag in use_arms}
            s, d = boot_block(arr_map, use_pairs, racipe_stats, rac_metrics)
            out["racipe"][rk][gkey], out["paired_racipe"][rk][gkey] = s, d

    write_json(eval_root / "r15_verified/from_scratch_3seed_bootstrap.json", out)
    return out


def summarize_errors(err_rows, rel_rows, indeg_rows, total_gt_fps):
    err = np.asarray(err_rows, dtype=np.float64)
    rel = np.asarray(rel_rows, dtype=np.float64)
    indegs = np.asarray(indeg_rows, dtype=np.float64)
    n_matched = int(err.shape[0])
    max_err = err.max(axis=1)
    mean_err = err.mean(axis=1)
    passed = max_err <= 0.5
    failed = ~passed
    n_failed = int(failed.sum())
    worst_idx = err.argmax(axis=1)
    worst_rel = rel[np.arange(n_matched), worst_idx]

    bins = (
        ("OFF (<1e-2)", rel < 1e-2, worst_rel < 1e-2),
        ("Mid (1e-2..1e-1)", (rel >= 1e-2) & (rel <= 1e-1), (worst_rel >= 1e-2) & (worst_rel <= 1e-1)),
        ("ON (>1e-1)", rel > 1e-1, worst_rel > 1e-1),
    )
    by_box_bin = {}
    total_genes = max(err.size, 1)
    for label, gmask, wmask in bins:
        vals = err[gmask]
        by_box_bin[label] = {
            "gene_share": float(vals.size / total_genes),
            "mean_dec": float(vals.mean()) if vals.size else float("nan"),
            "median_dec": float(np.median(vals)) if vals.size else float("nan"),
            "p90_dec": float(np.percentile(vals, 90)) if vals.size else float("nan"),
            "gt_05_frac": float((vals > 0.5).mean()) if vals.size else float("nan"),
            "worst_gene_share": float(wmask.mean()) if n_matched else float("nan"),
            "fail_worst_share": float(wmask[failed].mean()) if n_failed else float("nan"),
        }

    q1, q2 = np.quantile(indegs, [1.0 / 3.0, 2.0 / 3.0])
    tiers = (
        (f"Tier 1 (in-deg <= {q1:.2f})", indegs <= q1),
        (f"Tier 2 ({q1:.2f} < in-deg <= {q2:.2f})", (indegs > q1) & (indegs <= q2)),
        (f"Tier 3 (in-deg > {q2:.2f})", indegs > q2),
    )
    by_density = {}
    for label, tmask in tiers:
        te = err[tmask]
        tm = max_err[tmask]
        by_density[label] = {
            "n_fp": int(tmask.sum()),
            "mean_indeg": float(indegs[tmask].mean()) if int(tmask.sum()) else float("nan"),
            "matched_hd_pass": float((tm <= 0.5).mean()) if tm.size else float("nan"),
            "med_gene_dec": float(np.median(te)) if te.size else float("nan"),
            "med_max_dec": float(np.median(tm)) if tm.size else float("nan"),
            "mean_max_dec": float(tm.mean()) if tm.size else float("nan"),
        }

    return {
        "total_gt_fps": int(total_gt_fps),
        "n_matched_fps": n_matched,
        "fp_hd_overall": float(passed.sum() / max(total_gt_fps, 1)),
        "matched_hd_pass": float(passed.mean()) if n_matched else float("nan"),
        "med_gene_dec": float(np.median(err)) if err.size else float("nan"),
        "mean_gene_dec": float(err.mean()) if err.size else float("nan"),
        "med_max_dec": float(np.median(max_err)) if max_err.size else float("nan"),
        "mean_max_dec": float(max_err.mean()) if max_err.size else float("nan"),
        "n_failed_matched": n_failed,
        "outlier_fail_frac": float((mean_err[failed] <= 0.5).mean()) if n_failed else float("nan"),
        "by_box_bin": by_box_bin,
        "by_density": by_density,
    }


def diagnose_coords(eval_root, ckpts=None, comp_dir=None, bench_dir=None, out_path=None, no_cuda=False):
    if ckpts is None:
        ckpts = [str(REPO / f"work/train/ours_active_n8_calib_seed{s}/best.pt") for s in (0, 1, 2)]
    comp_dir = Path(comp_dir) if comp_dir is not None else REPO / "work/full/compositions"
    bench_dir = Path(bench_dir) if bench_dir is not None else REPO / "work/large_scc/benchmarks"
    out_path = Path(out_path) if out_path is not None else eval_root / "metadata/coord_error_diagnosis.json"

    device = torch.device("cpu" if no_cuda or not torch.cuda.is_available() else "cuda")
    pipe = assemble.Pipeline(ckpts, device, refine_steps=0)
    datasets = (
        ("test_6p6", comp_dir / "test_6p6"),
        ("test_scc7", bench_dir / "test_scc7"),
        ("test_scc8", bench_dir / "test_scc8"),
        ("test_scc9", bench_dir / "test_scc9"),
        ("test_scc10", bench_dir / "test_scc10"),
    )
    test_ens = {}
    for name, dpath in datasets:
        ds = data.load_composition(dpath)
        n_tot = data.n_cases(ds)
        err_rows, rel_rows, indeg_rows = [], [], []
        total_gt = 0
        for i in range(n_tot):
            adj, P, K, T, nh, F = (ds[k][i] for k in data.CASE_KEYS)
            gt_fps, _ = data.case_fixed_points(ds, i)
            total_gt += int(gt_fps.shape[0])
            res = pipe.predict(adj, P, K, T, nh, F, confidence=False)
            pred_fps = np.asarray(res["fps"], dtype=np.float64)
            if gt_fps.shape[0] == 0 or pred_fps.shape[0] == 0:
                continue
            lgt = np.log10(np.clip(gt_fps, 1e-12, None))
            lpred = np.log10(np.clip(pred_fps, 1e-12, None))
            cost = np.abs(lgt[:, None, :] - lpred[None, :, :]).max(axis=-1)
            rows_i, cols_j = linear_sum_assignment(cost)
            gain = np.where(adj != 0, np.maximum(F, 1.0), 1.0).prod(axis=0)
            xmax = (1.0 + data.EPS_BOX) * P / K * gain
            indeg = float((adj != 0).sum()) / float(P.shape[0])
            for gi, pj in zip(rows_i, cols_j):
                err_rows.append(np.abs(lgt[gi] - lpred[pj]))
                rel_rows.append(gt_fps[gi] / np.maximum(xmax, 1e-30))
                indeg_rows.append(indeg)
        test_ens[name] = summarize_errors(err_rows, rel_rows, indeg_rows, total_gt)
    out = {"test_ens": test_ens, "config": {"ckpts": list(ckpts), "comp_dir": str(comp_dir), "bench_dir": str(bench_dir)}}
    write_json(out_path, out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Aggregate evaluation logs into figure/table JSON summaries")
    ap.add_argument("--eval_root", default=str(REPO / "logs/eval_final"))
    ap.add_argument("--only", nargs="*", default=None,
                    choices=["timings", "yields", "ltt", "decoding", "bootstrap", "diagnosis"])
    ap.add_argument("--diag_ckpts", nargs="+", default=None)
    ap.add_argument("--comp_dir", default=str(REPO / "work/full/compositions"))
    ap.add_argument("--bench_dir", default=str(REPO / "work/large_scc/benchmarks"))
    ap.add_argument("--diag_out", default=None)
    ap.add_argument("--no_cuda", action="store_true")
    args = ap.parse_args(argv)
    eval_root = Path(args.eval_root)
    tasks = {
        "timings": lambda r: collect_timings(r),
        "yields": lambda r: collect_yields(r),
        "ltt": lambda r: score_ltt(r),
        "decoding": lambda r: summarize_decoding(r),
        "bootstrap": lambda r: bootstrap_arms(r),
        "diagnosis": lambda r: diagnose_coords(
            r, ckpts=args.diag_ckpts, comp_dir=args.comp_dir, bench_dir=args.bench_dir,
            out_path=args.diag_out, no_cuda=args.no_cuda,
        ),
    }
    wanted = args.only if args.only else list(tasks.keys())
    for k in wanted:
        tasks[k](eval_root)


if __name__ == "__main__":
    main()
