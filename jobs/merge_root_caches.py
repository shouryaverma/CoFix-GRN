"""Merge multiple RootCache directories into a single unified RootCache with strict budget/leakage guards."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data import ROOT_REPORT_KEYS, SPLIT_TEST, SPLIT_TRAIN, SPLIT_VAL, report_root_cache, verify_root_cache

KEYS = (
    "g_n", "g_n_edges", "g_pos_fb", "g_split", "g_edge_ptr",
    "e_src", "e_tgt", "e_sgn",
    "s_graph", "s_P", "s_K", "s_xmax", "s_n_fp", "s_cons", "s_phase", "s_ep_ptr", "s_fp_ptr",
    "ep_T", "ep_nh", "ep_F",
    "fp_state", "fp_charpoly", "fp_stab", "fp_bidx",
)


def load_cache_dict(cache_dir):
    return {k: np.load(os.path.join(cache_dir, f"{k}.npy")) for k in KEYS}


def append_dict(dst, src):
    g_off = int(dst["g_n"].shape[0])
    e_off = int(dst["e_src"].shape[0])
    ep_off = int(dst["ep_T"].shape[0])
    fp_off = int(dst["fp_state"].shape[0])
    s = {k: v.copy() for k, v in src.items()}
    s["g_edge_ptr"] = s["g_edge_ptr"] + e_off
    s["s_graph"] = s["s_graph"] + g_off
    s["s_ep_ptr"] = s["s_ep_ptr"] + ep_off
    s["s_fp_ptr"] = s["s_fp_ptr"] + fp_off
    for k in KEYS:
        dst[k] = np.concatenate([dst[k], s[k]], axis=0)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out_cache", required=True)
    ap.add_argument("--max_train", type=int, default=577736)
    ap.add_argument("--max_n", type=int, default=8)
    ap.add_argument("--max_fp", type=int, default=16)
    args = ap.parse_args()

    t0 = time.perf_counter()
    if Path(args.out_cache, ".done").exists():
        print(f"Merged cache already complete: {args.out_cache}", flush=True)
        return

    merged = load_cache_dict(args.inputs[0])
    for d in args.inputs[1:]:
        merged = append_dict(merged, load_cache_dict(d))

    # Strict leakage & budget checks
    g_n = merged["g_n"]
    g_sp = merged["g_split"]
    s_sp = g_sp[merged["s_graph"]]
    s_n = g_n[merged["s_graph"]]
    n_train = int((s_sp == SPLIT_TRAIN).sum())
    n_val = int((s_sp == SPLIT_VAL).sum())
    n_test = int((s_sp == SPLIT_TEST).sum())
    max_n_seen = int(s_n.max()) if s_n.size else 0

    if n_test > 0:
        raise RuntimeError(f"LEAKAGE DETECTED: {n_test} SPLIT_TEST samples in merged cache!")
    if max_n_seen > args.max_n:
        raise RuntimeError(f"LEAKAGE DETECTED: max_n={max_n_seen} > allowed {args.max_n}!")
    if args.max_train > 0 and n_train > args.max_train:
        raise RuntimeError(f"BUDGET EXCEEDED: n_train={n_train} > max_train={args.max_train}!")

    os.makedirs(args.out_cache, exist_ok=True)
    for k in KEYS:
        np.save(os.path.join(args.out_cache, f"{k}.npy"), merged[k])

    # Aggregate meta.json across input rounds
    by_n = {}
    total_drawn = 0
    total_score_s = 0.0
    total_solve_s = 0.0
    round_metas = []
    for d in args.inputs:
        mp = Path(d) / "meta.json"
        if mp.exists():
            m = json.loads(mp.read_text())
            round_metas.append({"dir": d, "n_train": m.get("n_train", 0), "mode": m.get("mode", ""),
                                "elapsed_s": m.get("elapsed_s", 0.0)})
            for nk, st in m.get("by_n", {}).items():
                cur = by_n.setdefault(nk, {"drawn": 0, "kept": 0, "k_ge_3_cnt": 0.0, "fp_sum": 0.0,
                                           "score_s": 0.0, "solve_s": 0.0})
                cur["drawn"] += int(st["drawn"])
                cur["kept"] += int(st["kept"])
                cur["k_ge_3_cnt"] += float(st["frac_k_ge_3"]) * int(st["kept"])
                cur["fp_sum"] += float(st["mean_k"]) * int(st["kept"])
                cur["score_s"] += float(st.get("score_s", 0.0))
                cur["solve_s"] += float(st.get("solve_s", 0.0))
                total_drawn += int(st["drawn"])
                total_score_s += float(st.get("score_s", 0.0))
                total_solve_s += float(st.get("solve_s", 0.0))

    by_n_final = {}
    for nk in sorted(by_n, key=int):
        c = by_n[nk]
        kept = max(c["kept"], 1)
        by_n_final[nk] = {
            "drawn": c["drawn"], "kept": c["kept"],
            "mean_k": c["fp_sum"] / kept,
            "frac_k_ge_3": c["k_ge_3_cnt"] / kept,
            "score_s": c["score_s"], "solve_s": c["solve_s"],
        }

    meta = {
        "mode": "merged_active_from_scratch",
        "inputs": args.inputs,
        "rounds": round_metas,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
        "max_n": max_n_seen,
        "total_drawn": total_drawn,
        "total_score_s": total_score_s,
        "total_solve_s": total_solve_s,
        "by_n": by_n_final,
    }
    Path(args.out_cache, "meta.json").write_text(json.dumps(meta, indent=2))
    report_root_cache({k: merged[k] for k in ROOT_REPORT_KEYS}, args.max_fp)
    verify_root_cache(args.out_cache, n_check=min(3000, n_train), seed=0)
    Path(args.out_cache, ".done").touch()
    print(f"Merged -> {args.out_cache}: train={n_train} (drawn={total_drawn}, budget={args.max_train}), "
          f"val={n_val}, max_n={max_n_seen} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
