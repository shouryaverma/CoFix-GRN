"""Build WL-deduplicated strongly connected signed topologies for n = 7, 8, 9, 10 with 70/15/15 splits.

Strictly validates every graph via topology.validate_graphs (strong connectivity, loop classes,
unique WL canonical keys, density tiers, and assigned train/val/test splits).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import topology


def sample_large_n(n, quota, seen, rng):
    """Same stratified sampling as topology.sample_graphs, capping wasted attempts on rare dense TC_NEG."""
    out = []
    for tc, cf in topology.CLASS_FRACS.items():
        for tier, df in topology.DENSITY_FRACS.items():
            want = int(round(quota * cf * df))
            if tc == topology.TC_NEG and tier >= 2:
                # Dense negative-only graphs on n>=7 are combinatorially near-absent; cap attempts cleanly
                attempts = 15 if tier == 2 else 4
            elif tc == topology.TC_NEG:
                attempts = 80
            else:
                attempts = 60
            out += topology.sample_cell(n, tier, tc, want, seen, rng, attempts=attempts)
    deficit = quota - len(out)
    if deficit > 0:
        tiers = rng.choice(list(topology.DENSITY_FRACS), size=deficit, p=list(topology.DENSITY_FRACS.values()))
        for tier in tiers:
            out += topology.sample_cell(n, int(tier), topology.TC_BOTH, 1, seen, rng, attempts=120)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="work/large_scc/topologies_n7_10.npz")
    ap.add_argument("--quotas", default="7:2000,8:2000,9:600,10:600")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    quotas = {int(k): int(v) for k, v in (tok.split(":") for tok in args.quotas.split(",") if tok.strip())}
    graphs = []
    for n in sorted(quotas):
        t_n = time.perf_counter()
        seen = set()
        found = sample_large_n(n, quotas[n], seen, rng)
        graphs.extend(found)
        print(f"  n={n:2d}: {len(found):5d}/{quotas[n]} graphs in {time.perf_counter() - t_n:.1f}s", flush=True)

    topology.assign_splits(graphs, rng)
    print("validating graphs...", flush=True)
    topology.validate_graphs(graphs)
    topology.report_graphs(graphs)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    topology.save_topologies(graphs, args.out)
    print(f"wrote {args.out} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
