"""Compare fixed-point counts and certification between multistart and interval dataset directories.

    python jobs/compare_labels.py
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DEFAULT_PAIRS = (
    ("compositions", REPO / "work/full/compositions_multistart", REPO / "work/full/compositions"),
    ("benchmarks", REPO / "work/large_scc/benchmarks_multistart", REPO / "work/large_scc/benchmarks"),
)


def compare_root(group, dir_a, dir_b):
    rows = []
    sets_b = sorted(p.parent.name for p in Path(dir_b).glob("*/n_fp.npy"))
    for name in sets_b:
        pa = Path(dir_a) / name
        pb = Path(dir_b) / name
        if not (pa / "n_fp.npy").exists():
            raise FileNotFoundError(f"missing {pa / 'n_fp.npy'}")
        nfp_a = np.load(pa / "n_fp.npy").astype(np.int64)
        nfp_b = np.load(pb / "n_fp.npy").astype(np.int64)
        if nfp_a.shape != nfp_b.shape:
            raise RuntimeError(f"{name}: case count mismatch {nfp_a.shape} vs {nfp_b.shape}")
        cert_a = np.load(pa / "n_cert.npy").astype(np.int64) if (pa / "n_cert.npy").exists() else np.ones_like(nfp_a)
        cert_b = np.load(pb / "n_cert.npy").astype(np.int64) if (pb / "n_cert.npy").exists() else np.ones_like(nfp_b)
        diff = nfp_b - nfp_a
        rows.append({
            "group": group,
            "set": name,
            "cases": int(nfp_b.size),
            "multistart_fp_sum": int(nfp_a.sum()),
            "interval_fp_sum": int(nfp_b.sum()),
            "delta_fp_sum": int(diff.sum()),
            "changed": int((diff != 0).sum()),
            "gained": int((diff > 0).sum()),
            "lost": int((diff < 0).sum()),
            "max_abs_diff": int(np.abs(diff).max()) if diff.size else 0,
            "multistart_uncert": int((cert_a == 0).sum()),
            "interval_uncert": int((cert_b == 0).sum()),
        })
    return rows


def write_report(rows, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare multistart and interval fixed-point labels")
    ap.add_argument("--pairs", nargs="*", default=None, help="group:dir_a:dir_b entries")
    ap.add_argument("--out", default=str(REPO / "logs/label_check.csv"))
    args = ap.parse_args(argv)

    if args.pairs:
        pairs = []
        for spec in args.pairs:
            group, dir_a, dir_b = spec.split(":", 2)
            pairs.append((group, Path(dir_a), Path(dir_b)))
    else:
        pairs = list(DEFAULT_PAIRS)

    rows = []
    for group, dir_a, dir_b in pairs:
        rows.extend(compare_root(group, dir_a, dir_b))
    if not rows:
        raise RuntimeError("no dataset pairs found")

    write_report(rows, args.out)
    print(f"{'group':<13} {'set':<22} {'cases':>5} {'changed':>7} {'gained':>6} {'lost':>5} "
          f"{'delta_fp':>8} {'ms_unc':>6} {'iv_unc':>6}")
    for r in rows:
        print(f"{r['group']:<13} {r['set']:<22} {r['cases']:5d} {r['changed']:7d} {r['gained']:6d} "
              f"{r['lost']:5d} {r['delta_fp_sum']:8d} {r['multistart_uncert']:6d} {r['interval_uncert']:6d}")
    tot_cases = sum(r["cases"] for r in rows)
    tot_changed = sum(r["changed"] for r in rows)
    tot_gained = sum(r["gained"] for r in rows)
    tot_lost = sum(r["lost"] for r in rows)
    tot_delta = sum(r["delta_fp_sum"] for r in rows)
    tot_ms_unc = sum(r["multistart_uncert"] for r in rows)
    tot_iv_unc = sum(r["interval_uncert"] for r in rows)
    print("-" * 88)
    print(f"{'TOTAL':<13} {'':<22} {tot_cases:5d} {tot_changed:7d} {tot_gained:6d} "
          f"{tot_lost:5d} {tot_delta:8d} {tot_ms_unc:6d} {tot_iv_unc:6d}")
    print(f"wrote {args.out}")
    if tot_iv_unc > 0:
        print(f"STOP: {tot_iv_unc} interval-labeled cases have n_cert == 0; inspect {args.out}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
