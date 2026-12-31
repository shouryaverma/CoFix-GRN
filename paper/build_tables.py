"""Machine-readable benchmark CSV builder (paper/results/table*.csv).

Reads verified evaluation logs under logs/eval_final/ via paper/plot_style.py (10,000-resample paired
bootstrap, seed=0) and exports clean CSV summaries with consistent reader-facing model names for
reproducibility alongside visual summary matrices in SI Figs. S4 and S5:
  - paper/results/table1_main_benchmarks.csv
  - paper/results/table2_biological_transfer.csv

Usage:
    PYTHONPATH=$REPO python paper/build_tables.py
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402


def build_all_csvs():
    ps.RES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic benchmarks (Table 1 CSV -> visualized in SI Fig. S4A-D)
    t1_arms = [
        ("compositional_mlp", 0, "Compositional MLP"),
        ("whole_gnn", 0, "Whole-net GNN (NN)"),
        ("whole_gnn", 15, "Whole-net GNN + Newton (32s)"),
        ("ode_32ic", 0, "ODE solver (32 ICs)"),
        ("log_newton_whole_16", 15, "Random Newton (whole, 16s)"),
        ("log_newton_dag_16", 15, "Random Newton (DAG, 16s)"),
        ("log_newton_dag_64", 15, "Random Newton (DAG, 64s)"),
        ("ours_full_ens", 0, "CoFix (NN)"),
        ("from_scratch_active_025x_ens", 0, "CoFix (25% data, NN)"),
        ("from_scratch_active_025x_ens", 15, "CoFix (25% data)"),
        ("ours_full_ens", 15, "CoFix (NN + Newton)"),
    ]
    groups = [
        ("train", "Train"), ("4p4", "4+4"), ("5p5", "5+5"), ("6p6", "6+6"),
        ("unseen", "Unseen pairs"), ("dags", "Multi-SCC DAGs"),
        ("scc_7_8", "SCC 7-8"), ("pairs_7_8", "Pairs (n=7,8)"),
        ("scc_9_10", "SCC 9-10*"), ("9p3", "9+3*"),
    ]
    mks = ("count", "set_exact", "fp_hd", "stab_acc")
    rows1 = []
    for aid, R, disp in t1_arms:
        for gk, gl in groups:
            st = ps.eval_single(aid, gk, R)
            st3 = ps.eval_single(aid, gk, R, k3_only=True)
            row = {
                "method": disp, "R": R, "benchmark": gl,
                "N": st["n"], "N_k3": st3["n"], "majority": f"{st['majority']:.4f}",
            }
            for mk in mks:
                v, lo, hi = st[mk]
                row[mk], row[f"{mk}_lo"], row[f"{mk}_hi"] = f"{v:.4f}", f"{lo:.4f}", f"{hi:.4f}"
                row[f"{mk}_k3"] = f"{st3[mk][0]:.4f}"
            rows1.append(row)
    with open(ps.RES_DIR / "table1_main_benchmarks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows1[0].keys()))
        w.writeheader()
        w.writerows(rows1)
    print(f"wrote {ps.RES_DIR / 'table1_main_benchmarks.csv'}", flush=True)

    # 2. Biological transfer (Table 2 CSV -> visualized in SI Fig. S4E-G)
    with open(ps.EVAL_FINAL / "bio_ops/real_grn/ours_full_r0/summary.csv", newline="") as fh:
        rrows = list(csv.DictReader(fh))
    bio_arms = [
        ("compositional_mlp", 0, "Compositional MLP"),
        ("ode_32ic", 0, "ODE solver (32 ICs)"),
        ("log_newton_dag_16", 15, "Random Newton (DAG, 16s)"),
        ("log_newton_dag_64", 15, "Random Newton (DAG, 64s)"),
        ("ours_full", 0, "CoFix (NN)"),
        ("from_scratch_active_025x_ens", 0, "CoFix (25% data, NN)"),
        ("from_scratch_active_025x_ens", 15, "CoFix (25% data)"),
        ("ours_full", 15, "CoFix (NN + Newton)"),
    ]
    r_grps = [
        ("All 84 GRNs", [r["name"] for r in rrows]),
        ("GRN SCC 2-6 (57)", [r["name"] for r in rrows if 2 <= int(r["max_scc"]) <= 6]),
        ("GRN SCC 7-10 (27)", [r["name"] for r in rrows if 7 <= int(r["max_scc"]) <= 10]),
        ("GRN SCC 9-10* (15)", [r["name"] for r in rrows if int(r["max_scc"]) in (9, 10)]),
    ]
    rac_specs = (
        ("all", ["krumsiek2011", "shin2025"], "RACIPE Pooled All (4,000)"),
        ("all", ["krumsiek2011"], "RACIPE Myeloid All (2,000)"),
        ("all", ["shin2025"], "RACIPE Colorectal All (2,000)"),
        ("matched", ["krumsiek2011"], "RACIPE Myeloid Matched"),
        ("matched", ["shin2025"], "RACIPE Colorectal Matched"),
    )
    rows2 = []
    for atag, R, disp in bio_arms:
        for gl, nms in r_grps:
            da = ps.load_real_arrays(atag, R, nms)
            dref = ps.load_real_arrays("log_newton_dag_16", 15, nms)
            st = ps.boot_real(da)
            pd_res = ps.boot_real(da, dref) if atag in ("ours_full", "from_scratch_active_025x_ens") else None
            rows2.append({
                "suite": "Real GRNs", "benchmark": gl, "R": R, "method": disp,
                "metric1": f"{st['count'][0]:.4f}", "set_exact": f"{st['set_exact'][0]:.4f}",
                "metric2": f"{st['fp_hd'][0]:.4f}", "metric3": f"{st['stab_acc'][0]:.4f}",
                "sig_vs_d16": "".join(str(int(pd_res[k][1] > 0)) for k in ("count", "fp_hd", "stab_acc")) if pd_res else "000",
            })
        for sub, nets, gl in rac_specs:
            da = ps.load_racipe_arrays(atag, sub, R, nets)
            dref = ps.load_racipe_arrays("log_newton_dag_16", sub, 15, nets)
            st = ps.boot_racipe(da, dref)
            rows2.append({
                "suite": "RACIPE", "benchmark": gl, "R": R, "method": disp,
                "metric1": f"{st['count']['val']:.4f}", "set_exact": f"{st['set_exact']['val']:.4f}",
                "metric2": f"{st['recall']['val']:.4f}", "metric3": f"{st['stable_recall']['val']:.4f}",
                "sig_vs_d16": "".join(str(int(st[k]["ci_lo"] > 0)) for k in ("count", "recall", "stable_recall"))
                if atag in ("ours_full", "from_scratch_active_025x_ens") else "000",
            })
    with open(ps.RES_DIR / "table2_biological_transfer.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows2[0].keys()))
        w.writeheader()
        w.writerows(rows2)
    print(f"wrote {ps.RES_DIR / 'table2_biological_transfer.csv'}", flush=True)


if __name__ == "__main__":
    build_all_csvs()
