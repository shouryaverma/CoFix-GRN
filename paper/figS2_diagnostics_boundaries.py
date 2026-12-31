"""SI Figure S2: Error diagnosis, architectural boundaries, random-Newton step-sweep plateau,
GPU latency scaling, Learn-then-Test risk calibration, and size/multiplicity diagnostics
(9-panel 3x3 Nature layout: Panels A-I).

  A  ON vs. repressed OFF-gene median coordinate error gap (neural only)
  B  Coordinate drift across graph in-degree density tiers (neural only)
  C  12 published threshold-logic circuits vs. 16-slot fixed-point ceiling
  D  Largest-SCC size distribution across 284 Biodivine models (<= 200 genes)
  E  Random Newton step sweep (15 -> 200 steps) plateau vs. CoFix-GRN (R=15)
  F  Single-case RTX 4090 median GPU latency scaling across six network architectures
  G  Learn-then-Test empirical risk control vs. target level alpha (delta = 0.10)
  H  Controlled SCC size sweep (n=2..14) for pure neural CoFix-GRN (R=0, 0.1-dec tol)
  I  Fixed-point recall vs. multiplicity for small (2-6g) vs. large (7-14g) SCCs

Usage:
    PYTHONPATH=$REPO python paper/figS2_diagnostics_boundaries.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402


def main():
    ps.set_nature_style()

    diag = json.loads((ps.EVAL_FINAL / "metadata/coord_error_diagnosis.json").read_text())
    v12_u = json.loads((ps.EVAL_FINAL / "bio_ops/validation_12/ours_uniform_n6_r0/summary.json").read_text())
    v12_f = json.loads((ps.EVAL_FINAL / "bio_ops/validation_12/ours_r0/summary.json").read_text())
    par = json.loads((ps.EXT_DIR / "latency_pareto_v2.json").read_text())["stats"]
    sel = json.loads((ps.R15_DIR / "select_ltt_full.json").read_text())
    sw = json.loads((ps.BIO_DIR / "size_sweep/summary.json").read_text())["sources"]

    # Read step_sweep.csv
    sweep_rows = {}
    with open(ps.RES_DIR / "step_sweep.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            sweep_rows[(int(r["budget"]), int(r["steps"]), r["benchmark"])] = float(r["count"])

    fig = plt.figure(figsize=(ps.FULL_W, 152.0 * ps.MM))
    gs = GridSpec(
        3, 3, figure=fig,
        height_ratios=[1.0, 1.0, 1.0],
        hspace=0.46, wspace=0.28,
        left=0.068, right=0.988, top=0.962, bottom=0.055,
    )

    dsets = [("test_6p6", "6+6"), ("test_scc7", "7"), ("test_scc8", "8"),
             ("test_scc9", "9*"), ("test_scc10", "10*")]
    xd = np.arange(len(dsets))
    bw = 0.25

    # ------------------------------------------------------------------
    # Panel A: ON vs. Repressed OFF-Gene Median Error Gap
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    ps.style_ax(ax_a, "y")
    bins = [("OFF (<1e-2)", r"OFF ($<10^{-2}$)", ps.C_RAND16),
            ("Mid (1e-2..1e-1)", r"Mid ($10^{-2}$–$10^{-1}$)", ps.C_ODE),
            ("ON (>1e-1)", r"ON ($>10^{-1}$)", ps.C_COFIX)]
    for bi, (bk, blbl, col) in enumerate(bins):
        vals = [diag["test_ens"][sk]["by_box_bin"][bk]["median_dec"] for sk, _ in dsets]
        ax_a.bar(xd + (bi - 1) * bw, vals, width=bw, color=col, edgecolor="white", lw=0.3, label=blbl, zorder=3)
    ax_a.set_xticks(xd)
    ax_a.set_xticklabels([lb for _, lb in dsets])
    ax_a.set_ylim(0, 0.22)
    ax_a.set_xlabel("Benchmark / SCC size")
    ax_a.set_ylabel("Median error (decades)")
    ax_a.set_title("Repressed OFF-gene error")
    ax_a.legend(loc="upper left", fontsize=4.5, handlelength=0.9)
    ps.panel_letter(ax_a, "A", x=-0.20, y=1.14)

    # ------------------------------------------------------------------
    # Panel B: Coordinate Drift with Graph In-Degree Density
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    ps.style_ax(ax_b, "y")
    tiers = [("Sparse", ps.C_COFIX), ("Medium", ps.C_ODE), ("Dense", ps.C_RAND16)]
    for ti, (tlbl, col) in enumerate(tiers):
        vals = [list(diag["test_ens"][sk]["by_density"].values())[ti]["matched_hd_pass"] for sk, _ in dsets]
        ax_b.bar(xd + (ti - 1) * bw, vals, width=bw, color=col, edgecolor="white", lw=0.3, label=tlbl, zorder=3)
    ax_b.set_xticks(xd)
    ax_b.set_xticklabels([lb for _, lb in dsets])
    ax_b.set_ylim(0.20, 1.08)
    ax_b.set_xlabel("Benchmark / SCC size")
    ax_b.set_ylabel("Matched pass rate (NN)")
    ax_b.set_title("Graph in-degree density")
    ax_b.legend(loc="upper right", ncol=3, fontsize=4.4, handlelength=0.8, columnspacing=0.45)
    ps.panel_letter(ax_b, "B", x=-0.18, y=1.14)

    # ------------------------------------------------------------------
    # Panel C: 12 Published Threshold-Logic Circuits vs. 16-Slot Ceiling
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    ps.style_ax(ax_c, "both")
    u_map = {r["name"]: r for r in v12_u["networks"]}
    f_map = {r["name"]: r for r in v12_f["networks"]}
    fps = [u_map[n]["mean_fixed_points"] for n in u_map]
    rec_u = [u_map[n]["recall"] for n in u_map]
    rec_f = [f_map[n]["recall"] for n in u_map]
    ax_c.axvspan(16.0, 72.0, color=ps.C_RAND16_LT, zorder=0)
    ax_c.axvline(16.0, color=ps.C_RAND16, lw=0.8, ls="--", zorder=2)
    ax_c.scatter(fps, rec_u, color=ps.C_UNIF, marker="s", s=16, label="Base uniform (n ≤ 6)", zorder=4)
    ax_c.scatter(fps, rec_f, color=ps.C_COFIX, marker="o", s=18, label="CoFix (NN)", zorder=5)
    for x0, yu, yf in zip(fps, rec_u, rec_f):
        ax_c.plot([x0, x0], [yu, yf], color=ps.C_COFIX if yf >= yu else ps.C_UNIF, lw=0.6, alpha=0.7, zorder=3)
    ax_c.set_xscale("log")
    ax_c.set_xlim(2.6, 72.0)
    ax_c.set_xticks([4, 8, 16, 32, 64])
    ax_c.set_xticklabels(["4", "8", "16", "32", "64"])
    ax_c.xaxis.set_minor_formatter(plt.NullFormatter())
    ax_c.set_ylim(-0.02, 0.72)
    ax_c.set_xlabel("Mean fixed points (log)")
    ax_c.set_ylabel("Fixed-point recall (NN)")
    ax_c.set_title("16-slot decoder ceiling")
    ax_c.legend(loc="upper right", fontsize=4.4, handlelength=0.9)
    ps.panel_letter(ax_c, "C", x=-0.18, y=1.14)

    # ------------------------------------------------------------------
    # Panel D: Biodivine Repository Scope (284 Models <= 200 Genes)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 0])
    ps.style_ax(ax_d, "y")
    sc_lbls = ["2–6", "7–10", "11–15", "16–20", "21–30", "31–50", "51–100", "101–200"]
    sc_cnts = [61, 32, 35, 20, 37, 49, 29, 21]
    sc_cols = [ps.C_COFIX, ps.C_SCRATCH] + ["#CBD5E1"] * 6
    xsc = np.arange(len(sc_lbls))
    ax_d.bar(xsc, sc_cnts, width=0.68, color=sc_cols, edgecolor="white", lw=0.35, zorder=3)
    ax_d.axvline(1.5, color=ps.C_COFIX, lw=0.75, ls="--", zorder=4)
    ax_d.set_xticks(xsc)
    ax_d.set_xticklabels(sc_lbls, rotation=32, ha="right", fontsize=4.6)
    ax_d.set_ylim(0, 72)
    ax_d.set_xlabel("Largest SCC size (genes)")
    ax_d.set_ylabel("Biodivine models")
    ax_d.set_title("Scope across 284 models")
    ps.panel_letter(ax_d, "D", x=-0.20, y=1.14)

    # ------------------------------------------------------------------
    # Panel E: Random Newton Step-Sweep Plateau (15 -> 200 steps)
    # ------------------------------------------------------------------
    ax_e = fig.add_subplot(gs[1, 1])
    ps.style_ax(ax_e, "y")
    steps_x = [15, 30, 60, 200]
    xi = np.arange(len(steps_x))
    for bm, col, mkr, lbl in (
        ("6+6", ps.C_COFIX, "o", "6+6"),
        ("Unseen Pairs", ps.C_SCRATCH, "s", "Unseen pairs"),
        ("SCC 9-10*", ps.C_RAND64, "^", "SCC 9–10*"),
    ):
        y16 = [sweep_rows[(16, st, bm)] for st in steps_x]
        y64 = [sweep_rows[(64, st, bm)] for st in steps_x]
        ax_e.plot(xi, y64, color=col, ls="-", marker=mkr, markersize=2.8, lw=1.1,
                  markeredgecolor="white", markeredgewidth=0.3, label=f"{lbl} (64s)")
        ax_e.plot(xi, y16, color=col, ls=":", marker=mkr, markersize=2.5, lw=0.95,
                  markerfacecolor="white", markeredgecolor=col, markeredgewidth=0.6)
    # Reference CoFix-GRN R=15 horizontal tick on right
    for bm, col in (("6+6", ps.C_COFIX), ("Unseen Pairs", ps.C_SCRATCH), ("SCC 9-10*", ps.C_RAND64)):
        gk = {"6+6": "6p6", "Unseen Pairs": "unseen", "SCC 9-10*": "scc_9_10"}[bm]
        v = ps.eval_single("ours_full_ens", gk, 15)["count"][0]
        ax_e.axhline(v, color=col, ls="--", lw=0.65, alpha=0.65, zorder=2)
    ax_e.set_xticks(xi)
    ax_e.set_xticklabels([str(s) for s in steps_x])
    ax_e.set_ylim(0.24, 0.96)
    ax_e.set_xlabel("Random Newton iterations")
    ax_e.set_ylabel("Exact count accuracy")
    ax_e.set_title("Random Newton step plateau")
    ax_e.legend(loc="lower right", fontsize=4.25, handlelength=1.05, labelspacing=0.16)
    ps.panel_letter(ax_e, "E", x=-0.18, y=1.14)

    # ------------------------------------------------------------------
    # Panel F: Single-Case RTX 4090 GPU Latency Scaling Across 6 Shapes
    # ------------------------------------------------------------------
    ax_f = fig.add_subplot(gs[1, 2])
    ps.style_ax(ax_f, "y")
    shapes = [("test_3p3", "3+3"), ("test_4p4", "4+4"), ("test_5p5", "5+5"),
              ("test_6p6", "6+6"), ("test_dag_diamond3333", "Diam."), ("test_scc10", "10*"), ("racipe_shin", "Color.")]
    xl = np.arange(len(shapes))
    lat_series = [
        ("ours_1s_r0", "CoFix (1s, NN)", ps.C_NEURAL, "--", "o"),
        ("ours_1s_r15_allconv", "CoFix (1s, Conv)", ps.C_COFIX, "-", "o"),
        ("ours_3s_r15_allconv", "CoFix (3s, Conv)", ps.C_SCRATCH, "-", "s"),
        ("log_newton_dag_512", "Rnd Newton (512s)", ps.C_RAND512, "--", "^"),
        ("gpu_newton_dag_full", "Multi-round", ps.C_EXHAUST, "-", "P"),
        ("krawczyk_dag", "Krawczyk (cert.)", ps.C_KRAW, "-", "*"),
    ]
    for mk, lbl, col, ls, mkr in lat_series:
        ys = [par[sk][mk]["median_ms"] for sk, _ in shapes]
        ax_f.plot(xl, ys, color=col, ls=ls, marker=mkr, markersize=(4.2 if mkr == "*" else 2.6),
                  lw=(1.3 if mk == "ours_1s_r15_allconv" else 0.95), markeredgecolor="white", markeredgewidth=0.3, label=lbl)
    ax_f.set_yscale("log")
    ax_f.set_xticks(xl)
    ax_f.set_xticklabels([lb for _, lb in shapes], fontsize=4.6)
    ax_f.set_ylim(2.5, 900)
    ax_f.set_xlabel("Network architecture")
    ax_f.set_ylabel("Median GPU latency (ms)")
    ax_f.set_title("GPU latency scaling")
    ax_f.legend(loc="upper left", ncol=2, fontsize=3.75, handlelength=0.95, columnspacing=0.35)
    ps.panel_letter(ax_f, "F", x=-0.18, y=1.14)

    # ------------------------------------------------------------------
    # Panel G: Learn-then-Test Empirical Risk Control
    # ------------------------------------------------------------------
    ax_g = fig.add_subplot(gs[2, 0])
    ps.style_ax(ax_g, "both")
    alphas = ["0.05", "0.10", "0.15", "0.20"]
    af = np.array([float(a) for a in alphas])
    ax_g.plot([0.035, 0.215], [0.035, 0.215], color=ps.C_RAND16, lw=0.8, ls=":", label=r"Ceiling ($\alpha$)")
    for ak, rk, lbl, col, mkr, ls in (
        ("ours_uniform_n6", "0", "Base uniform (NN)", ps.C_UNIF, "s", ":"),
        ("ours_full", "0", "CoFix (NN)", ps.C_NEURAL, "o", "--"),
        ("from_scratch_active_025x_ens", "15", "CoFix (25% data)", ps.C_SCRATCH, "^", "-."),
        ("ours_full", "15", "CoFix (NN + Newton)", ps.C_COFIX, "o", "-"),
    ):
        emp = [sel["ltt"][ak][rk][a]["pool_unseen"]["risk"] for a in alphas]
        ax_g.plot(af, emp, color=col, ls=ls, marker=mkr, markersize=3.0, lw=1.1,
                  markeredgecolor="white", markeredgewidth=0.3, label=lbl)
    ax_g.set_xlim(0.038, 0.212)
    ax_g.set_ylim(0.0, 0.215)
    ax_g.set_xticks(af)
    ax_g.set_xticklabels(alphas)
    ax_g.set_xlabel(r"Target risk level $\alpha$ ($\delta = 0.10$)")
    ax_g.set_ylabel("Empirical accepted risk")
    ax_g.set_title("Learn-then-Test risk control")
    ax_g.legend(loc="upper left", fontsize=4.35, handlelength=1.0)
    ps.panel_letter(ax_g, "G", x=-0.20, y=1.14)

    # ------------------------------------------------------------------
    # Panel H: Pure Neural (R=0) Controlled SCC Size Sweep (n = 2..14)
    # ------------------------------------------------------------------
    ax_h = fig.add_subplot(gs[2, 1])
    ps.style_ax(ax_h, "y")
    sizes = list(range(2, 15))
    ax_h.axvspan(8.5, 14.4, color=ps.SHADE, zorder=0)
    ax_h.axvline(8.5, color=ps.RULE, lw=0.6, ls="--", zorder=1)
    for src, col, lbl in (
        ("synthetic_training", ps.C_COFIX, "Training prior"),
        ("synthetic_racipe", ps.C_RAND16, "RACIPE prior"),
    ):
        y = np.array([sw[src]["found_raw"][str(n)][0] for n in sizes])
        lo = np.array([sw[src]["found_raw"][str(n)][1] for n in sizes])
        hi = np.array([sw[src]["found_raw"][str(n)][2] for n in sizes])
        ax_h.fill_between(sizes, lo, hi, color=col, alpha=0.14, lw=0, zorder=2)
        ax_h.plot(sizes, y, color=col, marker="o", markersize=2.5, lw=1.15,
                  markeredgecolor="white", markeredgewidth=0.3, label=lbl, zorder=4)
    for net, mkr, lbl in (("krumsiek2011", "D", "Myeloid"), ("shin2025", "s", "Colorectal")):
        ns_b = sorted(int(k) for k in sw[net]["found_raw"].keys())
        ys_b = [sw[net]["found_raw"][str(n)][0] for n in ns_b]
        ax_h.scatter(ns_b, ys_b, color=ps.INK, marker=mkr, s=15, edgecolor="white", lw=0.4, label=lbl, zorder=5)
    ax_h.set_xticks([2, 4, 6, 8, 10, 12, 14])
    ax_h.set_xlim(1.6, 14.4)
    ax_h.set_ylim(0.0, 1.04)
    ax_h.set_xlabel("SCC size (genes)")
    ax_h.set_ylabel("Fixed-point recall (0.1 dec)")
    ax_h.set_title("NN-only size & prior sweep")
    ax_h.legend(loc="upper right", fontsize=4.35, handlelength=1.0)
    ps.panel_letter(ax_h, "H", x=-0.18, y=1.14)

    # ------------------------------------------------------------------
    # Panel I: Recall vs. Multiplicity for Small (2-6g) vs. Large (7-14g) SCCs
    # ------------------------------------------------------------------
    ax_i = fig.add_subplot(gs[2, 2])
    ps.style_ax(ax_i, "y")
    mbins = ["1", "2-3", "4-7", "8-16", ">16"]
    mlbls = ["1", "2–3", "4–7", "8–16", ">16"]
    xm = np.arange(len(mbins))
    for src, ls, lbl_prefix in (
        ("synthetic_training", "-", "Train"),
        ("synthetic_racipe", "--", "RACIPE"),
        ("real", ":", "Bio"),
    ):
        for grp, col, mkr, glbl in (
            ("by_count_SCC of 2-6 genes", ps.C_COFIX, "o", "2–6g"),
            ("by_count_SCC of 7+ genes", ps.C_RAND16, "s", "7+g"),
        ):
            d = sw[src][grp]
            pts_x, pts_y = [], []
            for idx_b, bk in enumerate(mbins):
                if bk in d:
                    pts_x.append(idx_b)
                    pts_y.append(d[bk][0])
            ax_i.plot(pts_x, pts_y, color=col, ls=ls, marker=mkr, markersize=2.6, lw=1.05,
                      markeredgecolor="white", markeredgewidth=0.3, label=f"{lbl_prefix} ({glbl})")
    ax_i.set_xticks(xm)
    ax_i.set_xticklabels(mlbls)
    ax_i.set_xlim(-0.3, 4.3)
    ax_i.set_ylim(0.15, 1.05)
    ax_i.set_xlabel("True fixed points per SCC call")
    ax_i.set_ylabel("Fixed-point recall (0.1 dec)")
    ax_i.set_title("Small vs. large SCC multiplicity")
    ax_i.legend(loc="lower left", ncol=2, fontsize=3.95, handlelength=1.0, columnspacing=0.4)
    ps.panel_letter(ax_i, "I", x=-0.18, y=1.14)

    ps.save_fig(fig, "figS2_diagnostics_boundaries")


if __name__ == "__main__":
    main()
