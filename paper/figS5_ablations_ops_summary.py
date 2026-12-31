"""SI Figure S5: Complete ablation, 4.1x data efficiency, GPU speedup, and selective deferral
illustrations rendered as clean Nature plots (replaces dense Tables S1, S2 & S3, Panels A-I).

  A    Cleveland dot comparison of all 12 isolated 3-seed training ablations (R=0): Unseen vs SCC 9-10*.
  B    Paired dumbbell: L_inf + Rel-ODE position recall gain vs. InfoBatch (-21% steps) neutrality.
  C    Zero-retraining 5-rung decoding trajectory (Precision vs. Exact count on Myeloid & Colorectal).
  D-E  Full 4.1x from-scratch scaling curves (NN dashed vs. +Newton solid) across synthetic (D) & bio (E).
  F    Paired 95% CI lollipop gain of CoFix (25% data) over 25% random data at R=15 across 8 suites.
  G    Relative RTX 4090 GPU speedup over Exhaustive Newton across all 6 network architectures.
  H    Matched exact-count accuracy across all 6 GPU benchmark architectures (100 cases/shape).
  I    Learn-then-Test certified unseen coverage dumbbells (NN -> NN + Newton) with Unseen AURC labels.

Usage:
    PYTHONPATH=$REPO python paper/figS5_ablations_ops_summary.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402


def main():
    ps.set_nature_style()
    dec = json.loads((ps.R15_DIR / "decoding_ablation/decoding_ablation_summary.json").read_text())
    rep_fs = json.loads((ps.R15_DIR / "from_scratch_3seed_bootstrap.json").read_text())
    par = json.loads((ps.EXT_DIR / "latency_pareto_v2.json").read_text())["stats"]
    sel = json.loads((ps.R15_DIR / "select_ltt_full.json").read_text())

    fig = plt.figure(figsize=(ps.FULL_W, 160.0 * ps.MM))
    gs = GridSpec(
        3, 3, figure=fig,
        height_ratios=[1.05, 1.02, 1.02],
        hspace=0.44, wspace=0.30,
        left=0.075, right=0.988, top=0.935, bottom=0.055,
    )

    # ------------------------------------------------------------------
    # Panel A: Cleveland Dot Chart of All 12 Training Ablations (R=0)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    ps.style_ax(ax_a, "x")
    abl_arms = [
        ("ours_no_count_head_ens", "w/o count head"),
        ("ours_uniform_n6_ens", "Base uniform (n≤6)"),
        ("ours_random_n6_ens", "FT + random (n≤6)"),
        ("ours_active_n6_ens", "FT + active (n≤6)"),
        ("ours_active_ib_n6_ens", "FT + active + prune (n≤6)"),
        ("ours_random_n8_ens", "FT + random (n≤8)"),
        ("ours_active_n8_ens", "FT + active (n≤8)"),
        ("ours_active_ib_n8_ens", "FT + active + prune (n≤8)"),
        ("ours_active_n8_calib_ens", "+ Calib tail (n≤8)"),
        ("from_scratch_random_025x_ens", "25% random (NN)"),
        ("from_scratch_active_025x_ens", "CoFix (25%, NN)"),
        ("ours_full_ens", "CoFix (NN)"),
    ]
    ya = np.arange(len(abl_arms))
    ax_a.axhline(4.5, color=ps.RULE, lw=0.55, ls="--", zorder=1)
    ax_a.axhline(8.5, color=ps.RULE, lw=0.55, ls="--", zorder=1)
    for i, (aid, _) in enumerate(abl_arms):
        vu = ps.eval_single(aid, "unseen", 0)["count"][0]
        if ps.ARM_PATHS_R0[aid][1] is not None:
            v9 = ps.eval_single(aid, "scc_9_10", 0)["count"][0]
            ax_a.hlines(i, min(vu, v9), max(vu, v9), color="#CBD5E1", lw=1.0, zorder=2)
            ax_a.scatter(v9, i, color=ps.C_COFIX, marker="o", s=16, edgecolor="white", lw=0.35,
                         label=("SCC 9–10*" if i == 1 else None), zorder=5)
        ax_a.scatter(vu, i, facecolor="white", edgecolor=ps.C_SCRATCH, marker="D", s=13, lw=0.8,
                     label=("Unseen pairs" if i == 0 else None), zorder=6)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([x[1] for x in abl_arms], fontsize=4.45)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.32, 0.90)
    ax_a.set_xticks([0.4, 0.6, 0.8])
    ax_a.set_xlabel("Exact count accuracy (NN)")
    ax_a.set_title("Isolated 3-seed ablations")
    ax_a.legend(loc="lower left", fontsize=4.2, handlelength=0.8)
    ps.panel_letter(ax_a, "A", x=-0.38, y=1.13)

    # ------------------------------------------------------------------
    # Panel B: Paired Dumbbell — L_inf + Rel-ODE Gain vs InfoBatch Neutrality
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    ps.style_ax(ax_b, "x")
    b_rows = [
        ("6+6", "6p6"), ("Unseen pairs", "unseen"), ("DAGs", "dags"), ("SCC 9–10*", "scc_9_10"),
    ]
    yb = np.arange(len(b_rows))
    for i, (_, gk) in enumerate(b_rows):
        # Upper track: Mean loss -> +L_inf & Rel-ODE (Position recall)
        v0 = ps.eval_single("ours_active_n8_calib_ens", gk, 0)["fp_hd"][0]
        v1 = ps.eval_single("ours_full_ens", gk, 0)["fp_hd"][0]
        ax_b.hlines(i - 0.16, v0, v1, color=ps.C_COFIX, lw=1.45, zorder=3)
        ax_b.scatter(v0, i - 0.16, facecolor="white", edgecolor=ps.C_COFIX, s=16, lw=0.85,
                     label=("Mean loss → +L∞ & Rel-ODE" if i == 0 else None), zorder=5)
        ax_b.scatter(v1, i - 0.16, color=ps.C_COFIX, s=22, edgecolor="white", lw=0.4, zorder=6)
        ax_b.text(v1 + 0.012, i - 0.16, f"+{100*(v1-v0):.1f}", va="center", ha="left", fontsize=4.35, color=ps.C_COFIX)

        # Lower track: Standard -> InfoBatch (-21% steps)
        s0 = ps.eval_single("ours_active_n8_ens", gk, 0)["fp_hd"][0]
        s1 = ps.eval_single("ours_active_ib_n8_ens", gk, 0)["fp_hd"][0]
        ax_b.hlines(i + 0.17, min(s0, s1), max(s0, s1), color=ps.C_ODE, lw=1.25, zorder=3)
        ax_b.scatter(s0, i + 0.17, facecolor="white", edgecolor=ps.C_ODE, marker="s", s=14, lw=0.85,
                     label=("Standard vs. InfoBatch (−21%)" if i == 0 else None), zorder=4)
        ax_b.scatter(s1, i + 0.17, color=ps.C_ODE, marker="s", s=18, edgecolor="white", lw=0.4, zorder=5)

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([x[0] for x in b_rows], fontsize=4.9)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.45, 0.85)
    ax_b.set_xticks([0.5, 0.6, 0.7, 0.8])
    ax_b.set_xlabel("Position recall (NN)")
    ax_b.set_title(r"$L_\infty$/Rel-ODE gain vs. pruning")
    ax_b.legend(loc="lower right", fontsize=4.0, handlelength=0.9)
    ps.panel_letter(ax_b, "B", x=-0.30, y=1.13)

    # ------------------------------------------------------------------
    # Panel C: 5-Rung Zero-Retraining Decoding Precision vs Exact Set / Count Trajectory
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    ps.style_ax(ax_c, "both")
    rungs = [
        ("pure_ml_r0", "1"), ("update_x_r15", "2"), ("log_newton_exact_stab_r15", "3"),
        ("log_newton_keep_converged_r15", "4"), ("brouwer_verified_r15", "5"),
    ]
    for sk, lbl, col, mkr in (
        ("racipe_krumsiek", "Myeloid (2k)", ps.C_RAND16, "o"),
        ("racipe_shin", "Colorectal (2k)", ps.C_COFIX, "s"),
    ):
        xs = [dec[sk][rk]["precision"] for rk, _ in rungs]
        ys_set = [dec[sk][rk]["set_exact"] for rk, _ in rungs]
        ys_cnt = [dec[sk][rk]["count_exact"] for rk, _ in rungs]
        ax_c.plot(xs, ys_set, color=col, lw=1.25, ls="-", zorder=4, label=f"{lbl} set")
        ax_c.plot(xs, ys_cnt, color=col, lw=0.85, ls="--", alpha=0.65, zorder=3)
        for idx, (xi, yi, (_, num)) in enumerate(zip(xs, ys_set, rungs)):
            is_best = (idx == 3)
            ax_c.scatter(xi, yi, color=col, marker=mkr, s=(26 if is_best else 14),
                         edgecolor="white", lw=0.45, zorder=5)
            dx = (-0.032 if idx == 3 else (0.024 if idx == 2 else (-0.012 if idx == 4 else 0.015)))
            dy = (-0.028 if (idx == 4 and sk == "racipe_krumsiek") else (0.026 if (sk == "racipe_krumsiek" or idx in (0, 3)) else -0.026))
            ax_c.text(xi + dx, yi + dy, num, fontsize=4.3, fontweight=("bold" if is_best else "normal"),
                      color=col, ha="center", va="center")
    ax_c.set_xlim(0.32, 1.06)
    ax_c.set_ylim(0.08, 0.56)
    ax_c.set_xlabel("Fixed-point precision")
    ax_c.set_ylabel("Exact set (solid) / count (dashed)")
    ax_c.set_title("Decoding trajectory (1→5)")
    ax_c.legend(loc="lower left", fontsize=4.15, handlelength=1.0)
    ax_c.text(0.03, 0.96, "1:NN  2:Lin  3:Log\n4:All conv.  5:+Parity",
              transform=ax_c.transAxes, ha="left", va="top", fontsize=4.0, color=ps.INK2)
    ps.panel_letter(ax_c, "C", x=-0.20, y=1.13)

    # ------------------------------------------------------------------
    # Panel D & E: 4.1x From-Scratch Scaling Profiles (Synthetic & Bio, NN dashed vs +Newton solid)
    # ------------------------------------------------------------------
    fs_arms = [
        ("ours_uniform_n6_ens", ps.NAMES["cofix_unif"], ps.C_UNIF, "s"),
        ("from_scratch_random_025x_ens", ps.NAMES["rand_025"], ps.C_RAND_CTRL, "^"),
        ("from_scratch_active_025x_ens", ps.NAMES["cofix_025"], ps.C_SCRATCH, "D"),
        ("ours_full_ens", ps.NAMES["cofix"], ps.C_COFIX, "o"),
    ]
    # Panel D: Synthetic
    ax_d = fig.add_subplot(gs[1, 0])
    ps.style_ax(ax_d, "y")
    d_cols = [("train", "Train"), ("6p6", "6+6"), ("unseen", "Unseen"),
              ("dags", "DAGs"), ("pairs_7_8", "Pairs\n7,8"), ("scc_9_10", "SCC\n9–10*")]
    xd = np.arange(len(d_cols))
    ax_d.axvspan(4.5, 5.4, color=ps.SHADE, zorder=0)
    for aid, lbl, col, mkr in fs_arms:
        y0 = [rep_fs["synthetic"]["0"][gk][aid]["count"]["val"] for gk, _ in d_cols]
        y15 = [rep_fs["synthetic"]["15"][gk][aid]["count"]["val"] for gk, _ in d_cols]
        is_top = (aid == "ours_full_ens")
        ax_d.plot(xd, y0, color=col, ls="--", lw=0.85, marker=mkr, markersize=2.2,
                  markerfacecolor="white", markeredgewidth=0.6, alpha=0.85, zorder=3)
        ax_d.plot(xd, y15, color=col, ls="-", lw=(1.4 if is_top else 1.05), marker=mkr,
                  markersize=(3.2 if is_top else 2.6), markeredgecolor="white", markeredgewidth=0.35, zorder=5)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([x[1] for x in d_cols], fontsize=4.65)
    ax_d.set_ylim(0.50, 1.02)
    ax_d.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_d.set_ylabel("Exact count accuracy")
    ax_d.set_title("4.1× scaling: Synthetic")
    ps.panel_letter(ax_d, "D", x=-0.20, y=1.13)

    # Panel E: Biological
    ax_e = fig.add_subplot(gs[1, 1])
    ps.style_ax(ax_e, "y")
    e_cols = [
        ("real_grn", "real_all", "All 84"), ("real_grn", "real_scc_2_6", "2–6"),
        ("real_grn", "real_scc_7_10", "7–10"), ("real_grn", "real_scc_9_10", "9–10*"),
        ("racipe", "pooled_all", "RACIPE\n4k"), ("racipe", "shin2025", "Color.\n2k"),
    ]
    xe = np.arange(len(e_cols))
    ax_e.axvline(3.5, color=ps.RULE, lw=0.55, ls="--", zorder=1)
    for aid, _, col, mkr in fs_arms:
        y0 = [rep_fs[src]["0"][gk][aid]["count"]["val"] for src, gk, _ in e_cols]
        y15 = [rep_fs[src]["15"][gk][aid]["count"]["val"] for src, gk, _ in e_cols]
        is_top = (aid == "ours_full_ens")
        ax_e.plot(xe, y0, color=col, ls="--", lw=0.85, marker=mkr, markersize=2.2,
                  markerfacecolor="white", markeredgewidth=0.6, alpha=0.85, zorder=3)
        ax_e.plot(xe, y15, color=col, ls="-", lw=(1.4 if is_top else 1.05), marker=mkr,
                  markersize=(3.2 if is_top else 2.6), markeredgecolor="white", markeredgewidth=0.35, zorder=5)
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels([x[2] for x in e_cols], fontsize=4.65)
    ax_e.set_ylim(0.25, 1.03)
    ax_e.set_yticks([0.3, 0.5, 0.7, 0.9])
    ax_e.set_title("4.1× scaling: Biological")
    ax_e.text(0.03, 0.05, "Solid: +Newton\nDashed: NN", transform=ax_e.transAxes,
              ha="left", va="bottom", fontsize=4.15, color=ps.INK2)
    ps.panel_letter(ax_e, "E", x=-0.16, y=1.13)

    # Panel F: Paired 95% CI Lollipop — CoFix (25% data) minus 25% random data (R=15)
    ax_f = fig.add_subplot(gs[1, 2])
    ps.style_ax(ax_f, "x")
    f_specs = [
        ("paired_synthetic", "train", "count", "fp_hd", "Train"),
        ("paired_synthetic", "6p6", "count", "fp_hd", "6+6"),
        ("paired_synthetic", "unseen", "count", "fp_hd", "Unseen pairs"),
        ("paired_synthetic", "dags", "count", "fp_hd", "Multi-SCC DAGs"),
        ("paired_synthetic", "pairs_7_8", "count", "fp_hd", "Pairs (7, 8)"),
        ("paired_real_grn", "real_all", "count", "fp_hd", "All 84 GRNs"),
        ("paired_racipe", "pooled_all", "count", "recall", "RACIPE (4k)"),
        ("paired_racipe", "shin2025", "count", "recall", "Colorectal (2k)"),
    ]
    yf = np.arange(len(f_specs))
    ax_f.axvline(0.0, color=ps.SPINE, lw=0.65, ls="--", zorder=1)
    ax_f.axhline(4.5, color=ps.RULE, lw=0.55, ls=":", zorder=1)
    for i, (psrc, gk, m1, m2, _) in enumerate(f_specs):
        p1 = rep_fs[psrc]["15"][gk]["ens025_vs_random025_ens"][m1]
        p2 = rep_fs[psrc]["15"][gk]["ens025_vs_random025_ens"][m2]
        for rec, col, mkr, dy, lbl in (
            (p1, ps.C_SCRATCH, "o", -0.15, "Exact count"),
            (p2, ps.C_COFIX, "s", 0.15, "Recall"),
        ):
            val = 100.0 * rec["delta"]
            elo = max(0.0, 100.0 * (rec["delta"] - rec["ci_lo"]))
            ehi = max(0.0, 100.0 * (rec["ci_hi"] - rec["delta"]))
            ax_f.hlines(i + dy, 0.0, val, color=col, lw=0.95, zorder=3)
            ax_f.errorbar(val, i + dy, xerr=[[elo], [ehi]], fmt=mkr, color=col, markersize=2.7,
                          lw=0.65, capsize=0.85, markeredgecolor="white", markeredgewidth=0.3,
                          label=(lbl if i == 0 else None), zorder=5)
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels([x[4] for x in f_specs], fontsize=4.75)
    ax_f.invert_yaxis()
    ax_f.set_xlim(-0.8, 4.6)
    ax_f.set_xlabel("Active − random (pp, +Newton)")
    ax_f.set_title("25% active vs. 25% random")
    ax_f.legend(loc="center right", bbox_to_anchor=(1.0, 0.36), fontsize=4.15, handlelength=0.8)
    ps.panel_letter(ax_f, "F", x=-0.34, y=1.13)

    # ------------------------------------------------------------------
    # Row 3 (G-I): GPU Speedup vs. Interval Krawczyk, Matched Exact Set & LTT Deferral
    # ------------------------------------------------------------------
    shapes = [("test_3p3", "3+3"), ("test_4p4", "4+4"), ("test_5p5", "5+5"),
              ("test_6p6", "6+6"), ("test_dag_diamond3333", "Diam."), ("test_scc10", "10*"), ("racipe_shin", "Color.")]
    xs = np.arange(len(shapes))

    # Panel G: GPU Speedup Factor vs True Interval Krawczyk (log scale)
    ax_g = fig.add_subplot(gs[2, 0])
    ps.style_ax(ax_g, "y")
    ax_g.axhline(1.0, color=ps.C_KRAW, lw=0.8, ls=":", zorder=2)
    sp_arms = [
        ("ours_1s_r0", "CoFix (1s, NN)", ps.C_NEURAL, "--", "o"),
        ("ours_1s_r15_allconv", "CoFix (1s, Conv)", ps.C_COFIX, "-", "o"),
        ("ours_3s_r15_allconv", "CoFix (3s, Conv)", ps.C_SCRATCH, "-", "s"),
        ("log_newton_dag_512", "Rnd Newton (512s)", ps.C_RAND512, "--", "^"),
        ("gpu_newton_dag_full", "Multi-round", ps.C_EXHAUST, "-.", "P"),
    ]
    for mk, lbl, col, ls, mkr in sp_arms:
        sp = [par[tk]["krawczyk_dag"]["median_ms"] / par[tk][mk]["median_ms"] for tk, _ in shapes]
        ax_g.plot(xs, sp, color=col, ls=ls, marker=mkr, markersize=(3.2 if mk == "ours_1s_r15_allconv" else 2.5),
                  lw=(1.4 if mk == "ours_1s_r15_allconv" else 0.95), markeredgecolor="white", markeredgewidth=0.3,
                  label=lbl, zorder=(6 if mk == "ours_1s_r15_allconv" else 4))
    ax_g.set_yscale("log")
    ax_g.set_xticks(xs)
    ax_g.set_xticklabels([lb for _, lb in shapes], fontsize=4.55)
    ax_g.set_ylim(0.32, 26)
    ax_g.set_yticks([0.5, 1, 2, 5, 10, 20])
    ax_g.set_yticklabels(["0.5×", "1×", "2×", "5×", "10×", "20×"])
    ax_g.set_xlabel("Network architecture")
    ax_g.set_ylabel("Speedup vs. Krawczyk")
    ax_g.set_title("RTX 4090 GPU speedup")
    ax_g.legend(loc="upper left", ncol=2, fontsize=3.75, handlelength=0.95, columnspacing=0.35)
    ps.panel_letter(ax_g, "G", x=-0.22, y=1.13)

    # Panel H: Matched Exact Set Recovery across the 7 GPU Architectures
    ax_h = fig.add_subplot(gs[2, 1])
    ps.style_ax(ax_h, "y")
    h_arms = [
        ("krawczyk_dag", "Krawczyk (100%)", ps.C_KRAW, ":", "*"),
        ("gpu_newton_dag_full", "Multi-round", ps.C_EXHAUST, "-.", "P"),
        ("log_newton_dag_512", "Rnd Newton (512s)", ps.C_RAND512, "--", "^"),
        ("ours_1s_r15_allconv", "CoFix (1s, Conv)", ps.C_COFIX, "-", "o"),
        ("log_newton_dag_64", "Rnd Newton (64s)", ps.C_RAND64, "--", "^"),
        ("log_newton_dag_16", "Rnd Newton (16s)", ps.C_RAND16, "--", "D"),
    ]
    for mk, lbl, col, ls, mkr in h_arms:
        acc = [par[tk][mk]["set_exact"] for tk, _ in shapes]
        ax_h.plot(xs, acc, color=col, ls=ls, marker=mkr,
                  markersize=(4.2 if mkr == "*" else (3.1 if mk == "ours_1s_r15_allconv" else 2.5)),
                  lw=(1.35 if mk == "ours_1s_r15_allconv" else 0.95), markeredgecolor="white", markeredgewidth=0.3,
                  label=lbl, zorder=(6 if mk == "ours_1s_r15_allconv" else 4))
    ax_h.set_xticks(xs)
    ax_h.set_xticklabels([lb for _, lb in shapes], fontsize=4.55)
    ax_h.set_ylim(-0.02, 1.07)
    ax_h.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_h.set_xlabel("Network architecture")
    ax_h.set_ylabel("Exact set (100 cases)")
    ax_h.set_title("Matched GPU exact set")
    ax_h.legend(loc="lower left", ncol=2, fontsize=3.75, handlelength=0.95, columnspacing=0.35)
    ps.panel_letter(ax_h, "H", x=-0.18, y=1.13)

    # Panel I: Learn-then-Test Certified Coverage Dumbbell (NN -> +Newton) & Unseen AURC
    ax_i = fig.add_subplot(gs[2, 2])
    ps.style_ax(ax_i, "x")
    ltt_models = [
        ("ours_uniform_n6", "Base uniform (n≤6)"),
        ("from_scratch_random_025x_ens", "25% random data"),
        ("from_scratch_active_025x_ens", "CoFix (25% data)"),
        ("ours_full", "CoFix"),
    ]
    yi = np.arange(len(ltt_models))
    for idx, (ak, _) in enumerate(ltt_models):
        # Upper track: alpha = 0.05; Lower track: alpha = 0.10
        for a, dy, col, mkr, lbl in (
            ("0.05", -0.17, ps.C_SCRATCH, "s", "α = 0.05"),
            ("0.10", 0.17, ps.C_COFIX, "o", "α = 0.10"),
        ):
            c0 = sel["ltt"][ak]["0"][a]["pool_unseen"]["cov"]
            c15 = sel["ltt"][ak]["15"][a]["pool_unseen"]["cov"]
            ax_i.hlines(idx + dy, c0, c15, color=col, lw=1.45, zorder=3)
            ax_i.scatter(c0, idx + dy, facecolor="white", edgecolor=col, marker=mkr, s=16, lw=0.85, zorder=5)
            ax_i.scatter(c15, idx + dy, color=col, marker=mkr, s=22, edgecolor="white", lw=0.4,
                         label=(lbl if idx == 0 else None), zorder=6)
        au0 = sel["aurc"][ak]["0"]["unseen"]["aurc"]
        au15 = sel["aurc"][ak]["15"]["unseen"]["aurc"]
        ax_i.text(1.01, idx, f"AURC\n.{int(round(au0*1000)):03d}→.{int(round(au15*1000)):03d}",
                  va="center", ha="left", fontsize=4.05, color=ps.INK2)
    ax_i.set_yticks(yi)
    ax_i.set_yticklabels([x[1] for x in ltt_models], fontsize=4.75)
    ax_i.invert_yaxis()
    ax_i.set_xlim(0.30, 1.28)
    ax_i.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax_i.set_xlabel("Unseen coverage (hollow: NN, solid: +Newton)")
    ax_i.set_title("Learn-then-Test deferral")
    ax_i.legend(loc="lower left", fontsize=4.15, handlelength=0.85)
    ps.panel_letter(ax_i, "I", x=-0.34, y=1.13)

    # Top shared legend for 4.1x training regimes (used in D, E)
    top_leg = [
        Line2D([0], [0], color=col, marker=mkr, lw=(1.4 if aid == "ours_full_ens" else 1.0),
               markersize=3.6, markeredgecolor="white", markeredgewidth=0.35, label=lbl)
        for aid, lbl, col, mkr in fs_arms
    ]
    fig.legend(handles=top_leg, loc="upper center", bbox_to_anchor=(0.53, 0.992), ncol=4, fontsize=5.15)
    ps.save_fig(fig, "figS5_ablations_ops_summary")


if __name__ == "__main__":
    main()
