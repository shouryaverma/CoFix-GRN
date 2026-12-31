"""Figure 4: Component ablations, 4.1x data efficiency, and GPU accuracy-latency Pareto frontier
(9-panel 3x3 Nature layout: Panels A-I).

  A  Step-by-step internal progression (neural only, 3-seed)
  B  Worst-gene (L_inf) and relative-ODE loss paired gains (neural only)
  C  Five-rung zero-retraining decoding ladder on identical weights
  D  Power-SBAL active sampling vs. matched random (paired delta, neural only)
  E  Unbiased InfoBatch dynamic pruning: step/time savings and lossless accuracy
  F  From-scratch 0.25x data efficiency (4.1x fewer simulations) across synthetic and biological suites
  G-I Interleaved single-case RTX 4090 GPU accuracy-latency Pareto frontier (6+6, Diamond DAG, Colorectal)

Usage:
    PYTHONPATH=$REPO python paper/fig4_ablations_efficiency.py
"""
import csv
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
    tim = json.loads((ps.EVAL_FINAL / "metadata/training_timings.json").read_text())
    dec = json.loads((ps.R15_DIR / "decoding_ablation/decoding_ablation_summary.json").read_text())
    par = json.loads((ps.EXT_DIR / "latency_pareto_v2.json").read_text())["stats"]

    fig = plt.figure(figsize=(ps.FULL_W, 152.0 * ps.MM))
    gs = GridSpec(
        3, 3, figure=fig,
        height_ratios=[1.04, 1.02, 1.02],
        hspace=0.45, wspace=0.35,
        left=0.075, right=0.988, top=0.965, bottom=0.105,
    )

    # ------------------------------------------------------------------
    # Panel A: Step-by-Step Internal Progression (Count Exact, neural only)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    ps.style_ax(ax_a, "y")
    prog_arms = [
        ("ours_no_count_head_ens", "w/o count head", ps.C_NOCNT),
        ("ours_uniform_n6_ens", "Base uniform (n ≤ 6)", ps.C_UNIF),
        ("ours_active_ib_n6_ens", "+ Active & pruning (n ≤ 6)", ps.C_ACT6),
        ("ours_active_n8_calib_ens", "+ Active n ≤ 8 & calib", ps.C_ACT8),
        ("ours_full_ens", "CoFix (NN: +L∞ & Rel-ODE)", ps.C_COFIX),
    ]
    a_grps = [("unseen", "Unseen\npairs"), ("dags", "Multi-SCC\nDAGs"), ("scc_9_10", "SCC\n9–10*")]
    xa = np.arange(len(a_grps))
    bw_a = 0.148
    ax_a.axvspan(1.52, 2.48, color=ps.SHADE, zorder=0)
    for ai, (aid, lbl, col) in enumerate(prog_arms):
        offs = (ai - 2.0) * bw_a
        px, vals, elo, ehi = [], [], [], []
        for gi, (gk, _) in enumerate(a_grps):
            if aid == "ours_no_count_head_ens" and gk == "scc_9_10":
                continue
            v, lo, hi = ps.eval_single(aid, gk, 0)["count"]
            px.append(gi + offs)
            vals.append(v)
            elo.append(max(0.0, v - lo))
            ehi.append(max(0.0, hi - v))
        ax_a.bar(px, vals, width=bw_a, color=col, edgecolor="white", lw=0.3, label=lbl, zorder=3)
        ax_a.errorbar(px, vals, yerr=[elo, ehi], fmt="none", ecolor=ps.INK,
                      elinewidth=0.4, capsize=0.8, zorder=4)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([gl for _, gl in a_grps])
    ax_a.set_xlim(-0.50, 2.50)
    ax_a.set_ylim(0.40, 1.08)
    ax_a.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylabel("Exact count (NN)")
    ax_a.set_title("Model progression")
    ax_a.legend(loc="upper center", ncol=2, fontsize=4.05, handlelength=0.8, columnspacing=0.45, labelspacing=0.18)
    ps.panel_letter(ax_a, "A", x=-0.24, y=1.13)

    # ------------------------------------------------------------------
    # Panel B: Worst-Gene (L_inf) + Relative-ODE Paired Gains (R = 0)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    ps.style_ax(ax_b, "x")
    b_grps = [("6p6", "6+6"), ("unseen", "Unseen pairs"), ("pairs_7_8", "Pairs (7, 8)"),
              ("scc_9_10", "SCC 9–10*"), ("9p3", "9+3*")]
    yb = np.arange(len(b_grps))
    ax_b.axvline(0.0, color=ps.SPINE, lw=0.65, ls="--", zorder=1)
    ax_b.axhspan(2.55, 4.45, color=ps.SHADE, zorder=0)
    for mk, mlbl, col, mkr, dy in (
        ("fp_hd", "Position recall", ps.C_COFIX, "s", -0.17),
        ("stab_acc", "Stability", ps.C_RAND64, "^", 0.17),
    ):
        ds_v, elo, ehi = [], [], []
        for gk, _ in b_grps:
            d, lo, hi = ps.eval_paired("ours_full_ens", 0, "ours_active_n8_calib_ens", 0, gk)[mk]
            ds_v.append(100.0 * d)
            elo.append(max(0.0, 100.0 * (d - lo)))
            ehi.append(max(0.0, 100.0 * (hi - d)))
        ax_b.errorbar(ds_v, yb + dy, xerr=[elo, ehi], fmt=mkr, color=col, markersize=3.0,
                      lw=0.8, capsize=1.2, markeredgecolor="white", markeredgewidth=0.3, label=mlbl, zorder=4)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([gl for _, gl in b_grps])
    ax_b.invert_yaxis()
    ax_b.set_xlim(-1.2, 9.2)
    ax_b.set_xlabel("Gain vs. mean loss (pp, NN)")
    ax_b.set_title(r"$L_\infty$ and relative-ODE loss")
    ax_b.legend(loc="lower left", fontsize=4.35, handlelength=0.85, labelspacing=0.20)
    ps.panel_letter(ax_b, "B", x=-0.28, y=1.13)

    # ------------------------------------------------------------------
    # Panel C: Zero-Retraining 5-Rung Decoding Ladder (Identical Weights)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    ps.style_ax(ax_c, "y")
    rungs = [
        ("pure_ml_r0", "NN"),
        ("update_x_r15", "Linear"),
        ("log_newton_exact_stab_r15", "Log-\nNewton"),
        ("log_newton_keep_converged_r15", "All\nconv."),
        ("brouwer_verified_r15", "Brouwer"),
    ]
    xr = np.arange(len(rungs))
    dec_curves = [
        ("test_6p6", "set_exact", "6+6 exact set", ps.C_COFIX, "-", "o"),
        ("test_6p6", "count_exact", "6+6 count", ps.C_NEURAL, "--", "o"),
        ("racipe_krumsiek", "set_exact", "Myeloid exact set", ps.C_RAND16, "-", "s"),
        ("racipe_krumsiek", "count_exact", "Myeloid count", ps.C_RAND16_MD, "--", "s"),
    ]
    for sk, mk, lbl, col, ls, mkr in dec_curves:
        ys = [dec[sk][rk][mk] for rk, _ in rungs]
        ax_c.plot(xr, ys, color=col, ls=ls, marker=mkr, markersize=3.2, lw=1.15,
                  markeredgecolor="white", markeredgewidth=0.35, label=lbl, zorder=4)
    ax_c.set_xticks(xr)
    ax_c.set_xticklabels([lb for _, lb in rungs], fontsize=5.0)
    ax_c.set_xlim(-0.25, 4.25)
    ax_c.set_ylim(0.08, 0.92)
    ax_c.set_yticks([0.1, 0.3, 0.5, 0.7, 0.9])
    ax_c.set_ylabel("Exact set / count")
    ax_c.set_title("Zero-retraining decoding")
    ax_c.legend(loc="lower right", ncol=2, fontsize=4.15, handlelength=1.05, columnspacing=0.45)
    ps.panel_letter(ax_c, "C", x=-0.18, y=1.13)

    # ------------------------------------------------------------------
    # Panel D: Power-SBAL Active vs. Matched Random (Paired Delta, R=0)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 0])
    ps.style_ax(ax_d, "x")
    d_rows = [
        ("n ≤ 6: Unseen", "ours_active_n6_ens", "ours_random_n6_ens", "unseen"),
        ("n ≤ 6: DAGs", "ours_active_n6_ens", "ours_random_n6_ens", "dags"),
        ("n ≤ 8: Pairs (7,8)", "ours_active_n8_ens", "ours_random_n8_ens", "pairs_7_8"),
        ("n ≤ 8: SCC 9–10*", "ours_active_n8_ens", "ours_random_n8_ens", "scc_9_10"),
        ("25% data: Unseen", "from_scratch_active_025x_ens", "from_scratch_random_025x_ens", "unseen"),
        ("25% data: DAGs", "from_scratch_active_025x_ens", "from_scratch_random_025x_ens", "dags"),
    ]
    yd = np.arange(len(d_rows))
    ax_d.axvline(0.0, color=ps.SPINE, lw=0.65, ls="--", zorder=1)
    ax_d.axhline(1.5, color=ps.RULE, lw=0.5, ls=":", zorder=1)
    ax_d.axhline(3.5, color=ps.RULE, lw=0.5, ls=":", zorder=1)
    for mk, mlbl, col, mkr, dy in (
        ("count", "Count", ps.C_NEURAL, "o", -0.18),
        ("fp_hd", "Recall", ps.C_COFIX, "s", 0.0),
        ("stab_acc", "Stability", ps.C_RAND64, "^", 0.18),
    ):
        ds_v, elo, ehi = [], [], []
        for _, aa, ab, gk in d_rows:
            d, lo, hi = ps.eval_paired(aa, 0, ab, 0, gk)[mk]
            ds_v.append(100.0 * d)
            elo.append(max(0.0, 100.0 * (d - lo)))
            ehi.append(max(0.0, 100.0 * (hi - d)))
        ax_d.errorbar(ds_v, yd + dy, xerr=[elo, ehi], fmt=mkr, color=col, markersize=2.7,
                      lw=0.75, capsize=1.1, markeredgecolor="white", markeredgewidth=0.3, label=mlbl, zorder=4)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([r[0] for r in d_rows], fontsize=5.0)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-2.6, 4.4)
    ax_d.set_xlabel("Active − random (pp, NN)")
    ax_d.set_title("Power-SBAL active sampling")
    ax_d.legend(loc="lower left", fontsize=4.25, handlelength=0.85, labelspacing=0.18)
    ps.panel_letter(ax_d, "D", x=-0.30, y=1.13)

    # ------------------------------------------------------------------
    # Panel E: Unbiased InfoBatch Pruning (Compute Savings + Lossless Delta)
    # ------------------------------------------------------------------
    ax_e = fig.add_subplot(gs[1, 1])
    ps.style_ax(ax_e, "x")
    st_a6, _ = ps.timing_stats(tim, [f"ours_active_n6_seed{s}" for s in (0, 1, 2)])
    st_ib6, _ = ps.timing_stats(tim, [f"ours_active_ib_n6_seed{s}" for s in (0, 1, 2)])
    st_a8, _ = ps.timing_stats(tim, [f"ours_active_n8_seed{s}" for s in (0, 1, 2)])
    st_ib8, _ = ps.timing_stats(tim, [f"ours_active_ib_n8_seed{s}" for s in (0, 1, 2)])
    save6 = 100.0 * (1.0 - st_ib6 / st_a6)
    save8 = 100.0 * (1.0 - st_ib8 / st_a8)

    e_rows = [
        ("n ≤ 6: Unseen", "ours_active_ib_n6_ens", "ours_active_n6_ens", "unseen"),
        ("n ≤ 6: DAGs", "ours_active_ib_n6_ens", "ours_active_n6_ens", "dags"),
        ("n ≤ 8: Pairs", "ours_active_ib_n8_ens", "ours_active_n8_ens", "pairs_7_8"),
        ("n ≤ 8: 9–10*", "ours_active_ib_n8_ens", "ours_active_n8_ens", "scc_9_10"),
    ]
    ye = np.arange(len(e_rows))
    ax_e.axvline(0.0, color=ps.SPINE, lw=0.65, ls="--", zorder=1)
    ax_e.axhline(1.5, color=ps.RULE, lw=0.5, ls=":", zorder=1)
    for mk, col, mkr, dy in (("count", ps.C_NEURAL, "o", -0.18), ("fp_hd", ps.C_COFIX, "s", 0.0), ("stab_acc", ps.C_RAND64, "^", 0.18)):
        ds_v, elo, ehi = [], [], []
        for _, aa, ab, gk in e_rows:
            d, lo, hi = ps.eval_paired(aa, 0, ab, 0, gk)[mk]
            ds_v.append(100.0 * d)
            elo.append(max(0.0, 100.0 * (d - lo)))
            ehi.append(max(0.0, 100.0 * (hi - d)))
        ax_e.errorbar(ds_v, ye + dy, xerr=[elo, ehi], fmt=mkr, color=col, markersize=2.7,
                      lw=0.75, capsize=1.1, markeredgecolor="white", markeredgewidth=0.3, zorder=4)
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([r[0] for r in e_rows], fontsize=5.0)
    ax_e.invert_yaxis()
    ax_e.set_xlim(-2.6, 2.6)
    ax_e.set_xlabel("InfoBatch − standard (pp)")
    ax_e.set_title(f"InfoBatch pruning (−{0.5*(save6+save8):.0f}% steps)")
    ps.panel_letter(ax_e, "E", x=-0.28, y=1.13)

    # ------------------------------------------------------------------
    # Panel F: 4.1x From-Scratch Data Efficiency (R = 15 across suites)
    # ------------------------------------------------------------------
    ax_f = fig.add_subplot(gs[1, 2])
    ps.style_ax(ax_f, "y")
    with open(ps.EVAL_FINAL / "bio_ops/real_grn/ours_full_r0/summary.csv", newline="") as fh:
        all_real = [r["name"] for r in csv.DictReader(fh)]

    f_suites = ["Unseen\npairs", "DAGs", "SCC\n9–10*", "84 Real\nGRNs", "RACIPE\n(4k)"]
    f_arms = [
        ("ours_uniform_n6_ens", "ours_uniform_n6", ps.NAMES["cofix_unif"], ps.C_UNIF),
        ("from_scratch_random_025x_ens", "from_scratch_random_025x_ens", ps.NAMES["rand_025"], ps.C_RAND_CTRL),
        ("from_scratch_active_025x_ens", "from_scratch_active_025x_ens", ps.NAMES["cofix_025"], ps.C_SCRATCH),
        ("ours_full_ens", "ours_full", ps.NAMES["cofix"], ps.C_COFIX),
    ]
    xf = np.arange(len(f_suites))
    bwf = 0.19
    for ai, (s_aid, b_tag, lbl, col) in enumerate(f_arms):
        offs = (ai - 1.5) * bwf
        vals, elo, ehi = [], [], []
        for gk in ("unseen", "dags", "scc_9_10"):
            v, lo, hi = ps.eval_single(s_aid, gk, 15)["count"]
            vals.append(v); elo.append(max(0.0, v - lo)); ehi.append(max(0.0, hi - v))
        v, lo, hi = ps.boot_real(ps.load_real_arrays(b_tag, 15, all_real))["count"]
        vals.append(v); elo.append(max(0.0, v - lo)); ehi.append(max(0.0, hi - v))
        st = ps.boot_racipe(ps.load_racipe_arrays(b_tag, "all", 15, ["krumsiek2011", "shin2025"]))["count"]
        vals.append(st["val"]); elo.append(max(0.0, st["val"] - st["lo"])); ehi.append(max(0.0, st["hi"] - st["val"]))
        ax_f.bar(xf + offs, vals, width=bwf, color=col, edgecolor="white", lw=0.3, label=lbl, zorder=3)
        ax_f.errorbar(xf + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=ps.INK,
                      elinewidth=0.4, capsize=0.75, zorder=4)
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(f_suites, fontsize=5.0)
    ax_f.set_xlim(-0.50, len(f_suites) - 0.50)
    ax_f.set_ylim(0.35, 1.15)
    ax_f.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax_f.set_ylabel("Exact count accuracy")
    ax_f.set_title("4.1× simulation efficiency")
    ax_f.legend(loc="upper center", ncol=2, fontsize=4.0, handlelength=0.8, columnspacing=0.45, labelspacing=0.18)
    ps.panel_letter(ax_f, "F", x=-0.20, y=1.13)

    # ------------------------------------------------------------------
    # Panels G-I: Interleaved GPU Exact-Set Accuracy-Latency Pareto Frontier
    # ------------------------------------------------------------------
    pareto_methods = [
        ("ours_1s_r0", ps.NAMES["cofix_1s_r0"], ps.C_NEURAL, "o", 22, True),
        ("ours_1s_r15_allconv", ps.NAMES["cofix_1s"], ps.C_COFIX, "o", 32, True),
        ("ours_3s_r15_allconv", ps.NAMES["cofix_3s_ac"], ps.C_SCRATCH, "s", 24, True),
        ("log_newton_dag_16", ps.NAMES["rand_dag16"], ps.C_RAND16, "D", 20, False),
        ("log_newton_dag_64", ps.NAMES["rand_dag64"], ps.C_RAND64, "^", 22, False),
        ("log_newton_dag_512", "Random Newton (DAG, 128–512s)", ps.C_RAND512, "^", 26, False),
        ("ode_32ic", ps.NAMES["ode"], ps.C_ODE, "v", 20, False),
        ("gpu_newton_dag_full", ps.NAMES["exhaustive"], ps.C_EXHAUST, "P", 26, False),
        ("krawczyk_dag", ps.NAMES["krawczyk"], ps.C_KRAW, "*", 44, False),
    ]
    rand_chain = [
        ("log_newton_dag_16", "16"),
        ("log_newton_dag_64", "64"),
        ("log_newton_dag_128", "128"),
        ("log_newton_dag_256", "256"),
        ("log_newton_dag_512", "512"),
    ]
    targets = [
        ("test_6p6", "6+6 (12 genes)", "G"),
        ("test_scc10", "Unseen SCC 10* (10 genes)", "H"),
        ("racipe_shin", "Colorectal switch (15 genes)", "I"),
    ]
    for ci, (tkey, title, letter) in enumerate(targets):
        ax = fig.add_subplot(gs[2, ci])
        st = par[tkey]
        ps.style_ax(ax, "both")

        all_keys = [m for m, *_ in pareto_methods] + ["log_newton_dag_128", "log_newton_dag_256", "log_newton_dag_512_s60"]
        pts = sorted([(st[m]["median_ms"], st[m]["set_exact"]) for m in all_keys])
        fx, fy, best_y = [], [], -1.0
        for px, py in pts:
            if py > best_y + 1e-9:
                fx.append(px); fy.append(py); best_y = py
        ax.plot(fx, fy, color=ps.C_COFIX, lw=1.0, ls="--", alpha=0.55, zorder=2)

        # Connected Random Newton seed sweep (16 -> 64 -> 128 -> 256 -> 512)
        rx = [st[k]["median_ms"] for k, _ in rand_chain]
        ry = [st[k]["set_exact"] for k, _ in rand_chain]
        ax.plot(rx, ry, color=ps.C_RAND512, lw=0.85, ls=":", alpha=0.85, zorder=3)
        for k, tag in rand_chain[2:4]:
            ax.scatter([st[k]["median_ms"]], [st[k]["set_exact"]], facecolor="white",
                       edgecolor=ps.C_RAND512, marker="^", s=16, lw=0.75, zorder=4)
        # 512s R=60 hollow marker
        ax.scatter([st["log_newton_dag_512_s60"]["median_ms"]], [st["log_newton_dag_512_s60"]["set_exact"]],
                   facecolor="white", edgecolor=ps.C_RAND512, marker="^", s=18, lw=0.75, zorder=4)

        for mk, _, col, mkr, sz, is_ours in pareto_methods:
            ax.scatter([st[mk]["median_ms"]], [st[mk]["set_exact"]], color=col, marker=mkr, s=sz,
                       edgecolor=(ps.INK if is_ours else "white"), lw=(0.5 if is_ours else 0.35),
                       zorder=7 if is_ours else 5)

        # Compact annotations for 512s and 1-seed CoFix
        ax.annotate("512s", xy=(st["log_newton_dag_512"]["median_ms"], st["log_newton_dag_512"]["set_exact"]),
                    xytext=(4, 4 if ci != 1 else -8), textcoords="offset points",
                    fontsize=4.2, color=ps.C_RAND512, fontweight="bold")
        ax.annotate("1s", xy=(st["ours_1s_r15_allconv"]["median_ms"], st["ours_1s_r15_allconv"]["set_exact"]),
                    xytext=(-10, 4), textcoords="offset points",
                    fontsize=4.2, color=ps.C_COFIX, fontweight="bold")

        ax.set_xscale("log")
        xmin = max(2.5, 0.72 * min(st[m]["median_ms"] for m in all_keys))
        xmax = max(220.0, 1.55 * max(st[m]["median_ms"] for m in all_keys))
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(-0.04, 1.07)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("Median GPU latency (ms / case)")
        ax.set_title(title)
        if ci == 0:
            ax.set_ylabel("Exact set recovery")
        ps.panel_letter(ax, letter, x=-0.22 if ci == 0 else -0.18, y=1.13)

    leg_h = [
        Line2D([0], [0], marker=mkr, color="none", markerfacecolor=col,
               markeredgecolor=(ps.INK if is_o else "white"), markeredgewidth=0.45,
               markersize=(5.2 if mkr == "*" else 4.0), label=lbl)
        for _, lbl, col, mkr, _, is_o in pareto_methods
    ]
    fig.legend(handles=leg_h, loc="lower center", bbox_to_anchor=(0.52, 0.004), ncol=3, fontsize=4.95)
    ps.save_fig(fig, "fig4_ablations_efficiency")


if __name__ == "__main__":
    main()
