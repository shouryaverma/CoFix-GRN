"""SI Figure S1: Training budget, multistable yield, from-scratch 0.25x efficiency, and complete
internal progression across synthetic and biological benchmarks (9-panel 3x3 Nature layout: A-I).

Usage:
    PYTHONPATH=$REPO python paper/figS1_training_efficiency.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402


def main():
    ps.set_nature_style()
    bud = ps.load_from_scratch_budget()

    with open(ps.EVAL_FINAL / "bio_ops/real_grn/ours_full_r0/summary.csv", newline="") as fh:
        rrows = list(csv.DictReader(fh))
    all_real = [r["name"] for r in rrows]
    real_2_6 = [r["name"] for r in rrows if 2 <= int(r["max_scc"]) <= 6]
    real_7_10 = [r["name"] for r in rrows if 7 <= int(r["max_scc"]) <= 10]
    real_9_10 = [r["name"] for r in rrows if int(r["max_scc"]) in (9, 10)]

    fig = plt.figure(figsize=(ps.FULL_W, 152.0 * ps.MM))
    gs = GridSpec(
        3, 3, figure=fig,
        height_ratios=[0.88, 1.06, 1.06],
        hspace=0.45, wspace=0.27,
        left=0.072, right=0.988, top=0.905, bottom=0.062,
    )

    # ------------------------------------------------------------------
    # Panels A-C: Simulation budget, compute steps, and multistable yield
    # ------------------------------------------------------------------
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    y_lbls = ["Base uniform\n(n ≤ 6)", "25% random\ndata (n ≤ 8)", "CoFix\n(25% data)"]
    yp = np.arange(3)
    bcols = [ps.C_UNIF, ps.C_RAND_CTRL, ps.C_SCRATCH]

    ps.style_ax(ax_a, "x")
    sys_v = [bud["n_a"] / 1e6, bud["n_rnd"] / 1e6, bud["n_act"] / 1e6]
    ax_a.barh(yp, sys_v, height=0.52, color=bcols, edgecolor="white", lw=0.4, zorder=3)
    for i, v in enumerate(sys_v):
        ax_a.text(v + 0.05, i, f"{v:.2f}M", va="center", ha="left", fontsize=5.2, color=ps.INK)
    ax_a.set_yticks(yp)
    ax_a.set_yticklabels(y_lbls, fontsize=5.0)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 2.85)
    ax_a.set_xlabel("Solved training systems (×10⁶)")
    ax_a.set_title("Simulation budget")
    ps.panel_letter(ax_a, "A", x=-0.30, y=1.16)

    ps.style_ax(ax_b, "x")
    st_v = [bud["unif_steps_mean"] / 1e3, bud["rnd_steps_mean"] / 1e3, bud["act_steps_mean"] / 1e3]
    sc_v = bud["scorer_steps"] / 1e3
    ax_b.barh(yp, st_v, height=0.52, color=bcols, edgecolor="white", lw=0.4, zorder=3)
    ax_b.barh([2], [sc_v], left=[st_v[2]], height=0.52, color="#8EB6C0", edgecolor="white", lw=0.4, zorder=3)
    ax_b.text(st_v[0] + 3, 0, f"{st_v[0]:.0f}k", va="center", ha="left", fontsize=5.1)
    ax_b.text(st_v[1] + 3, 1, f"{st_v[1]:.0f}k ({bud['rnd_train_s_mean']/60:.0f}m)", va="center", ha="left", fontsize=5.0)
    ax_b.text(st_v[2] + sc_v + 3, 2, f"{st_v[2]:.0f}k+{sc_v:.0f}k ({bud['act_train_s_mean']/60:.0f}m)", va="center", ha="left", fontsize=4.8)
    ax_b.set_yticks(yp)
    ax_b.set_yticklabels(["", "", ""])
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 195)
    ax_b.set_xlabel("Optimizer steps / seed (×10³)")
    ax_b.set_title("Compute budget")
    ps.panel_letter(ax_b, "B", x=-0.12, y=1.16)

    ps.style_ax(ax_c, "y")
    ns = [2, 3, 4, 5, 6, 7, 8]
    xn = np.arange(len(ns))
    r_y = [100.0 * bud["rnd_meta"]["by_n"][str(n)]["frac_k_ge_3"] for n in ns]
    a_y = [100.0 * bud["act_meta"]["by_n"][str(n)]["frac_k_ge_3"] for n in ns]
    ax_c.bar(xn - 0.18, r_y, width=0.34, color=ps.C_RAND_CTRL, edgecolor="white", lw=0.35, label="Random", zorder=3)
    ax_c.bar(xn + 0.18, a_y, width=0.34, color=ps.C_SCRATCH, edgecolor="white", lw=0.35, label="Power-SBAL", zorder=3)
    ax_c.set_xticks(xn)
    ax_c.set_xticklabels([f"{n}" for n in ns])
    ax_c.set_ylim(0, 62)
    ax_c.set_yticks([0, 20, 40, 60])
    ax_c.set_xlabel("SCC size (genes)")
    ax_c.set_ylabel("Multistable share, $k \\geq 3$ (%)")
    ax_c.set_title("Active multistable enrichment")
    ax_c.legend(loc="upper left", ncol=2, fontsize=4.4, handlelength=0.85, columnspacing=0.5)
    ps.panel_letter(ax_c, "C", x=-0.18, y=1.16)

    # ------------------------------------------------------------------
    # Panels D-F: Complete Internal Progression on Synthetic Benchmarks
    # ------------------------------------------------------------------
    prog_arms = [
        ("ours_uniform_n6_ens", "ours_uniform_n6", ps.NAMES["cofix_unif"], ps.C_UNIF, True),
        ("ours_active_ib_n6_ens", "ours_active_ib_n6", "+ Active & pruning (n ≤ 6)", ps.C_ACT6, False),
        ("ours_active_n8_calib_ens", "ours_active_n8_calib", "+ Active n ≤ 8 & calib", ps.C_ACT8, False),
        ("from_scratch_random_025x_ens", "from_scratch_random_025x_ens", ps.NAMES["rand_025"], ps.C_RAND_CTRL, True),
        ("from_scratch_active_025x_ens", "from_scratch_active_025x_ens", ps.NAMES["cofix_025"], ps.C_SCRATCH, True),
        ("ours_full_ens", "ours_full", "CoFix (full)", ps.C_COFIX, True),
    ]
    syn_grps = [("train", "Train"), ("6p6", "6+6"), ("unseen", "Unseen"),
                ("dags", "DAGs"), ("pairs_7_8", "Pairs\n(7,8)"), ("scc_9_10", "SCC\n9–10*")]
    xs = np.arange(len(syn_grps))
    bw = 0.132
    center = 0.5 * (len(prog_arms) - 1)

    for ci, ((mk, mtitle), letter) in enumerate(zip(ps.METRICS, ("D", "E", "F"))):
        ax = fig.add_subplot(gs[1, ci])
        ax.axvspan(4.52, 5.48, color=ps.SHADE, zorder=0)
        ps.style_ax(ax, "y")
        for ai, (s_aid, _, _, col, has_r15) in enumerate(prog_arms):
            offs = (ai - center) * bw
            vals, elo, ehi = [], [], []
            for gk, _ in syn_grps:
                v, lo, hi = ps.eval_single(s_aid, gk, 0)[mk]
                vals.append(v); elo.append(max(0.0, v - lo)); ehi.append(max(0.0, hi - v))
            ax.bar(xs + offs, vals, width=bw, color=col, edgecolor="white", lw=0.25, zorder=3)
            ax.errorbar(xs + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=ps.INK,
                        elinewidth=0.35, capsize=0.65, zorder=4)
            if has_r15:
                r15_v = [ps.eval_single(s_aid, gk, 15)[mk][0] for gk, _ in syn_grps]
                ax.scatter(xs + offs, r15_v, marker="D", s=10, facecolor="white", edgecolor=col, lw=0.7, zorder=6)
        ax.set_xticks(xs)
        ax.set_xticklabels([gl for _, gl in syn_grps], fontsize=4.9)
        ax.set_xlim(-0.52, len(syn_grps) - 0.48)
        ax.set_ylim(0.40, 1.03)
        ax.set_yticks([0.4, 0.6, 0.8, 1.0])
        ax.set_title(mtitle)
        if ci == 0:
            ax.set_ylabel("Synthetic benchmarks")
        ps.panel_letter(ax, letter, x=-0.18 if ci == 0 else -0.14, y=1.13)

    # ------------------------------------------------------------------
    # Panels G-I: Complete Internal Progression on Biological Benchmarks
    # ------------------------------------------------------------------
    bio_arms = [
        ("ours_uniform_n6", ps.C_UNIF, True),
        ("ours_active_n8_calib", ps.C_ACT8, False),
        ("from_scratch_random_025x_ens", ps.C_RAND_CTRL, True),
        ("from_scratch_active_025x_ens", ps.C_SCRATCH, True),
        ("ours_full", ps.C_COFIX, True),
    ]
    bio_grps = [
        ("real", all_real, "All 84"),
        ("real", real_2_6, "2–6"),
        ("real", real_7_10, "7–10"),
        ("real", real_9_10, "9–10*"),
        ("racipe", ("all", ["krumsiek2011", "shin2025"]), "RACIPE\n4k"),
        ("racipe", ("matched", ["krumsiek2011"]), "Myel.\nmatch"),
        ("racipe", ("matched", ["shin2025"]), "Color.\nmatch"),
    ]
    xb = np.arange(len(bio_grps))
    bwb = 0.155
    cbio = 0.5 * (len(bio_arms) - 1)
    bio_metrics = [
        ("count", "count", "Exact count accuracy"),
        ("fp_hd", "recall", "Position / total recall"),
        ("stab_acc", "stable_recall", "Stability / stable recall"),
    ]
    for ci, ((mk_r, mk_c, mtitle), letter) in enumerate(zip(bio_metrics, ("G", "H", "I"))):
        ax = fig.add_subplot(gs[2, ci])
        ax.axvspan(2.52, 3.48, color=ps.SHADE, zorder=0)
        ax.axvline(3.5, color=ps.RULE, lw=0.6, ls="--", zorder=1)
        ps.style_ax(ax, "y")
        for ai, (btag, col, has_r15) in enumerate(bio_arms):
            offs = (ai - cbio) * bwb
            vals, elo, ehi, r15_v = [], [], [], []
            for kind, arg, _ in bio_grps:
                if kind == "real":
                    v, lo, hi = ps.boot_real(ps.load_real_arrays(btag, 0, arg))[mk_r]
                    vals.append(v); elo.append(max(0.0, v - lo)); ehi.append(max(0.0, hi - v))
                    if has_r15:
                        r15_v.append(ps.boot_real(ps.load_real_arrays(btag, 15, arg))[mk_r][0])
                else:
                    sub, nets = arg
                    st = ps.boot_racipe(ps.load_racipe_arrays(btag, sub, 0, nets))[mk_c]
                    vals.append(st["val"]); elo.append(max(0.0, st["val"] - st["lo"])); ehi.append(max(0.0, st["hi"] - st["val"]))
                    if has_r15:
                        r15_v.append(ps.boot_racipe(ps.load_racipe_arrays(btag, sub, 15, nets))[mk_c]["val"])
            ax.bar(xb + offs, vals, width=bwb, color=col, edgecolor="white", lw=0.25, zorder=3)
            ax.errorbar(xb + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=ps.INK,
                        elinewidth=0.35, capsize=0.6, zorder=4)
            if has_r15:
                ax.scatter(xb + offs, r15_v, marker="D", s=9, facecolor="white", edgecolor=col, lw=0.7, zorder=6)
        ax.set_xticks(xb)
        ax.set_xticklabels([g[2] for g in bio_grps], fontsize=4.6)
        ax.set_xlim(-0.52, len(bio_grps) - 0.48)
        ax.set_ylim(0.15, 1.04)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(mtitle)
        if ci == 0:
            ax.set_ylabel("Zero-shot biological")
        ps.panel_letter(ax, letter, x=-0.18 if ci == 0 else -0.14, y=1.13)

    leg_h = [Patch(facecolor=col, edgecolor="white", label=lbl) for _, _, lbl, col, _ in prog_arms] + [
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor=ps.SPINE, markeredgewidth=0.75, markersize=3.8, label="+ Newton (R = 15)"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.52, 0.996), ncol=4, fontsize=5.1)
    ps.save_fig(fig, "figS1_training_efficiency")


if __name__ == "__main__":
    main()
