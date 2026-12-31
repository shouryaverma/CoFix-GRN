"""Figure 5: Zero-shot biological transfer to 84 published GRNs, 4,000 RACIPE cell-fate circuits,
controlled 2- to 14-gene SCC size sweep, and Jacobian stability-class dissection
(9-panel 3x3 Nature layout: Panels A-I).

Usage:
    PYTHONPATH=$REPO python paper/fig5_bio_transfer.py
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

    with open(ps.EVAL_FINAL / "bio_ops/real_grn/ours_full_r0/summary.csv", newline="") as fh:
        rrows = list(csv.DictReader(fh))
    real_grps = [
        ("All 84", [r["name"] for r in rrows]),
        ("2–6", [r["name"] for r in rrows if 2 <= int(r["max_scc"]) <= 6]),
        ("7–10", [r["name"] for r in rrows if 7 <= int(r["max_scc"]) <= 10]),
        ("9–10*", [r["name"] for r in rrows if int(r["max_scc"]) in (9, 10)]),
    ]
    methods = [
        ("compositional_mlp", 0, ps.NAMES["mlp"], ps.C_MLP),
        ("ode_32ic", 0, ps.NAMES["ode"], ps.C_ODE),
        ("log_newton_dag_16", 15, ps.NAMES["rand_dag16"], ps.C_RAND16),
        ("log_newton_dag_64", 15, ps.NAMES["rand_dag64"], ps.C_RAND64),
        ("ours_full", 0, ps.NAMES["cofix_r0"], ps.C_NEURAL),
        ("ours_full", 15, ps.NAMES["cofix"], ps.C_COFIX),
    ]

    sw = json.loads((ps.BIO_DIR / "size_sweep/summary.json").read_text())["sources"]
    fail = json.loads((ps.BIO_DIR / "failure_v2/all/tol_0.1/summary.json").read_text())

    fig = plt.figure(figsize=(ps.FULL_W, 152.0 * ps.MM))
    gs = GridSpec(
        3, 3, figure=fig,
        height_ratios=[1.0, 1.0, 1.02],
        hspace=0.44, wspace=0.26,
        left=0.068, right=0.988, top=0.905, bottom=0.062,
    )

    xr = np.arange(len(real_grps))
    bw = 0.132
    center = 0.5 * (len(methods) - 1)

    # ------------------------------------------------------------------
    # Panels A-C: 84 Published Biological GRNs (4,200 parameter draws)
    # ------------------------------------------------------------------
    real_metrics = [
        ("set_exact", "Exact set recovery"),
        ("fp_hd", "Position recall"),
        ("stab_acc", "Stability accuracy"),
    ]
    for ci, ((mk, mtitle), letter) in enumerate(zip(real_metrics, ("A", "B", "C"))):
        ax = fig.add_subplot(gs[0, ci])
        ax.axvspan(2.52, 3.48, color=ps.SHADE, zorder=0)
        ax.axvline(0.5, color=ps.RULE, lw=0.55, ls=":", zorder=1)
        ps.style_ax(ax, "y")

        for mi, (atag, R, _, col) in enumerate(methods):
            offs = (mi - center) * bw
            vals, elo, ehi = [], [], []
            for _, nms in real_grps:
                b = ps.boot_real(ps.load_real_arrays(atag, R, nms))[mk]
                vals.append(b[0])
                elo.append(max(0.0, b[0] - b[1]))
                ehi.append(max(0.0, b[2] - b[0]))
            ax.bar(xr + offs, vals, width=bw, color=col, edgecolor="white", lw=0.3, zorder=3)
            ax.errorbar(xr + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=ps.INK,
                        elinewidth=0.42, capsize=0.85, capthick=0.42, zorder=4)

        ax.set_xticks(xr)
        ax.set_xticklabels([gl for gl, _ in real_grps])
        ax.set_xlim(-0.50, len(real_grps) - 0.50)
        ax.set_ylim(0.0, 1.06)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("Largest SCC size (genes)")
        ax.set_title(mtitle)
        if ci == 0:
            ax.set_ylabel("84 published GRNs")
        ps.panel_letter(ax, letter, x=-0.18 if ci == 0 else -0.14, y=1.14)

    # ------------------------------------------------------------------
    # Panels D-F: 4,000 Certified RACIPE Circuits (Myeloid & Colorectal)
    # ------------------------------------------------------------------
    rac_specs = [
        ("all", ["krumsiek2011"], "Myeloid\nall"),
        ("all", ["shin2025"], "Colorectal\nall"),
        ("matched", ["krumsiek2011"], "Myeloid\nmatch"),
        ("matched", ["shin2025"], "Colorectal\nmatch"),
    ]
    rac_metrics = [
        ("set_exact", "Exact set recovery"),
        ("recall", "Total fixed-point recall"),
        ("stable_recall", "Stable-attractor recall"),
    ]
    xrc = np.arange(len(rac_specs))
    for ci, ((mk, mtitle), letter) in enumerate(zip(rac_metrics, ("D", "E", "F"))):
        ax = fig.add_subplot(gs[1, ci])
        ax.axvspan(1.52, 3.48, color=ps.SHADE, zorder=0)
        ax.axvline(1.5, color=ps.RULE, lw=0.6, ls="--", zorder=1)
        ps.style_ax(ax, "y")

        for mi, (atag, R, _, col) in enumerate(methods):
            offs = (mi - center) * bw
            vals, elo, ehi = [], [], []
            for sub, nets, _ in rac_specs:
                st = ps.boot_racipe(ps.load_racipe_arrays(atag, sub, R, nets))[mk]
                vals.append(st["val"])
                elo.append(max(0.0, st["val"] - st["lo"]))
                ehi.append(max(0.0, st["hi"] - st["val"]))
            ax.bar(xrc + offs, vals, width=bw, color=col, edgecolor="white", lw=0.3, zorder=3)
            ax.errorbar(xrc + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=ps.INK,
                        elinewidth=0.42, capsize=0.85, capthick=0.42, zorder=4)

        ax.set_xticks(xrc)
        ax.set_xticklabels([sp[2] for sp in rac_specs], fontsize=5.1)
        ax.set_xlim(-0.50, len(rac_specs) - 0.50)
        ax.set_ylim(0.0, 1.08)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(mtitle)
        if ci == 0:
            ax.set_ylabel("RACIPE circuits (4,000)")
        ps.panel_letter(ax, letter, x=-0.18 if ci == 0 else -0.14, y=1.14)

    # ------------------------------------------------------------------
    # Panel G: Controlled SCC Size Sweep (n = 2..14, Training vs. RACIPE)
    # ------------------------------------------------------------------
    ax_g = fig.add_subplot(gs[2, 0])
    ps.style_ax(ax_g, "y")
    sizes = list(range(2, 15))
    ax_g.axvspan(8.5, 14.4, color=ps.SHADE, zorder=0)
    ax_g.axvline(8.5, color=ps.RULE, lw=0.6, ls="--", zorder=1)

    for src, col, lbl in (
        ("synthetic_training", ps.C_COFIX, "Training prior"),
        ("synthetic_racipe", ps.C_RAND16, "RACIPE prior"),
    ):
        y = np.array([sw[src]["found_gnn"][str(n)][0] for n in sizes])
        lo = np.array([sw[src]["found_gnn"][str(n)][1] for n in sizes])
        hi = np.array([sw[src]["found_gnn"][str(n)][2] for n in sizes])
        ax_g.fill_between(sizes, lo, hi, color=col, alpha=0.14, lw=0, zorder=2)
        ax_g.plot(sizes, y, color=col, marker="o", markersize=2.6, lw=1.25,
                  markeredgecolor="white", markeredgewidth=0.3, label=f"CoFix ({lbl})", zorder=5)

        yr = np.array([sw[src]["found_random"][str(n)][0] for n in sizes])
        ax_g.plot(sizes, yr, color=col, ls=":", lw=0.95, alpha=0.85, zorder=3)

    # Overlay biological SCCs
    for net, mkr, lbl in (("krumsiek2011", "D", "Myeloid SCCs"), ("shin2025", "s", "Colorectal SCCs")):
        ns_b = sorted(int(k) for k in sw[net]["found_gnn"].keys())
        ys_b = [sw[net]["found_gnn"][str(n)][0] for n in ns_b]
        ax_g.scatter(ns_b, ys_b, color=ps.INK, marker=mkr, s=16, edgecolor="white", lw=0.4, label=lbl, zorder=6)
    ax_g.plot([], [], color=ps.INK2, ls=":", lw=0.95, label="Dotted: Random Newton (16s)")

    ax_g.set_xticks([2, 4, 6, 8, 10, 12, 14])
    ax_g.set_xlim(1.6, 14.4)
    ax_g.set_ylim(0.18, 1.04)
    ax_g.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_g.set_xlabel("SCC size (genes)")
    ax_g.set_ylabel("Fixed-point recall (0.1 dec)")
    ax_g.set_title("Controlled size & prior sweep")
    ax_g.legend(loc="lower left", fontsize=4.05, handlelength=1.1, labelspacing=0.18)
    ps.panel_letter(ax_g, "G", x=-0.18, y=1.14)

    # ------------------------------------------------------------------
    # Panels H-I: Whole-Network Recall by Jacobian Instability Class (0.1 dec)
    # ------------------------------------------------------------------
    classes = [
        ("stable", "Stable"),
        ("saddle (1 unstable)", "1-unstable\nsaddle"),
        ("2+ unstable", "≥2-unstable\nsaddle"),
    ]
    xc = np.arange(len(classes))
    bwc = 0.24
    cls_arms = [
        ("raw", ps.NAMES["cofix_r0"], ps.C_NEURAL),
        ("gnn", ps.NAMES["cofix"], ps.C_COFIX),
        ("gnn_random", ps.NAMES["rand_dag16"], ps.C_RAND16),
    ]
    for ci_s, (net, title, letter) in enumerate((
        ("krumsiek2011", "Myeloid by stability class", "H"),
        ("shin2025", "Colorectal by stability class", "I"),
    )):
        ax = fig.add_subplot(gs[2, ci_s + 1])
        ps.style_ax(ax, "y")
        for ai, (k_arm, lbl, col) in enumerate(cls_arms):
            offs = (ai - 1.0) * bwc
            vals, elo, ehi = [], [], []
            for ck, _ in classes:
                v, lo, hi = fail[net]["recall_by_class"][ck][k_arm]
                vals.append(v); elo.append(max(0.0, v - lo)); ehi.append(max(0.0, hi - v))
            ax.bar(xc + offs, vals, width=bwc, color=col, edgecolor="white", lw=0.35, label=lbl, zorder=3)
            ax.errorbar(xc + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=ps.INK,
                        elinewidth=0.45, capsize=0.9, capthick=0.45, zorder=4)
        ax.set_xticks(xc)
        ax.set_xticklabels([lb for _, lb in classes])
        ax.set_xlim(-0.48, len(classes) - 0.52)
        ax.set_ylim(0.0, 1.02)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel(r"Eigenvalues with $\mathrm{Re}\,\lambda > 0$")
        ax.set_title(title)
        if ci_s == 0:
            ax.legend(loc="upper right", fontsize=4.35, handlelength=0.9)
        ps.panel_letter(ax, letter, x=-0.14, y=1.14)

    handles = [Patch(facecolor=col, edgecolor="white", label=lbl) for _, _, lbl, col in methods]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.996), ncol=3, fontsize=5.3)
    ps.save_fig(fig, "fig5_bio_transfer")


if __name__ == "__main__":
    main()
