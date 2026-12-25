"""Figure 2: Compositional generalization across synthetic pairs, multi-SCC DAGs, multistability,
and Learn-then-Test selective deferral (9-panel 3x3 Nature layout: Panels A-I).

Usage:
    PYTHONPATH=$REPO python paper/fig2_compositional.py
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
    sel = json.loads((ps.R15_DIR / "select_ltt_full.json").read_text())

    fig = plt.figure(figsize=(ps.FULL_W, 148.0 * ps.MM))
    gs = GridSpec(
        3, 3, figure=fig,
        height_ratios=[1.0, 1.0, 0.96],
        hspace=0.40, wspace=0.26,
        left=0.068, right=0.988, top=0.905, bottom=0.055,
    )

    methods = [
        ("compositional_mlp", 0, ps.NAMES["mlp"], ps.C_MLP, "s", ":"),
        ("whole_gnn", 0, ps.NAMES["whole_gnn"], ps.C_WHOLE, "^", "--"),
        ("ode_32ic", 0, ps.NAMES["ode"], ps.C_ODE, "v", "-."),
        ("log_newton_whole_16", 15, ps.NAMES["rand_whole16"], ps.C_RANDW, "P", ":"),
        ("log_newton_dag_16", 15, ps.NAMES["rand_dag16"], ps.C_RAND16, "D", "--"),
        ("log_newton_dag_64", 15, ps.NAMES["rand_dag64"], ps.C_RAND64, "^", "--"),
        ("ours_full_ens", 0, ps.NAMES["cofix_r0"], ps.C_NEURAL, "o", "-"),
        ("ours_full_ens", 15, ps.NAMES["cofix"], ps.C_COFIX, "o", "-"),
    ]

    # ------------------------------------------------------------------
    # Panels A-C: Scaling across pair size (Train 6g -> 4+4 -> 5+5 -> 6+6)
    # ------------------------------------------------------------------
    size_grps = [("train", "Train\n(6g)"), ("4p4", "4+4\n(8g)"), ("5p5", "5+5\n(10g)"), ("6p6", "6+6\n(12g)")]
    xs = np.arange(len(size_grps))
    for ci, ((mk, mtitle), letter) in enumerate(zip(ps.METRICS, ("A", "B", "C"))):
        ax = fig.add_subplot(gs[0, ci])
        ax.axvspan(-0.42, 0.42, color=ps.SHADE, zorder=0)
        ps.style_ax(ax, "y")

        if mk == "count":
            maj_y = [ps.eval_single("ours_full_ens", gk, 0)["majority"] for gk, _ in size_grps]
            ax.plot(xs, maj_y, color=ps.INK2, lw=0.85, ls=":", zorder=2)

        for aid, R, _, col, mkr, ls in methods:
            vals, elo, ehi = [], [], []
            for gk, _ in size_grps:
                v, lo, hi = ps.eval_single(aid, gk, R)[mk]
                vals.append(v)
                elo.append(max(0.0, v - lo))
                ehi.append(max(0.0, hi - v))
            is_top = (aid == "ours_full_ens" and R == 15)
            lw = 1.45 if is_top else (1.15 if aid == "ours_full_ens" else 0.90)
            ms = 3.6 if is_top else 2.8
            z = 7 if is_top else (6 if aid == "ours_full_ens" else 4)
            ax.errorbar(xs, vals, yerr=[elo, ehi], color=col, marker=mkr, ls=ls,
                        markersize=ms, lw=lw, capsize=1.2, elinewidth=0.45,
                        markeredgecolor="white", markeredgewidth=0.35, zorder=z)

        ax.set_xticks(xs)
        ax.set_xticklabels([gl for _, gl in size_grps])
        ax.set_xlim(-0.46, len(size_grps) - 0.54)
        ax.set_ylim(-0.03, 1.05)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(mtitle)
        if ci == 0:
            ax.set_ylabel("Pair-size scaling")
        ps.panel_letter(ax, letter, x=-0.18 if ci == 0 else -0.14, y=1.14)

    # ------------------------------------------------------------------
    # Panels D-F: Pooled Unseen Pairs (7-12g) & Multi-SCC DAGs (9-12g)
    # ------------------------------------------------------------------
    sum_grps = [("unseen", "Unseen pairs\n(7–12g)"), ("dags", "Multi-SCC DAGs\n(9–12g)")]
    xb = np.arange(len(sum_grps))
    bw = 0.098
    center = 0.5 * (len(methods) - 1)
    for ci, ((mk, mtitle), letter) in enumerate(zip(ps.METRICS, ("D", "E", "F"))):
        ax = fig.add_subplot(gs[1, ci])
        ax.axvspan(0.52, 1.48, color=ps.SHADE, zorder=0)
        ps.style_ax(ax, "y")

        if mk == "count":
            for gi, (gk, _) in enumerate(sum_grps):
                mv = ps.eval_single("ours_full_ens", gk, 0)["majority"]
                ax.plot([gi - 0.42, gi + 0.42], [mv, mv], color=ps.INK2, lw=0.8, ls=":", zorder=5)

        for mi, (aid, R, _, col, _, _) in enumerate(methods):
            offs = (mi - center) * bw
            vals, elo, ehi = [], [], []
            for gk, _ in sum_grps:
                v, lo, hi = ps.eval_single(aid, gk, R)[mk]
                vals.append(v)
                elo.append(max(0.0, v - lo))
                ehi.append(max(0.0, hi - v))
            ax.bar(xb + offs, vals, width=bw, color=col, edgecolor="white", lw=0.35, zorder=3)
            ax.errorbar(xb + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=ps.INK,
                        elinewidth=0.45, capsize=0.9, capthick=0.45, zorder=4)

        ax.set_xticks(xb)
        ax.set_xticklabels([gl for _, gl in sum_grps])
        ax.set_xlim(-0.48, len(sum_grps) - 0.52)
        ax.set_ylim(0.0, 1.05)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        if ci == 0:
            ax.set_ylabel("Pooled accuracy")
        ps.panel_letter(ax, letter, x=-0.18 if ci == 0 else -0.14, y=1.12)

    # ------------------------------------------------------------------
    # Panel G: Multistable (k >= 3) Exact Count on Standard Compositions
    # ------------------------------------------------------------------
    ax_g = fig.add_subplot(gs[2, 0])
    ps.style_ax(ax_g, "y")
    k3_grps = [("train", "Train"), ("6p6", "6+6"), ("unseen", "Unseen\npairs"), ("dags", "DAGs")]
    k3_methods = [
        ("log_newton_dag_16", 15, ps.C_RAND16),
        ("log_newton_dag_64", 15, ps.C_RAND64),
        ("ours_full_ens", 0, ps.C_NEURAL),
        ("ours_full_ens", 15, ps.C_COFIX),
    ]
    xk = np.arange(len(k3_grps))
    bwk = 0.175
    ck = 0.5 * (len(k3_methods) - 1)
    for mi, (aid, R, col) in enumerate(k3_methods):
        offs = (mi - ck) * bwk
        vals, elo, ehi = [], [], []
        for gk, _ in k3_grps:
            v, lo, hi = ps.eval_single(aid, gk, R, k3_only=True)["count"]
            vals.append(v)
            elo.append(max(0.0, v - lo))
            ehi.append(max(0.0, hi - v))
        ax_g.bar(xk + offs, vals, width=bwk, color=col, edgecolor="white", lw=0.35, zorder=3)
        ax_g.errorbar(xk + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=ps.INK,
                      elinewidth=0.45, capsize=0.9, capthick=0.45, zorder=4)
    ax_g.set_xticks(xk)
    ax_g.set_xticklabels([gl for _, gl in k3_grps])
    ax_g.set_xlim(-0.48, len(k3_grps) - 0.52)
    ax_g.set_ylim(0.0, 1.05)
    ax_g.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_g.set_ylabel("Exact count accuracy")
    ax_g.set_title("Multistable subset ($k \\geq 3$)")
    ps.panel_letter(ax_g, "G", x=-0.18, y=1.14)

    # ------------------------------------------------------------------
    # Panel H: Selective Risk-Coverage Curves (Unseen Pairs 7-12g)
    # ------------------------------------------------------------------
    ax_h = fig.add_subplot(gs[2, 1])
    ps.style_ax(ax_h, "both")
    rc_specs = [
        ("ours_full", "0", ps.NAMES["cofix_r0"], ps.C_NEURAL, "--"),
        ("from_scratch_active_025x_ens", "15", ps.NAMES["cofix_025"], ps.C_SCRATCH, "-."),
        ("ours_full", "15", ps.NAMES["cofix"], ps.C_COFIX, "-"),
    ]
    for ak, rk, lbl, col, ls in rc_specs:
        rc = sel["rc_curves"][ak][rk]["unseen"]
        au = sel["aurc"][ak][rk]["unseen"]["aurc"]
        ax_h.plot(rc["cov"], rc["risk"], color=col, ls=ls, lw=1.35, label=f"{lbl} ({au:.3f})")
        pt = sel["ltt"][ak][rk]["0.10"]["pool_unseen"]
        ax_h.scatter([pt["cov"]], [pt["risk"]], color=col, edgecolor="white", s=22, lw=0.45, zorder=6)
    ax_h.axhline(0.10, color=ps.C_RAND16, lw=0.75, ls=":", zorder=2)
    ax_h.set_xlim(0.05, 1.01)
    ax_h.set_ylim(0.0, 0.22)
    ax_h.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20])
    ax_h.set_xlabel("Accepted coverage")
    ax_h.set_ylabel("Empirical count error")
    ax_h.set_title("Selective risk–coverage (AURC)")
    ax_h.legend(loc="upper left", fontsize=4.8, handlelength=1.2)
    ps.panel_letter(ax_h, "H", x=-0.14, y=1.14)

    # ------------------------------------------------------------------
    # Panel I: Learn-then-Test Certified Coverage (delta = 0.10)
    # ------------------------------------------------------------------
    ax_i = fig.add_subplot(gs[2, 2])
    ps.style_ax(ax_i, "y")
    alphas = ["0.05", "0.10", "0.15", "0.20"]
    xa = np.arange(len(alphas))
    ltt_arms = [
        ("ours_full", "0", ps.NAMES["cofix_r0"], ps.C_NEURAL),
        ("from_scratch_active_025x_ens", "15", ps.NAMES["cofix_025"], ps.C_SCRATCH),
        ("ours_full", "15", ps.NAMES["cofix"], ps.C_COFIX),
    ]
    w_i = 0.24
    for ci_l, (ak, rk, lbl, col) in enumerate(ltt_arms):
        offs = (ci_l - 1.0) * w_i
        vals = [sel["ltt"][ak][rk][a]["pool_unseen"]["cov"] for a in alphas]
        ax_i.bar(xa + offs, vals, width=w_i, color=col, edgecolor="white", lw=0.35, label=lbl, zorder=3)
    ax_i.set_xticks(xa)
    ax_i.set_xticklabels([f"{a}" for a in alphas])
    ax_i.set_xlim(-0.48, len(alphas) - 0.52)
    ax_i.set_ylim(0.0, 1.08)
    ax_i.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_i.set_xlabel(r"Target risk level $\alpha$ ($\delta = 0.10$)")
    ax_i.set_ylabel("Certified unseen coverage")
    ax_i.set_title("Learn-then-Test coverage")
    ax_i.legend(loc="upper left", fontsize=4.8, handlelength=1.0)
    ps.panel_letter(ax_i, "I", x=-0.14, y=1.14)

    # Clean unified top legend
    leg_h = [Line2D([0], [0], color=ps.INK2, ls=":", lw=0.95, label=ps.NAMES["always1"])] + [
        Line2D([0], [0], color=col, marker=mkr, ls=ls, markersize=3.8,
               lw=(1.4 if (aid == "ours_full_ens" and R == 15) else 1.0),
               markeredgecolor="white", markeredgewidth=0.35, label=lbl)
        for aid, R, lbl, col, mkr, ls in methods
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.52, 0.996), ncol=3, fontsize=5.3)
    ps.save_fig(fig, "fig2_compositional_generalization")


if __name__ == "__main__":
    main()
