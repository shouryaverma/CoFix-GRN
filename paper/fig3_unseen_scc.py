"""Figure 3: Zero-shot scaling to strictly unseen 9- to 14-gene feedback modules and composed
unseen-SCC pairs (9-panel 3x3 Nature layout: Panels A-I).

Unifies trained n=7,8, strictly unseen n=9*,10*, and beyond-Nmax n=11*-14* (4,000 interval-certified
isolated SCCs total) alongside composed pairs containing large/unseen SCCs (2,800 circuits).

Usage:
    PYTHONPATH=$REPO python paper/fig3_unseen_scc.py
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


def load_isolated_series(arm_id, R, s11_name, s11, mk, k3=False):
    vals, lo, hi = [], [], []
    for gk in ("scc7", "scc8", "scc9", "scc10"):
        v, l, h = ps.eval_single(arm_id, gk, R, k3_only=k3)[mk]
        vals.append(v)
        lo.append(max(0.0, v - l))
        hi.append(max(0.0, h - v))
    for n in (11, 12, 13, 14):
        e = s11["tol_0.5"][s11_name][f"SCC {n}*"]
        if k3:
            v = e[f"{mk}_k3"]
            nk = max(e["N_k3"], 1)
            se = np.sqrt(max(v * (1.0 - v), 0.0) / nk)
            vals.append(v)
            lo.append(min(v, 1.96 * se))
            hi.append(min(1.0 - v, 1.96 * se))
        else:
            v = e[mk]
            vals.append(v)
            lo.append(max(0.0, v - e[f"{mk}_lo"]))
            hi.append(max(0.0, e[f"{mk}_hi"] - v))
    return np.array(vals), np.array(lo), np.array(hi)


def main():
    ps.set_nature_style()
    s11 = json.loads((ps.R15_DIR / "scc11_14_summary.json").read_text())

    fig = plt.figure(figsize=(ps.FULL_W, 148.0 * ps.MM))
    gs = GridSpec(
        3, 3, figure=fig,
        height_ratios=[1.05, 1.05, 0.96],
        hspace=0.40, wspace=0.25,
        left=0.068, right=0.988, top=0.905, bottom=0.055,
    )

    methods = [
        ("ode_32ic", 0, "ODE Integration (32-IC)", ps.NAMES["ode"], ps.C_ODE, "v", "-."),
        ("log_newton_dag_16", 15, "Rnd Log-Newton DAG (16s, R=15)", ps.NAMES["rand_dag16"], ps.C_RAND16, "D", "--"),
        ("log_newton_dag_64_s200", 200, "Rnd Log-Newton DAG (64s, R=200)", ps.NAMES["rand_dag64_200"], ps.C_RAND64, "^", "--"),
        ("whole_gnn", 0, "Whole-Network GNN (R=0)", ps.NAMES["whole_gnn"], ps.C_WHOLE, "x", ":"),
        ("ours_full_ens", 0, "Ours (Full, R=0, 3-seed)", ps.NAMES["cofix_r0"], ps.C_NEURAL, "o", "-"),
        ("from_scratch_active_025x_ens", 15, "Ours (From-Scratch 0.25x, R=15, 3-seed)", ps.NAMES["cofix_025"], ps.C_SCRATCH, "s", "-."),
        ("ours_full_ens", 15, "Ours (Full, R=15, 3-seed)", ps.NAMES["cofix"], ps.C_COFIX, "o", "-"),
    ]

    x = np.arange(8)
    xlabels = ["7", "8", "9*", "10*", "11*", "12*", "13*", "14*"]

    # ------------------------------------------------------------------
    # Panels A-C (All isolated SCCs) & D-F (Multistable k >= 3)
    # ------------------------------------------------------------------
    for row_idx, (k3, row_ylabel, letters) in enumerate((
        (False, "All isolated SCCs", ("A", "B", "C")),
        (True, "Multistable ($k \\geq 3$)", ("D", "E", "F")),
    )):
        for ci, ((mk, mtitle), letter) in enumerate(zip(ps.METRICS, letters)):
            ax = fig.add_subplot(gs[row_idx, ci])
            ax.axvspan(1.5, 3.5, color=ps.SHADE, zorder=0)
            ax.axvspan(3.5, 7.45, color=ps.SHADE_DEEP, zorder=0)
            ax.axvline(1.5, color=ps.RULE, lw=0.6, ls="--", zorder=1)
            ax.axvline(3.5, color="#94A3B8", lw=0.6, ls=":", zorder=1)
            ps.style_ax(ax, "y")

            if not k3 and mk == "count":
                maj = [ps.eval_single("ours_full_ens", gk, 15)["majority"]
                       for gk in ("scc7", "scc8", "scc9", "scc10")] + [
                    s11["tol_0.5"]["Ours (Full, R=15, 3-seed)"][f"SCC {n}*"]["majority"]
                    for n in (11, 12, 13, 14)
                ]
                ax.plot(x, maj, color=ps.INK2, ls=":", lw=0.85, zorder=2)

            for aid, R, s11_name, _, col, mkr, ls in methods:
                vals, elo, ehi = load_isolated_series(aid, R, s11_name, s11, mk, k3=k3)
                is_top = (aid == "ours_full_ens" and R == 15)
                lw = 1.45 if is_top else (1.1 if aid in ("ours_full_ens", "from_scratch_active_025x_ens") else 0.9)
                ms = 3.5 if is_top else 2.7
                z = 7 if is_top else (6 if aid == "from_scratch_active_025x_ens" else 4)
                ax.errorbar(x, vals, yerr=[elo, ehi], color=col, marker=mkr, ls=ls,
                            markersize=ms, lw=lw, capsize=1.1, elinewidth=0.45,
                            markeredgecolor="white", markeredgewidth=0.35, zorder=z)

            ax.set_xticks(x)
            ax.set_xticklabels(xlabels)
            ax.set_xlim(-0.42, 7.45)
            ax.set_ylim(-0.03, 1.06 if not k3 else 1.02)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            if row_idx == 0:
                ax.set_title(mtitle)
                ax.text(0.5, 1.03, "Trained", ha="center", va="top", fontsize=4.6, color=ps.INK2)
                ax.text(2.5, 1.03, "Unseen", ha="center", va="top", fontsize=4.6, color=ps.INK2, style="italic")
                ax.text(5.5, 1.03, r"$> N_{\max}$", ha="center", va="top", fontsize=4.6, color=ps.C_COFIX, style="italic")
            else:
                ax.set_xlabel("Isolated SCC size (genes)")
            if ci == 0:
                ax.set_ylabel(row_ylabel)
            ps.panel_letter(ax, letter, x=-0.18 if ci == 0 else -0.14, y=1.14)

    # ------------------------------------------------------------------
    # Panels G-I: Composed Unseen-SCC Pairs (Pairs 7,8; 3+7 & 4+8; 9+3*)
    # ------------------------------------------------------------------
    comp_grps = [("pairs_7_8", "Pairs\n(7, 8)"), ("forced_7_8", "Downstream\n(3+7, 4+8)"), ("9p3", "Unseen\n9+3*")]
    comp_methods = [
        ("ode_32ic", 0, ps.C_ODE),
        ("log_newton_dag_16", 15, ps.C_RAND16),
        ("log_newton_dag_64_s200", 200, ps.C_RAND64),
        ("whole_gnn", 15, ps.C_WHOLE),
        ("ours_full_ens", 0, ps.C_NEURAL),
        ("from_scratch_active_025x_ens", 15, ps.C_SCRATCH),
        ("ours_full_ens", 15, ps.C_COFIX),
    ]
    xc = np.arange(len(comp_grps))
    bw = 0.108
    cc = 0.5 * (len(comp_methods) - 1)
    for ci, ((mk, _), letter) in enumerate(zip(ps.METRICS, ("G", "H", "I"))):
        ax = fig.add_subplot(gs[2, ci])
        ax.axvspan(1.52, 2.48, color=ps.SHADE, zorder=0)
        ps.style_ax(ax, "y")

        for mi, (aid, R, col) in enumerate(comp_methods):
            offs = (mi - cc) * bw
            vals, elo, ehi = [], [], []
            for gk, _ in comp_grps:
                v, lo, hi = ps.eval_single(aid, gk, R)[mk]
                vals.append(v)
                elo.append(max(0.0, v - lo))
                ehi.append(max(0.0, hi - v))
            ax.bar(xc + offs, vals, width=bw, color=col, edgecolor="white", lw=0.35, zorder=3)
            ax.errorbar(xc + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=ps.INK,
                        elinewidth=0.42, capsize=0.85, capthick=0.42, zorder=4)

        ax.set_xticks(xc)
        ax.set_xticklabels([gl for _, gl in comp_grps])
        ax.set_xlim(-0.48, len(comp_grps) - 0.52)
        ax.set_ylim(0.0, 1.05)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        if ci == 0:
            ax.set_ylabel("Composed unseen pairs")
        ps.panel_letter(ax, letter, x=-0.18 if ci == 0 else -0.14, y=1.12)

    leg_h = [Line2D([0], [0], color=ps.INK2, ls=":", lw=0.95, label=ps.NAMES["always1"])] + [
        Line2D([0], [0], color=col, marker=mkr, ls=ls, markersize=3.8,
               lw=(1.45 if (aid == "ours_full_ens" and R == 15) else 1.0),
               markeredgecolor=("white" if mkr != "x" else col), markeredgewidth=(0.35 if mkr != "x" else 0.9),
               label=(f"{ps.NAMES['whole_gnn']} (A–F) / +Newton 32s (G–I)" if aid == "whole_gnn" else lbl))
        for aid, R, _, lbl, col, mkr, ls in methods
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.52, 0.996), ncol=3, fontsize=5.25)
    ps.save_fig(fig, "fig3_unseen_scc_scaling")


if __name__ == "__main__":
    main()
