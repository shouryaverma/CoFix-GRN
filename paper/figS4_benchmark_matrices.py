"""SI Figure S4: Comprehensive synthetic and biological benchmark overview rendered as clean Nature
illustration plots (replaces dense Tables 1 & 2, Panels A-I).

  A-C  Composed multi-module scaling profiles across all 8 synthetic compositions (Train through 9+3*):
       Exact count (A), Exact set recovery (B), and Stability accuracy (C).
  D    Paired 95% CI lollipop gains of CoFix (NN + Newton) over Random Newton (DAG, 16s).
  E    Paired 95% CI lollipop gains of CoFix (NN + Newton) over Whole-net GNN + Newton (32s)
       on composed benchmarks and Random Newton (DAG, 64s).
  F    Multistable (k >= 3) exact-count comparison across standard, unseen, and >N_max suites.
  G-I  Zero-shot biological transfer Cleveland dot & dumbbell plots across 84 GRNs and 4,000 RACIPE
       circuits: Exact count (G), Position / total recall (H), and Stability / stable recall (I).

Usage:
    PYTHONPATH=$REPO python paper/figS4_benchmark_matrices.py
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
    with open(ps.EVAL_FINAL / "bio_ops/real_grn/ours_full_r0/summary.csv", newline="") as fh:
        rrows = list(csv.DictReader(fh))
    s11 = json.loads((ps.R15_DIR / "scc11_14_summary.json").read_text())

    fig = plt.figure(figsize=(ps.FULL_W, 158.0 * ps.MM))
    gs = GridSpec(
        3, 3, figure=fig,
        height_ratios=[1.02, 1.06, 0.98],
        hspace=0.44, wspace=0.36,
        left=0.092, right=0.988, top=0.902, bottom=0.052,
    )

    # ------------------------------------------------------------------
    # Row 1 (A-C): Composed multi-module profiles across all 8 suites
    # ------------------------------------------------------------------
    comp_suites = [
        ("train", "Train"), ("4p4", "4+4"), ("5p5", "5+5"), ("6p6", "6+6"),
        ("unseen", "Unseen"), ("dags", "DAGs"), ("pairs_7_8", "Pairs\n(7,8)"), ("9p3", "9+3*"),
    ]
    comp_series = [
        ("compositional_mlp", 0, ps.NAMES["mlp"], ps.C_MLP, "s", ":"),
        ("ode_32ic", 0, ps.NAMES["ode"], ps.C_ODE, "v", "-."),
        ("whole_gnn", 0, ps.NAMES["whole_gnn"], ps.C_WHOLE, "x", ":"),
        ("whole_gnn", 15, ps.NAMES["whole_gnn_r15"], ps.C_WHOLE, "P", "--"),
        ("log_newton_dag_16", 15, ps.NAMES["rand_dag16"], ps.C_RAND16, "D", "--"),
        ("log_newton_dag_64", 15, ps.NAMES["rand_dag64"], ps.C_RAND64, "^", "--"),
        ("ours_full_ens", 0, ps.NAMES["cofix_r0"], ps.C_NEURAL, "o", "-"),
        ("from_scratch_active_025x_ens", 15, ps.NAMES["cofix_025"], ps.C_SCRATCH, "s", "-."),
        ("ours_full_ens", 15, ps.NAMES["cofix"], ps.C_COFIX, "o", "-"),
    ]
    x8 = np.arange(len(comp_suites))
    for ci, ((mk, mtitle), letter) in enumerate(zip(
        [("count", "Exact count accuracy"), ("set_exact", "Exact set recovery"), ("stab_acc", "Stability accuracy")],
        ("A", "B", "C"),
    )):
        ax = fig.add_subplot(gs[0, ci])
        ax.axvspan(5.5, 7.45, color=ps.SHADE, zorder=0)
        ax.axvline(5.5, color=ps.RULE, lw=0.55, ls="--", zorder=1)
        ps.style_ax(ax, "y")

        for aid, R, _, col, mkr, ls in comp_series:
            ys = [ps.eval_single(aid, gk, R)[mk][0] for gk, _ in comp_suites]
            is_top = (aid == "ours_full_ens" and R == 15)
            lw = 1.45 if is_top else (1.05 if aid in ("ours_full_ens", "from_scratch_active_025x_ens") else 0.85)
            ms = 3.3 if is_top else 2.5
            z = 7 if is_top else (6 if aid == "from_scratch_active_025x_ens" else 4)
            ax.plot(x8, ys, color=col, ls=ls, marker=mkr, markersize=ms, lw=lw,
                    markeredgecolor=("white" if mkr != "x" else col),
                    markeredgewidth=(0.3 if mkr != "x" else 0.75), zorder=z)

        ax.set_xticks(x8)
        ax.set_xticklabels([lb for _, lb in comp_suites], fontsize=4.65)
        ax.set_xlim(-0.35, 7.38)
        ax.set_ylim(-0.03, 1.05)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(mtitle)
        if ci == 0:
            ax.set_ylabel("Composed benchmarks")
        ps.panel_letter(ax, letter, x=-0.18 if ci == 0 else -0.14, y=1.14)

    # ------------------------------------------------------------------
    # Panel D: Paired 95% CI Lollipop Delta — CoFix (NN + Newton) vs Random Newton (16s)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 0])
    ps.style_ax(ax_d, "x")
    all_real = [r["name"] for r in rrows]
    real_9_10 = [r["name"] for r in rrows if int(r["max_scc"]) in (9, 10)]

    d_items = []
    for gk, lbl in [
        ("train", "Train (6g)"), ("6p6", "6+6 (12g)"), ("unseen", "Unseen pairs"),
        ("dags", "Multi-SCC DAGs"), ("pairs_7_8", "Pairs (7, 8)"), ("scc_9_10", "SCC 9–10*"),
        ("9p3", "9+3*"),
    ]:
        d, lo, hi = ps.eval_paired("ours_full_ens", 15, "log_newton_dag_16", 15, gk)["count"]
        d_items.append((lbl, 100.0 * d, 100.0 * (d - lo), 100.0 * (hi - d), ps.C_COFIX))
    for nms, lbl in [(all_real, "All 84 GRNs"), (real_9_10, "GRN 9–10*")]:
        d, lo, hi = ps.boot_real(ps.load_real_arrays("ours_full", 15, nms),
                                 ps.load_real_arrays("log_newton_dag_16", 15, nms))["count"]
        d_items.append((lbl, 100.0 * d, 100.0 * (d - lo), 100.0 * (hi - d), ps.C_SCRATCH))
    st_rc = ps.boot_racipe(ps.load_racipe_arrays("ours_full", "all", 15, ["krumsiek2011", "shin2025"]),
                           ps.load_racipe_arrays("log_newton_dag_16", "all", 15, ["krumsiek2011", "shin2025"]))["count"]
    d_items.append(("RACIPE (4k)", 100.0 * st_rc["delta"],
                    100.0 * (st_rc["delta"] - st_rc["ci_lo"]), 100.0 * (st_rc["ci_hi"] - st_rc["delta"]), ps.C_SCRATCH))

    yd = np.arange(len(d_items))
    ax_d.axvline(0.0, color=ps.SPINE, lw=0.65, zorder=1)
    ax_d.axhline(6.5, color=ps.RULE, lw=0.55, ls="--", zorder=1)
    for i, (lbl, val, elo, ehi, col) in enumerate(d_items):
        ax_d.hlines(i, 0.0, val, color=col, lw=1.35, zorder=3)
        ax_d.errorbar(val, i, xerr=[[max(0, elo)], [max(0, ehi)]], fmt="o", color=col,
                      markersize=3.2, lw=0.75, capsize=1.0, markeredgecolor="white", markeredgewidth=0.35, zorder=5)
        ax_d.text(val + max(ehi, 0) + 1.5, i, f"+{val:.0f}", va="center", ha="left", fontsize=4.6, color=ps.INK)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([x[0] for x in d_items], fontsize=4.85)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-2, 56)
    ax_d.set_xticks([0, 15, 30, 45])
    ax_d.set_xlabel("Exact-count gain (pp)")
    ax_d.set_title("Gain vs. Random Newton (16s)")
    ps.panel_letter(ax_d, "D", x=-0.34, y=1.13)

    # ------------------------------------------------------------------
    # Panel E: Paired Gain vs. Whole-net GNN + Newton (32s) & Random Newton (64s)
    # ------------------------------------------------------------------
    ax_e = fig.add_subplot(gs[1, 1])
    ps.style_ax(ax_e, "x")
    e_suites = [
        ("4p4", False, "4+4"), ("5p5", False, "5+5"), ("6p6", False, "6+6"),
        ("unseen", False, "Unseen pairs"), ("dags", False, "Multi-SCC DAGs"),
        ("pairs_7_8", False, "Pairs (7, 8)"), ("9p3", False, "9+3*"),
        ("9p3", True, "9+3* (k ≥ 3)"),
    ]
    ye = np.arange(len(e_suites))
    ax_e.axvline(0.0, color=ps.SPINE, lw=0.65, ls="--", zorder=1)
    for ref_aid, ref_lbl, col, mkr, dy in (
        ("whole_gnn", "vs. Whole-net GNN + Newton (32s)", ps.C_WHOLE, "P", -0.17),
        ("log_newton_dag_64", "vs. Random Newton (64s)", ps.C_RAND64, "^", 0.17),
    ):
        for i, (gk, k3, _) in enumerate(e_suites):
            d, lo, hi = ps.eval_paired("ours_full_ens", 15, ref_aid, 15, gk, k3_only=k3)["count"]
            val, elo, ehi = 100.0 * d, max(0.0, 100.0 * (d - lo)), max(0.0, 100.0 * (hi - d))
            ax_e.hlines(i + dy, 0.0, val, color=col, lw=1.05, alpha=0.85, zorder=3)
            ax_e.errorbar(val, i + dy, xerr=[[elo], [ehi]], fmt=mkr, color=col, markersize=3.0,
                          lw=0.7, capsize=0.9, markeredgecolor="white", markeredgewidth=0.3,
                          label=(ref_lbl if i == 0 else None), zorder=5)
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([x[2] for x in e_suites], fontsize=4.85)
    ax_e.invert_yaxis()
    ax_e.set_xlim(-2, 50)
    ax_e.set_xticks([0, 15, 30, 45])
    ax_e.set_xlabel("Exact-count gain (pp)")
    ax_e.set_title("Composed gain vs. strong baselines")
    ax_e.legend(loc="upper right", fontsize=4.05, handlelength=0.85, labelspacing=0.20)
    ps.panel_letter(ax_e, "E", x=-0.38, y=1.13)

    # ------------------------------------------------------------------
    # Panel F: Multistable (k >= 3) Exact Count Dumbbell Across Hard Suites
    # ------------------------------------------------------------------
    ax_f = fig.add_subplot(gs[1, 2])
    ps.style_ax(ax_f, "x")
    f_rows = ["Unseen pairs", "Multi-SCC DAGs", "SCC 9–10*", "9+3*", "SCC 11–14*"]
    f_arms = [
        ("log_newton_dag_16", 15, "Rnd Log-Newton DAG (16s, R=15)", ps.C_RAND16, "D"),
        ("log_newton_dag_64", 15, "Rnd Log-Newton DAG (64s, R=15)", ps.C_RAND64, "^"),
        ("ours_full_ens", 0, "Ours (Full, R=0, 3-seed)", ps.C_NEURAL, "o"),
        ("ours_full_ens", 15, "Ours (Full, R=15, 3-seed)", ps.C_COFIX, "o"),
    ]
    yf = np.arange(len(f_rows))
    f_keys = ["unseen", "dags", "scc_9_10", "9p3", None]
    for i, gk in enumerate(f_keys):
        pts = []
        for aid, R, s11_k, col, mkr in f_arms:
            if gk is not None:
                v = ps.eval_single(aid, gk, R, k3_only=True)["count"][0]
            else:
                v = s11["tol_0.5"][s11_k]["SCC 11-14*"]["count_k3"]
            pts.append((v, col, mkr, aid == "ours_full_ens" and R == 15))
        ax_f.hlines(i, min(p[0] for p in pts), max(p[0] for p in pts), color=ps.RULE, lw=1.35, zorder=2)
        for v, col, mkr, is_top in pts:
            ax_f.scatter(v, i, color=col, marker=mkr, s=(22 if is_top else 16),
                         edgecolor="white", lw=0.45, zorder=(6 if is_top else 4))
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels(f_rows, fontsize=4.85)
    ax_f.invert_yaxis()
    ax_f.set_xlim(-0.02, 0.96)
    ax_f.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_f.set_xlabel("Exact count accuracy")
    ax_f.set_title("Multistable subset (k ≥ 3)")
    ps.panel_letter(ax_f, "F", x=-0.34, y=1.13)

    # ------------------------------------------------------------------
    # Row 3 (G-I): Zero-Shot Biological Transfer Cleveland Dot & Dumbbell Charts
    # ------------------------------------------------------------------
    real_grps = [
        ("All 84 GRNs", all_real),
        ("GRN 2–6", [r["name"] for r in rrows if 2 <= int(r["max_scc"]) <= 6]),
        ("GRN 7–10", [r["name"] for r in rrows if 7 <= int(r["max_scc"]) <= 10]),
        ("GRN 9–10*", real_9_10),
    ]
    rac_grps = [
        ("RACIPE 4k", "all", ["krumsiek2011", "shin2025"]),
        ("Myeloid match", "matched", ["krumsiek2011"]),
        ("Colorectal match", "matched", ["shin2025"]),
    ]
    bio_y_lbls = [x[0] for x in real_grps] + [x[0] for x in rac_grps]
    yb = np.arange(len(bio_y_lbls))
    bio_arms = [
        ("ode_32ic", 0, ps.C_ODE, "v"),
        ("log_newton_dag_16", 15, ps.C_RAND16, "D"),
        ("log_newton_dag_64", 15, ps.C_RAND64, "^"),
        ("ours_full", 0, ps.C_NEURAL, "o"),
        ("from_scratch_active_025x_ens", 15, ps.C_SCRATCH, "s"),
        ("ours_full", 15, ps.C_COFIX, "o"),
    ]
    bio_metrics = [
        ("count", "count", "G", "Biological: Exact count"),
        ("fp_hd", "recall", "H", "Biological: Position / total recall"),
        ("stab_acc", "stable_recall", "I", "Biological: Stability / stable recall"),
    ]
    for ci, (mk_r, mk_c, letter, title) in enumerate(bio_metrics):
        ax = fig.add_subplot(gs[2, ci])
        ps.style_ax(ax, "x")
        ax.axhline(3.5, color=ps.RULE, lw=0.6, ls="--", zorder=1)
        for ri in range(len(bio_y_lbls)):
            row_vals = {}
            for atag, R, col, mkr in bio_arms:
                if ri < len(real_grps):
                    v = ps.boot_real(ps.load_real_arrays(atag, R, real_grps[ri][1]))[mk_r][0]
                else:
                    _, sub, nets = rac_grps[ri - len(real_grps)]
                    v = ps.boot_racipe(ps.load_racipe_arrays(atag, sub, R, nets))[mk_c]["val"]
                row_vals[(atag, R)] = (v, col, mkr)
            # Subtle full-range guide line + bold navy segment connecting CoFix (NN) -> CoFix (NN + Newton)
            all_v = [x[0] for x in row_vals.values()]
            ax.hlines(ri, min(all_v), max(all_v), color="#E2E8F0", lw=0.9, zorder=1)
            ax.hlines(ri, row_vals[("ours_full", 0)][0], row_vals[("ours_full", 15)][0],
                      color=ps.C_COFIX_MD, lw=1.45, zorder=2)
            for (atag, R), (v, col, mkr) in row_vals.items():
                is_top = (atag == "ours_full" and R == 15)
                ax.scatter(v, ri, color=col, marker=mkr, s=(24 if is_top else 15),
                           edgecolor="white", lw=0.4, zorder=(6 if is_top else 4))
        ax.set_yticks(yb)
        ax.set_yticklabels(bio_y_lbls if ci == 0 else [], fontsize=4.85)
        if ci > 0:
            ax.tick_params(axis="y", length=0)
        ax.invert_yaxis()
        ax.set_xlim(-0.02, 1.04)
        ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax.set_xlabel("Score")
        ax.set_title(title)
        ps.panel_letter(ax, letter, x=-0.34 if ci == 0 else -0.08, y=1.13)

    # Shared top legend (clean 2 rows)
    leg_h = [
        Line2D([0], [0], color=col, marker=mkr, ls=ls, markersize=3.8,
               lw=(1.45 if (aid == "ours_full_ens" and R == 15) else 1.0),
               markeredgecolor=("white" if mkr != "x" else col),
               markeredgewidth=(0.35 if mkr != "x" else 0.85), label=lbl)
        for aid, R, lbl, col, mkr, ls in comp_series
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.53, 0.996), ncol=5, fontsize=5.0)
    ps.save_fig(fig, "figS4_benchmark_matrices")


if __name__ == "__main__":
    main()
