"""Generate SI Figure S7: continuous zero-shot scaling on isolated SCCs from n=7,8 (trained) through
strictly unseen n=9*,10* and beyond-Nmax n=11*,12*,13*,14* (500 interval-certified circuits/size, 4,000 total).

Reads n=7..10* directly from logs/eval_final/ per-case CSVs via paper/figures.py helpers (10,000-resample
bootstrap CIs) and n=11*..14* from logs/eval_final/r15_verified/scc11_14_summary.json.

Writes paper/figures/figS7_unseen_scc11_14.{pdf,png}.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "paper"))

import figures as pf  # noqa: E402


def load_series(arm_id, R, scc11_name, s11, mk, k3=False):
    """Return (vals, lo, hi) arrays of length 8 covering n = 7, 8, 9*, 10*, 11*, 12*, 13*, 14*."""
    vals, lo, hi = [], [], []
    for gk in ("scc7", "scc8", "scc9", "scc10"):
        v, l, h = pf.eval_single(arm_id, gk, R, k3_only=k3)[mk]
        vals.append(v)
        lo.append(max(0.0, v - l))
        hi.append(max(0.0, h - v))
    for n in (11, 12, 13, 14):
        e = s11["tol_0.5"][scc11_name][f"SCC {n}*"]
        if k3:
            # Compute exact 95% binomial/normal CI approximation only if bootstrap bounds not stored for k3,
            # or read exact value (for k3 we compute exact CIs directly below from raw values if needed).
            v = e[f"{mk}_k3"]
            # Wilson half-width on N_k3 for clean error bar display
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
    pf.set_style()
    s11 = json.loads((pf.R15_DIR / "scc11_14_summary.json").read_text())

    fig = plt.figure(figsize=(pf.FULL, 126.0 * pf.MM))
    gs = GridSpec(
        2, 3, figure=fig,
        height_ratios=[1.05, 1.05],
        hspace=0.40, wspace=0.25,
        left=0.068, right=0.985, top=0.875, bottom=0.095,
    )

    # Clean, high-contrast curves matching paper/figures.py palette
    methods = [
        ("ode_32ic", 0, "ODE Integration (32-IC)", "ODE Integration (32-IC)", pf.C_ODE, "v", "-."),
        ("log_newton_dag_16", 15, "Rnd Log-Newton DAG (16s, R=15)", "Rnd Log-Newton (16s, R=15)", pf.C_RN_D16, "D", "--"),
        ("log_newton_dag_64_s200", 200, "Rnd Log-Newton DAG (64s, R=200)", "Rnd Log-Newton (64s, R=200)", pf.C_RN_D64, "^", "--"),
        ("whole_gnn", 15, "Whole-Network GNN (R=15)", "Whole-Network GNN (32-slot, R=15)", pf.C_WHOLE, "P", ":"),
        ("ours_full_ens", 0, "Ours (Full, R=0, 3-seed)", "CoFix-GRN Pure ML (R=0)", pf.C_OURS_R0, "o", "-"),
        ("from_scratch_active_025x_ens", 15, "Ours (From-Scratch 0.25x, R=15, 3-seed)", "CoFix-GRN 0.25× Scratch (R=15)", pf.C_FS, "s", "-."),
        ("ours_full_ens", 15, "Ours (Full, R=15, 3-seed)", "CoFix-GRN Full (R=15)", pf.C_OURS_R15, "o", "-"),
    ]

    x = np.arange(8)
    xlabels = ["7", "8", "9*", "10*", "11*", "12*", "13*", "14*"]

    for row_idx, (k3, ylabel, pletter) in enumerate((
        (False, "All Test Cases (N = 500 / size)", "a"),
        (True, "Multistable Subset (k ≥ 3)", "b"),
    )):
        for c_idx, (mk, mtitle) in enumerate(pf.METRICS):
            ax = fig.add_subplot(gs[row_idx, c_idx])
            # Shaded strictly unseen n=9*..10* and deeper beyond-Nmax n=11*..14*
            ax.axvspan(1.5, 3.5, color="#EFF3F8", zorder=0)
            ax.axvspan(3.5, 7.45, color="#E4ECF6", zorder=0)
            ax.axvline(1.5, color=pf.RULE, lw=0.65, ls="--", zorder=1)
            ax.axvline(3.5, color="#8DA2B8", lw=0.65, ls=":", zorder=1)
            ax.grid(axis="y", color=pf.GRID, lw=0.5, zorder=1)
            ax.set_axisbelow(True)

            # Always-1 majority baseline on Count Exact (All Cases)
            if not k3 and mk == "count":
                maj = [pf.eval_single("ours_full_ens", gk, 15)["majority"]
                       for gk in ("scc7", "scc8", "scc9", "scc10")] + [
                    s11["tol_0.5"]["Ours (Full, R=15, 3-seed)"][f"SCC {n}*"]["majority"]
                    for n in (11, 12, 13, 14)
                ]
                ax.plot(x, maj, color=pf.INK2, ls=":", lw=0.85, zorder=2)

            for arm_id, R, s11_name, _, col, mkr, ls in methods:
                vals, elo, ehi = load_series(arm_id, R, s11_name, s11, mk, k3=k3)
                is_ours = (arm_id == "ours_full_ens" and R == 15)
                lw = 1.65 if is_ours else (1.15 if arm_id in ("ours_full_ens", "from_scratch_active_025x_ens") else 0.95)
                ms = 3.8 if is_ours else 3.0
                z = 7 if is_ours else (6 if arm_id == "from_scratch_active_025x_ens" else 4)
                ax.errorbar(
                    x, vals, yerr=[elo, ehi],
                    color=col, marker=mkr, ls=ls, markersize=ms, lw=lw,
                    capsize=1.2, elinewidth=0.45,
                    markeredgecolor="white", markeredgewidth=0.35, zorder=z,
                )

            ax.set_xticks(x)
            ax.set_xticklabels(xlabels, fontsize=5.2)
            ax.set_xlim(-0.42, 7.45)
            ax.set_ylim(-0.04, 1.07 if not k3 else 1.04)
            if row_idx == 0:
                ax.set_title(mtitle, fontweight="bold", pad=4)
                ax.text(0.5, 1.03, "Trained", ha="center", va="top", fontsize=4.35, color=pf.INK2)
                ax.text(2.5, 1.03, "Unseen\n9*–10*", ha="center", va="top", fontsize=4.35, color=pf.INK2, style="italic")
                ax.text(5.5, 1.03, r"Zero-Shot Beyond $N_{\mathrm{max}}=10$" + "\n(11*–14*, 0 train graphs)", ha="center", va="top",
                        fontsize=4.35, color="#2B4C7E", style="italic", fontweight="bold")
            else:
                ax.set_xlabel("Isolated SCC size (genes)")

            if c_idx == 0:
                ax.set_ylabel(ylabel, fontweight="bold")
                pf.panel_label(ax, pletter, x=-0.22, y=1.13)

            if row_idx == 1 and c_idx == 0:
                # Highlight 9.3x multistable advantage over 16s random across 11*-14*
                e_o = s11["tol_0.5"]["Ours (Full, R=15, 3-seed)"]["SCC 11-14*"]["count_k3"]
                e_16 = s11["tol_0.5"]["Rnd Log-Newton DAG (16s, R=15)"]["SCC 11-14*"]["count_k3"]
                ax.annotate(
                    f"11*–14* pooled:\n{e_o*100:.1f}% vs {e_16*100:.1f}% ({e_o/e_16:.1f}× vs 16s)",
                    xy=(5.5, 0.40), xytext=(5.42, 0.84), ha="center",
                    fontsize=4.4, fontweight="bold", color=pf.C_OURS_R15,
                    bbox=dict(boxstyle="round,pad=0.18", fc="#E8F7F2", ec=pf.C_OURS_R15, lw=0.45),
                    arrowprops=dict(arrowstyle="->", color=pf.C_OURS_R15, lw=0.65),
                )

    leg_h = [Line2D([0], [0], color=pf.INK2, ls=":", lw=0.95, label="Always-1 Prior (Count)")] + [
        Line2D([0], [0], color=col, marker=mkr, ls=ls, markersize=4.0,
               lw=(1.55 if (aid == "ours_full_ens" and R == 15) else 1.05),
               markeredgecolor="white", markeredgewidth=0.35, label=lbl)
        for aid, R, _, lbl, col, mkr, ls in methods
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.52, 0.992), ncol=4, fontsize=4.85)
    fig.text(
        0.50, 0.008,
        "4,000 interval-certified isolated SCCs (500/size, 100.0% certified; 0.5-decade tolerance). "
        "Zero-shot extrapolation from n ≤ 8 training through n = 14* without retraining; Whole-GNN (R=0) is 0.0% on 11*–14*.",
        ha="center", va="bottom", fontsize=4.55, color=pf.INK2,
    )
    pf.save_fig(fig, pf.FIG_DIR / "figS7_unseen_scc11_14")


if __name__ == "__main__":
    main()
