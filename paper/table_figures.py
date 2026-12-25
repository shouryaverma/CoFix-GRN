"""Nature-grade visual table-figure renderer for CoFix-GRN.

Replaces dense heatmap number-grids with publication-grade Cleveland dot-range profiles,
connected dumbbell lifts, multistable lollipop rankings, saddle-recovery gap charts,
stepwise decoding trajectories, and GPU latency/risk-margin visuals matching the 183 mm
double-column layout and Okabe-Ito colorblind-safe palette of paper/schematics.py and
paper/figures.py.

Reads directly from verified CSVs in paper/results/ and lightweight summary JSONs under
logs/eval_final/r15_verified/ so all numbers maintain 100% numeric parity with the tables.

Generates (paper/figures/):
  - figT1_main_benchmarks.{pdf,png}          (Table 1)
  - figT2_biological_transfer.{pdf,png}      (Table 2)
  - figTS1_isolated_ablations.{pdf,png}      (Table S1)
  - figTS2_from_scratch_efficiency.{pdf,png} (Table S2)
  - figTS3_latency_deferral.{pdf,png}        (Table 3 / S3)

Usage:
    PYTHONPATH=$REPO python paper/table_figures.py
    PYTHONPATH=$REPO python paper/table_figures.py --only figT1 figT2
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

REPO = Path(__file__).resolve().parent.parent
FIG_DIR = REPO / "paper" / "figures"
RES_DIR = REPO / "paper" / "results"
R15_DIR = REPO / "logs" / "eval_final" / "r15_verified"

MM = 1.0 / 25.4
FULL = 183.0 * MM  # Double-column width

# Unified Okabe-Ito / Nature-style colorblind-safe palette
INK = "#1A1A1A"
INK2 = "#4A4F57"
INK3 = "#7C828D"
RULE = "#CFD5DF"
GRID = "#ECEFF3"
SHADE = "#F3F6FA"
MINT_BG = "#E8F6F0"
BLUE_BG = "#EDF5FB"
WARM_BG = "#FEF5EC"

BLUE = "#0072B2"
SKY = "#56B4E9"
TEAL = "#009E73"
FOREST = "#1B7837"
ORANGE = "#D55E00"
AMBER = "#E69F00"
PURPLE = "#7570B3"
ROSE = "#CC79A7"
SLATE = "#6C737F"
CHARCOAL = "#3D424A"


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 6.0,
        "axes.titlesize": 6.2,
        "axes.labelsize": 5.8,
        "xtick.labelsize": 5.0,
        "ytick.labelsize": 5.0,
        "legend.fontsize": 4.9,
        "axes.linewidth": 0.5,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.width": 0.45,
        "ytick.major.width": 0.45,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "legend.frameon": False,
    })


def clean_ax(ax, xgrid=True, ygrid=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK2)
    ax.spines["bottom"].set_color(INK2)
    if xgrid:
        ax.grid(axis="x", color=GRID, lw=0.55, zorder=0)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.55, zorder=0)
    ax.set_axisbelow(True)


def add_section_header(fig, gs_slot, letter, title, y_pad=0.030):
    pos = gs_slot.get_position(fig)
    y = pos.y1 + y_pad
    fig.text(0.012, y, letter, fontsize=9.0, fontweight="bold", va="bottom", ha="left", color=INK)
    fig.text(0.036, y + 0.001, title, fontsize=6.6, fontweight="bold", va="bottom", ha="left", color=INK)


def save_fig(fig, base_path):
    for ext in ("pdf", "png"):
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(f"{base_path}.{ext}", bbox_inches="tight", pad_inches=0.04, facecolor="white", **kw)
    plt.close(fig)
    print(f"wrote {base_path}.pdf and .png", flush=True)


def load_csv(name):
    path = RES_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `PYTHONPATH=$REPO python paper/figures.py --only tables` first.")
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _style_row_labels(ax, labels, bold_rows=(), accent_rows=(), fs=4.95):
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=fs)
    for i, lbl in enumerate(ax.get_yticklabels()):
        if i in bold_rows:
            lbl.set_fontweight("bold")
        if i in accent_rows:
            lbl.set_color(TEAL)


# ---------------------------------------------------------------------------
# Figure T1 (Table 1): Multi-Metric Cleveland Dot-Range & Unseen-SCC / k>=3 Lollipops
# ---------------------------------------------------------------------------
def plot_figT1():
    rows = load_csv("table1_main_benchmarks.csv")
    idx = {(r["method"], r["benchmark"]): r for r in rows}

    methods = [
        ("Compositional MLP (R=0)", "Compositional MLP (R=0)", SLATE),
        ("Whole-Network GNN (R=0)", "Whole-Network GNN (R=0)", CHARCOAL),
        ("Whole-Network GNN (R=15)", "Whole-Network GNN (R=15)", CHARCOAL),
        ("ODE Integration (32-IC)", "ODE Integration (32-IC)", AMBER),
        ("Rnd Log-Newton Whole (16s, R=15)", "Rnd Log-Newton Whole (16s)", ROSE),
        ("Rnd Log-Newton DAG (16s, R=15)", "Rnd Log-Newton DAG (16s)", ORANGE),
        ("Rnd Log-Newton DAG (64s, R=15)", "Rnd Log-Newton DAG (64s)", PURPLE),
        ("Ours (Full, R=0, 3-seed)", "Ours (Full, Pure ML, R=0)", BLUE),
        ("Ours (From-Scratch 0.25x, R=0, 3-seed)", "Ours (0.25× Scratch, R=0)", SKY),
        ("Ours (From-Scratch 0.25x, R=15, 3-seed)", "Ours (0.25× Scratch, R=15)", FOREST),
        ("Ours (Full, R=15, 3-seed)", "Ours (Full, Brouwer, R=15)", TEAL),
    ]
    n_m = len(methods)
    ym = np.arange(n_m)
    row_lbls = [lbl for _, lbl, _ in methods]

    fig = plt.figure(figsize=(FULL, 178.0 * MM), facecolor="white")
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.04], hspace=0.52,
                  left=0.235, right=0.985, top=0.895, bottom=0.048)
    gs_a = gs[0].subgridspec(1, 4, wspace=0.14)
    gs_b = gs[1].subgridspec(1, 4, wspace=0.14)

    # Top shared legend for Panel (a)
    leg_a = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor="white",
               markeredgewidth=0.4, markersize=5.2, label="Count Exact (right column %)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=PURPLE, markeredgecolor="white",
               markeredgewidth=0.4, markersize=4.6, label="Position FP-HD"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=INK,
               markeredgewidth=0.85, markersize=4.2, label="Stability Accuracy"),
        Patch(facecolor=MINT_BG, edgecolor="none", label="CoFix-GRN (Ours)"),
    ]
    fig.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.60, 0.990), ncol=4,
               fontsize=4.95, handletextpad=0.35, columnspacing=1.05)

    # ---- Panel (a): 4 Core Synthetic Benchmarks as Multi-Metric Cleveland Dot-Range Charts ----
    benches_a = [
        ("Train", "Train Pairs (6g)", False),
        ("6+6", "6+6 Pairs (12g)", False),
        ("Unseen Pairs", "Unseen Pairs (7–12g)", True),
        ("Multi-SCC DAGs", "Multi-SCC DAGs (9–12g)", True),
    ]
    for ci, (bkey, btitle, show_prior) in enumerate(benches_a):
        ax = fig.add_subplot(gs_a[0, ci])
        clean_ax(ax, xgrid=True, ygrid=False)
        ax.axhspan(6.5, n_m - 0.5, color=MINT_BG, alpha=0.55, zorder=0)
        ax.axhline(6.5, color=INK2, lw=0.75, ls="--", zorder=1)
        if show_prior:
            prior_v = 100.0 * float(idx[("Ours (Full, R=15, 3-seed)", bkey)]["majority"])
            ax.axvline(prior_v, color=INK3, lw=0.65, ls=":", zorder=1)
            ax.text(prior_v + 1.5, 0.05, f"Always-1\n({prior_v:.1f}%)", fontsize=3.8,
                    color=INK3, style="italic", va="top", ha="left")

        for ri, (mkey, _, mcol) in enumerate(methods):
            r = idx[(mkey, bkey)]
            vc = 100.0 * float(r["count"])
            vh = 100.0 * float(r["fp_hd"])
            vs = 100.0 * float(r["stab_acc"])
            lo_v, hi_v = min(vc, vh, vs), max(vc, vh, vs)
            is_ours = ri >= 7
            # Horizontal baseline stem + metric range connector
            ax.plot([0, hi_v], [ri, ri], color=GRID, lw=0.65, zorder=1)
            ax.plot([lo_v, hi_v], [ri, ri], color=(TEAL if ri == 10 else (BLUE if is_ours else SLATE)),
                    lw=(1.45 if is_ours else 0.95), alpha=(0.85 if is_ours else 0.55), zorder=2)
            # Three distinct metric markers
            ax.scatter([vh], [ri], s=(20 if is_ours else 15), marker="s",
                       color=(PURPLE if is_ours else "#9A96C4"), edgecolor="white", lw=0.35, zorder=3)
            ax.scatter([vs], [ri], s=(19 if is_ours else 14), marker="D",
                       facecolor="white", edgecolor=(INK if is_ours else INK2), lw=0.75, zorder=4)
            ax.scatter([vc], [ri], s=(27 if ri == 10 else (23 if is_ours else 18)), marker="o",
                       color=(TEAL if ri >= 9 else (BLUE if is_ours else mcol)),
                       edgecolor="white", lw=0.45, zorder=5)
            # Exact Count Exact % neatly placed at right margin
            ax.text(104.0, ri, f"{vc:4.1f}", va="center", ha="left",
                    fontsize=(4.65 if is_ours else 4.35),
                    fontweight=("bold" if ri == 10 else ("semibold" if is_ours else "normal")),
                    color=(TEAL if ri == 10 else (INK if is_ours else INK2)))

        ax.text(104.0, -0.58, "Cnt%", fontsize=4.05, fontweight="bold", color=INK2, ha="left", va="bottom")
        ax.set_xlim(-3, 122)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0", "25", "50", "75", "100"], fontsize=4.6)
        ax.set_ylim(n_m - 0.5, -0.5)
        ax.set_title(btitle, fontweight="bold", pad=13.5, fontsize=5.65)
        if ci == 0:
            _style_row_labels(ax, row_lbls, bold_rows=(7, 8, 9, 10), accent_rows=(10,), fs=4.85)
        else:
            ax.set_yticks(ym)
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Accuracy (%)", fontsize=4.9, labelpad=2.0)

    add_section_header(fig, gs[0], "a", "Standard Synthetic Compositions & Multi-SCC DAGs — Multi-Metric Profiles", y_pad=0.045)

    # ---- Panel (b): Large & Strictly Unseen SCCs + Multistable k >= 3 Lollipops ----
    benches_b_all = [
        ("SCC 7-8", "SCC 9-10*", "Isolated SCCs\n(7–8 → 9–10* Unseen)"),
        ("Pairs (n=7,8)", "9+3*", "Composed Pairs\n(7,8 → 9+3* Unseen)"),
    ]
    for ci, (b_seen, b_unseen, btitle) in enumerate(benches_b_all):
        ax = fig.add_subplot(gs_b[0, ci])
        clean_ax(ax, xgrid=True, ygrid=False)
        ax.axhspan(6.5, n_m - 0.5, color=MINT_BG, alpha=0.55, zorder=0)
        ax.axhline(6.5, color=INK2, lw=0.75, ls="--", zorder=1)

        for ri, (mkey, _, mcol) in enumerate(methods):
            v_s = 100.0 * float(idx[(mkey, b_seen)]["count"])
            v_u = 100.0 * float(idx[(mkey, b_unseen)]["count"])
            h_u = 100.0 * float(idx[(mkey, b_unseen)]["fp_hd"])
            is_ours = ri >= 7
            col_r = TEAL if ri >= 9 else (BLUE if is_ours else mcol)
            ax.plot([0, max(v_s, v_u, h_u)], [ri, ri], color=GRID, lw=0.6, zorder=1)
            # Dumbbell connecting seen (hollow) -> strictly unseen (filled) Count Exact
            ax.plot([v_s, v_u], [ri, ri], color=col_r, lw=(1.55 if is_ours else 1.05), alpha=0.85, zorder=2)
            ax.scatter([h_u], [ri], s=14, marker="s", color=(PURPLE if is_ours else "#AAA6CE"),
                       edgecolor="white", lw=0.35, zorder=3)
            ax.scatter([v_s], [ri], s=18, marker="o", facecolor="white", edgecolor=col_r, lw=0.9, zorder=4)
            ax.scatter([v_u], [ri], s=(25 if ri == 10 else 20), marker="o", color=col_r,
                       edgecolor="white", lw=0.45, zorder=5)
            ax.text(104.0, ri, f"{v_u:4.1f}", va="center", ha="left",
                    fontsize=(4.65 if is_ours else 4.35),
                    fontweight=("bold" if ri == 10 else ("semibold" if is_ours else "normal")),
                    color=(TEAL if ri == 10 else (INK if is_ours else INK2)))

        ax.text(104.0, -0.58, "Un*", fontsize=4.05, fontweight="bold", color=INK2, ha="left", va="bottom")
        ax.set_xlim(-3, 122)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0", "25", "50", "75", "100"], fontsize=4.6)
        ax.set_ylim(n_m - 0.5, -0.5)
        ax.set_title(btitle, fontweight="bold", pad=12.5, fontsize=5.45)
        if ci == 0:
            _style_row_labels(ax, row_lbls, bold_rows=(7, 8, 9, 10), accent_rows=(10,), fs=4.85)
        else:
            ax.set_yticks(ym)
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Exact Count & FP-HD (%)", fontsize=4.85, labelpad=2.0)

    # Shared compact legend for Panel (b) placed neatly in the mid-gutter right below Panel (a)
    leg_b = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=TEAL,
               markeredgewidth=0.95, markersize=4.4, label="Seen n=7,8 Count"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor="white",
               markersize=4.8, label="Unseen 9–10* / 9+3* Count"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=PURPLE, markeredgecolor="white",
               markersize=4.3, label="Unseen FP-HD (all cases)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white", markeredgecolor=PURPLE,
               markeredgewidth=0.9, markersize=4.3, label="Unseen FP-HD (k ≥ 3)"),
    ]
    fig.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.60, 0.453), ncol=4,
               fontsize=4.65, handletextpad=0.3, columnspacing=0.95)

    # Right two sub-panels: Multistable (k >= 3) Strictly Unseen Ranked Lollipops
    for ci, (bkey, btitle) in enumerate([
        ("SCC 9-10*", "Strictly Unseen SCC 9–10*\nMultistable (k ≥ 3)"),
        ("9+3*", "Strictly Unseen 9+3*\nMultistable (k ≥ 3)"),
    ]):
        ax = fig.add_subplot(gs_b[0, ci + 2])
        clean_ax(ax, xgrid=True, ygrid=False)
        ax.axhspan(6.5, n_m - 0.5, color=MINT_BG, alpha=0.55, zorder=0)
        ax.axhline(6.5, color=INK2, lw=0.75, ls="--", zorder=1)

        for ri, (mkey, _, mcol) in enumerate(methods):
            r = idx[(mkey, bkey)]
            vc = 100.0 * float(r["count_k3"])
            vh = 100.0 * float(r["fp_hd_k3"])
            is_ours = ri >= 7
            col_r = TEAL if ri >= 9 else (BLUE if is_ours else mcol)
            # Lollipop stem for Count (k>=3) + purple square for FP-HD (k>=3)
            ax.hlines(ri, 0, vc, color=col_r, lw=(2.1 if ri == 10 else (1.5 if is_ours else 1.05)),
                      alpha=(0.95 if is_ours else 0.7), zorder=2)
            ax.scatter([vh], [ri], s=15, marker="s", facecolor="white", edgecolor=PURPLE, lw=0.85, zorder=3)
            ax.scatter([vc], [ri], s=(26 if ri == 10 else 20), marker="o", color=col_r,
                       edgecolor="white", lw=0.45, zorder=4)
            ax.text(104.0, ri, f"{vc:4.1f}", va="center", ha="left",
                    fontsize=(4.65 if is_ours else 4.35),
                    fontweight=("bold" if ri == 10 else ("semibold" if is_ours else "normal")),
                    color=(TEAL if ri == 10 else (INK if is_ours else INK2)))

        vc_ours = 100.0 * float(idx[("Ours (Full, R=15, 3-seed)", bkey)]["count_k3"])
        vc_d16 = 100.0 * float(idx[("Rnd Log-Newton DAG (16s, R=15)", bkey)]["count_k3"])
        ratio = vc_ours / max(vc_d16, 1e-4)
        callout = f"{ratio:.0f}× vs 16s DAG" if ratio >= 10.0 else f"{ratio:.1f}× vs 16s DAG"
        ax.annotate(callout, xy=(vc_ours, 10), xytext=(72.0, 3.0),
                    fontsize=4.15, fontweight="bold", color=TEAL, ha="center",
                    bbox=dict(boxstyle="round,pad=0.18", fc=MINT_BG, ec=TEAL, lw=0.5),
                    arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.75, connectionstyle="arc3,rad=-0.28"), zorder=6)
        ax.text(104.0, -0.58, "Cnt%", fontsize=4.05, fontweight="bold", color=INK2, ha="left", va="bottom")
        ax.set_xlim(-3, 122)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0", "25", "50", "75", "100"], fontsize=4.6)
        ax.set_ylim(n_m - 0.5, -0.5)
        ax.set_yticks(ym)
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        ax.set_title(btitle, fontweight="bold", pad=12.5, fontsize=5.45)
        ax.set_xlabel("k ≥ 3 Count & FP-HD (%)", fontsize=4.85, labelpad=2.0)

    add_section_header(fig, gs[1], "b", "Large (n = 7, 8) & Strictly Unseen (n = 9*, 10*) SCCs + Multistable (k ≥ 3) Regime", y_pad=0.088)
    save_fig(fig, FIG_DIR / "figT1_main_benchmarks")


# ---------------------------------------------------------------------------
# Figure T2 (Table 2): Zero-Shot Real GRN Scaling Curves & RACIPE Saddle-Gap Dumbbells
# ---------------------------------------------------------------------------
def plot_figT2():
    rows = load_csv("table2_biological_transfer.csv")
    idx = {(r["method"], r["benchmark"]): r for r in rows}

    methods = [
        ("Compositional MLP (R=0)", "Compositional MLP (R=0)", SLATE, "--"),
        ("ODE Integration (32-IC)", "ODE Integration (32-IC)", AMBER, "-."),
        ("Rnd Log-Newton DAG (16s, R=15)", "Rnd Log-Newton DAG (16s)", ORANGE, "--"),
        ("Rnd Log-Newton DAG (64s, R=15)", "Rnd Log-Newton DAG (64s)", PURPLE, "-."),
        ("Ours (Full, R=0, 3-seed)", "Ours (Full, Pure ML, R=0)", BLUE, "-"),
        ("Ours (From-Scratch 0.25x, R=0, 3-seed)", "Ours (0.25× Scratch, R=0)", SKY, "-"),
        ("Ours (From-Scratch 0.25x, R=15, 3-seed)", "Ours (0.25× Scratch, R=15)", FOREST, "-"),
        ("Ours (Full, R=15, 3-seed)", "Ours (Full, Brouwer, R=15)", TEAL, "-"),
    ]
    n_m = len(methods)
    ym = np.arange(n_m)
    row_lbls = [lbl for _, lbl, _, _ in methods]

    fig = plt.figure(figsize=(FULL, 152.0 * MM), facecolor="white")
    # Independent GridSpecs give Panel (a)'s middle y-labels a clean gutter away from Panel (a)'s left line chart
    gs_a_left = GridSpec(1, 1, figure=fig, left=0.068, right=0.345, top=0.840, bottom=0.535)
    gs_a_right = GridSpec(1, 2, figure=fig, left=0.545, right=0.985, top=0.840, bottom=0.535, wspace=0.15)
    gs_b = GridSpec(1, 3, figure=fig, left=0.228, right=0.985, top=0.395, bottom=0.062, wspace=0.15)

    # ---- Panel (a): Left = SCC-Size Scaling Trajectories; Middle & Right = All 84 & Unseen 9-10* Dot Profiles ----
    ax_tr = fig.add_subplot(gs_a_left[0, 0])
    clean_ax(ax_tr, xgrid=False, ygrid=True)
    grn_stages = [("GRN SCC 2-6 (57)", "SCC 2–6\n(57)"),
                  ("GRN SCC 7-10 (27)", "SCC 7–10\n(27)"),
                  ("GRN SCC 9-10* (15)", "SCC 9–10*\n(15)")]
    xs_g = np.arange(len(grn_stages))
    ax_tr.axvspan(1.65, 2.30, color=SHADE, zorder=0)
    ax_tr.text(1.98, 13.5, "Unseen\n(0 train)", fontsize=4.0, style="italic", color=INK3, ha="center")
    for ri, (mkey, mlbl, mcol, mls) in enumerate(methods):
        if ri in (5, 6):  # keep trajectory plot uncluttered; all 8 shown in dot panels
            continue
        vals = [100.0 * float(idx[(mkey, bk)]["metric1"]) for bk, _ in grn_stages]
        is_ours = ri >= 4
        ax_tr.plot(xs_g, vals, linestyle=mls, color=mcol, lw=(1.6 if ri == 7 else (1.25 if is_ours else 0.95)),
                   marker=("o" if is_ours else "s"), markersize=(4.2 if ri == 7 else 3.3),
                   markeredgecolor="white", markeredgewidth=0.35, zorder=(5 if is_ours else 3))
        short_tag = {0: "MLP", 1: "ODE", 2: "DAG 16s", 3: "DAG 64s", 4: "Ours R=0", 7: "Ours R=15"}[ri]
        dy_tag = {0: 0.8, 1: 0.0, 2: -0.6, 3: 1.0, 4: -1.4, 7: 2.0}[ri]
        ax_tr.text(2.07, vals[-1] + dy_tag, f"{short_tag} ({vals[-1]:.0f}%)",
                   fontsize=3.95, fontweight=("bold" if ri == 7 else "normal"), color=mcol, va="center", ha="left")
    ax_tr.set_xlim(-0.20, 3.05)
    ax_tr.set_ylim(10, 105)
    ax_tr.set_xticks(xs_g)
    ax_tr.set_xticklabels([sl for _, sl in grn_stages], fontsize=4.6)
    ax_tr.set_ylabel("Exact Count Accuracy (%)", fontsize=4.9)
    ax_tr.set_title("Count Scaling by Largest SCC", fontweight="bold", pad=12.5, fontsize=5.55)

    # Middle & Right of Panel (a): Multi-Metric Cleveland Profiles on All 84 GRNs and Unseen SCC 9-10*
    for ci, (bkey, btitle) in enumerate([("All 84 GRNs", "All 84 Published GRNs (4,200)"),
                                         ("GRN SCC 9-10* (15)", "Unseen SCC 9–10* (15)")]):
        ax = fig.add_subplot(gs_a_right[0, ci])
        clean_ax(ax, xgrid=True, ygrid=False)
        ax.axhspan(3.5, n_m - 0.5, color=MINT_BG, alpha=0.55, zorder=0)
        ax.axhline(3.5, color=INK2, lw=0.75, ls="--", zorder=1)
        for ri, (mkey, _, mcol, _) in enumerate(methods):
            r = idx[(mkey, bkey)]
            vc, vh, vs = 100.0 * float(r["metric1"]), 100.0 * float(r["metric2"]), 100.0 * float(r["metric3"])
            sig = r["sig_vs_d16"]
            is_ours = ri >= 4
            lo_v, hi_v = min(vc, vh, vs), max(vc, vh, vs)
            ax.plot([0, hi_v], [ri, ri], color=GRID, lw=0.65, zorder=1)
            ax.plot([lo_v, hi_v], [ri, ri], color=(TEAL if ri == 7 else (BLUE if is_ours else SLATE)),
                    lw=(1.45 if is_ours else 0.95), alpha=(0.85 if is_ours else 0.55), zorder=2)
            ax.scatter([vh], [ri], s=18, marker="s", color=(PURPLE if is_ours else "#9F9BC8"),
                       edgecolor="white", lw=0.35, zorder=3)
            ax.scatter([vs], [ri], s=17, marker="D", facecolor="white", edgecolor=(INK if is_ours else INK2),
                       lw=0.8, zorder=4)
            ax.scatter([vc], [ri], s=(25 if ri == 7 else 20), marker="o",
                       color=(TEAL if ri >= 6 else (BLUE if is_ours else mcol)),
                       edgecolor="white", lw=0.45, zorder=5)
            star = "*" if sig[0] == "1" else ""
            ax.text(104.0, ri, f"{vc:4.1f}{star}", va="center", ha="left",
                    fontsize=(4.55 if is_ours else 4.25),
                    fontweight=("bold" if ri == 7 else ("semibold" if is_ours else "normal")),
                    color=(TEAL if ri == 7 else (INK if is_ours else INK2)))
        ax.text(104.0, -0.58, "Cnt%", fontsize=4.0, fontweight="bold", color=INK2, ha="left", va="bottom")
        ax.set_xlim(-3, 126)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0", "25", "50", "75", "100"], fontsize=4.55)
        ax.set_ylim(n_m - 0.5, -0.5)
        ax.set_title(btitle, fontweight="bold", pad=12.5, fontsize=5.45)
        if ci == 0:
            _style_row_labels(ax, row_lbls, bold_rows=(4, 5, 6, 7), accent_rows=(7,), fs=4.55)
        else:
            ax.set_yticks(ym); ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Count, FP-HD & Stability (%)", fontsize=4.65, labelpad=2.0)

    add_section_header(fig, gs_a_left[0, 0], "a", "84 Published Biological GRNs — Scaling & Multi-Metric Profiles (Zero Biological Training)", y_pad=0.048)

    # Top legend (clear separation above Panel a header)
    leg_t2 = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor="white", markersize=5.0, label="Count Exact (a & b)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=PURPLE, markeredgecolor="white", markersize=4.6, label="FP-HD (a) / Total FP Recall (b)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.85, markersize=4.2, label="Stability (a) / Stable Attractor Recall (b)"),
        Line2D([0], [0], color=AMBER, lw=1.4, label="ODE saddle gap (high StabRec, low Count)"),
    ]
    fig.legend(handles=leg_t2, loc="upper center", bbox_to_anchor=(0.54, 0.994), ncol=2,
               fontsize=4.85, handletextpad=0.35, columnspacing=1.2)

    # ---- Panel (b): 4,000 Certified RACIPE Cell-Fate Circuits — Saddle-Recovery Dumbbell Gap ----
    rac_panels = [
        ("RACIPE Pooled All (4,000)", "RACIPE Pooled All (4,000)"),
        ("RACIPE Krumsiek Matched", "Krumsiek 2011 (Matched)"),
        ("RACIPE Shin Matched", "Shin 2025 (Matched)"),
    ]
    for ci, (bkey, btitle) in enumerate(rac_panels):
        ax = fig.add_subplot(gs_b[0, ci])
        clean_ax(ax, xgrid=True, ygrid=False)
        ax.axhspan(3.5, n_m - 0.5, color=MINT_BG, alpha=0.55, zorder=0)
        ax.axhline(3.5, color=INK2, lw=0.75, ls="--", zorder=1)
        for ri, (mkey, _, mcol, _) in enumerate(methods):
            r = idx[(mkey, bkey)]
            vc, vr, vsr = 100.0 * float(r["metric1"]), 100.0 * float(r["metric2"]), 100.0 * float(r["metric3"])
            sig = r["sig_vs_d16"]
            is_ours = ri >= 4
            lo_v, hi_v = min(vc, vr, vsr), max(vc, vr, vsr)
            ax.plot([0, hi_v], [ri, ri], color=GRID, lw=0.65, zorder=1)
            # Highlight the massive saddle-miss chasm on ODE 32-IC in amber
            stem_col = AMBER if ri == 1 else (TEAL if ri >= 6 else (BLUE if is_ours else SLATE))
            ax.plot([lo_v, hi_v], [ri, ri], color=stem_col, lw=(1.65 if ri in (1, 7) else 1.15),
                    alpha=(0.9 if ri in (1, 6, 7) else 0.6), zorder=2)
            ax.scatter([vr], [ri], s=18, marker="s", color=(PURPLE if is_ours else "#9F9BC8"),
                       edgecolor="white", lw=0.35, zorder=3)
            ax.scatter([vsr], [ri], s=18, marker="D", facecolor=("white" if ri != 1 else WARM_BG),
                       edgecolor=(AMBER if ri == 1 else (INK if is_ours else INK2)), lw=0.9, zorder=4)
            ax.scatter([vc], [ri], s=(25 if ri == 7 else 20), marker="o",
                       color=(TEAL if ri >= 6 else (BLUE if is_ours else mcol)),
                       edgecolor="white", lw=0.45, zorder=5)
            star = "*" if sig[0] == "1" else ""
            ax.text(104.0, ri, f"{vc:4.1f}{star}", va="center", ha="left",
                    fontsize=(4.6 if is_ours else 4.3),
                    fontweight=("bold" if (ri == 7 or (ci == 2 and ri == 6)) else ("semibold" if is_ours else "normal")),
                    color=(TEAL if ri == 7 else (FOREST if (ci == 2 and ri == 6) else (INK if is_ours else INK2))))

        if ci == 0:
            ax.annotate("misses saddles", xy=(43.0, 1.0), xytext=(52.0, 2.35),
                        fontsize=4.0, fontweight="bold", color=ORANGE, ha="center",
                        arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=0.75))
        ax.text(104.0, -0.58, "Cnt%", fontsize=4.0, fontweight="bold", color=INK2, ha="left", va="bottom")
        ax.set_xlim(-3, 125)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0", "25", "50", "75", "100"], fontsize=4.55)
        ax.set_ylim(n_m - 0.5, -0.5)
        ax.set_title(btitle, fontweight="bold", pad=12.5, fontsize=5.55)
        if ci == 0:
            _style_row_labels(ax, row_lbls, bold_rows=(4, 5, 6, 7), accent_rows=(7,), fs=4.8)
        else:
            ax.set_yticks(ym); ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Count, Total Rec. & Stable Rec. (%)", fontsize=4.65, labelpad=2.0)

    add_section_header(fig, gs_b[0, 0], "b", "4,000 Certified RACIPE Cell-Fate Circuits — Saddle-Recovery Gap & Phenotype Match", y_pad=0.048)
    save_fig(fig, FIG_DIR / "figT2_biological_transfer")


# ---------------------------------------------------------------------------
# Figure TS1 (Table S1): Controlled Ablation Profiles & Zero-Retraining Decoding Trajectories
# ---------------------------------------------------------------------------
def _parse_triple(s):
    if not s or s.strip() in ("", "—"):
        return np.nan, np.nan, np.nan
    parts = [float(x) for x in s.split("/")]
    return 100.0 * parts[0], 100.0 * parts[1], 100.0 * parts[2]


def plot_figTS1():
    rows = load_csv("tableS1_isolated_ablations.csv")
    dec = json.loads((R15_DIR / "decoding_ablation/decoding_ablation_summary.json").read_text())

    panel_a_rows = [r for r in rows if not r["section"].startswith("Ablation 5")]
    short_labels = {
        "Ours w/o Count Head (threshold decoding, 3-seed)": "1a. w/o Count Head (3s)",
        "Ours (Uniform, n<=6, 3-seed)": "1b. Uniform n≤6 (3s)",
        "Ours (+ Active & InfoBatch, n<=6, 3-seed)": "1c. + Active & IB n≤6 (3s)",
        "Ours (+ Active n<=8 & Calib, 3-seed)": "1d. + Active n≤8 & Calib (3s)",
        "Ours (Full: + L_inf & Rel-ODE, 3-seed)": "1e. Ours Full +L∞/Rel-ODE (3s)",
        "SCCNet FT + Random (n<=6, Standard, 3-seed)": "2a. FT Random n≤6 (3s)",
        "SCCNet FT + Active (n<=6, Standard, 3-seed)": "2b. FT Active n≤6 (3s)",
        "SCCNet FT + Random (n<=8, Standard, 3-seed)": "2c. FT Random n≤8 (3s)",
        "SCCNet FT + Active (n<=8, Standard, 3-seed)": "2d. FT Active n≤8 (3s)",
        "From-Scratch 0.25x Random+IB (n<=8, 3-seed)": "2e. 0.25× Random+IB (3s)",
        "From-Scratch 0.25x Active+IB (n<=8, 3-seed)": "2f. 0.25× Active+IB (3s)",
        "Mean Loss (2-Rd Active n<=8 + InfoBatch + Calib, 3-seed)": "4a. Mean Loss n≤8 (3s)",
        "+ Worst-Gene (L_inf) & Relative-ODE Loss (3-seed)": "4b. + L∞ & Rel-ODE Loss (3s)",
    }

    def row_label(r):
        m = r["method"]
        if m in short_labels:
            if r["section"].startswith("Ablation 3"):
                if "n<=6" in m:
                    return "3a. Active n≤6 Standard (3s)"
                return "3c. Active n≤8 Standard (3s)"
            return short_labels[m]
        if r["section"].startswith("Ablation 3") and "InfoBatch" in m:
            tag = "3b. Active n≤6 IB" if "n<=6" in m else "3d. Active n≤8 IB"
            return f"{tag} (3s)"
        return m

    row_lbls = [row_label(r) for r in panel_a_rows]
    steps_k = [float(r["steps"].replace(",", "")) / 1000.0 for r in panel_a_rows]
    scorer_k = [float(r.get("scorer_steps", "0").replace(",", "")) / 1000.0 for r in panel_a_rows]
    n_r = len(panel_a_rows)
    yr = np.arange(n_r)

    h_splits = [i for i in range(1, n_r) if panel_a_rows[i]["section"] != panel_a_rows[i - 1]["section"]]
    sec_bounds = [0] + h_splits + [n_r]
    abl4_start = sec_bounds[-2]
    highlight_a = tuple(i - 1 for i in sec_bounds[1:])

    fig = plt.figure(figsize=(FULL, 194.0 * MM), facecolor="white")
    gs_a = GridSpec(1, 5, figure=fig, left=0.250, right=0.985, top=0.892, bottom=0.352,
                    width_ratios=[0.66, 1.0, 1.0, 1.0, 1.0], wspace=0.14)
    gs_b = GridSpec(1, 4, figure=fig, left=0.068, right=0.985, top=0.242, bottom=0.055, wspace=0.22)

    leg_a = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor="white", markersize=4.8, label="Count Exact (Blocks 1–3 right %)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=PURPLE, markeredgecolor="white", markersize=4.4, label="Position Recall (Block 4 right %)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.8, markersize=4.0, label="Stability Accuracy"),
        Line2D([0], [0], color=TEAL, lw=2.0, label="Last-in-block / InfoBatch"),
    ]
    fig.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.56, 0.990), ncol=4,
               fontsize=4.7, handletextpad=0.35, columnspacing=0.9)

    shade_blocks = [(sec_bounds[bi], sec_bounds[bi + 1]) for bi in range(1, len(sec_bounds) - 1, 2)]

    # Col 0: Step Lollipops
    ax_st = fig.add_subplot(gs_a[0, 0])
    clean_ax(ax_st, xgrid=True, ygrid=False)
    for bi_s, bi_e in shade_blocks:
        ax_st.axhspan(bi_s - 0.5, bi_e - 0.5, color=SHADE, alpha=0.8, zorder=0)
    for hs in h_splits:
        ax_st.axhline(hs - 0.5, color=INK2, lw=0.7, ls="--", zorder=2)
    for i, (sv, scv) in enumerate(zip(steps_k, scorer_k)):
        c_b = TEAL if ("InfoBatch" in panel_a_rows[i]["method"] or i in highlight_a) else BLUE
        ax_st.hlines(i, 0, sv, color=c_b, lw=2.0, zorder=3)
        if scv > 0:
            ax_st.hlines(i, sv, sv + scv, color=SKY, lw=2.0, ls=":", zorder=3)
        ax_st.scatter([sv + scv], [i], s=18, color=c_b, edgecolor="white", lw=0.4, zorder=4)
        lbl_st = f"{sv:.0f}+{scv:.0f}k" if scv > 0 else f"{sv:.0f}k"
        ax_st.text(sv + scv + 4.0, i, lbl_st, va="center", ha="left", fontsize=4.2,
                   fontweight=("bold" if i in highlight_a else "normal"), color=INK)
    _style_row_labels(ax_st, row_lbls, bold_rows=highlight_a, accent_rows=highlight_a, fs=4.55)
    ax_st.set_ylim(n_r - 0.5, -0.5)
    ax_st.set_xlim(0, max(168.0, max(sv + scv for sv, scv in zip(steps_k, scorer_k)) * 1.48))
    ax_st.set_xticks([0, 60, 120])
    ax_st.set_xticklabels(["0", "60k", "120k"], fontsize=4.5)
    ax_st.set_title("Opt. Steps", fontweight="bold", pad=13.0, fontsize=5.6)
    ax_st.set_xlabel("Steps/seed (×10³)", fontsize=4.7, labelpad=1.8)

    # Cols 1-4: 4 Benchmarks as Multi-Metric Cleveland Dot-Range Strips
    cols_a = [("6p6", "6+6 (12g)", (42, 82)),
              ("unseen", "Unseen Pairs", (60, 86)),
              ("dags", "Multi-SCC DAGs", (66, 88)),
              ("scc_9_10", "Unseen SCC 9–10*", (30, 96))]
    for ci, (ck, ctitle, xlims) in enumerate(cols_a):
        ax = fig.add_subplot(gs_a[0, ci + 1])
        clean_ax(ax, xgrid=True, ygrid=False)
        for bi_s, bi_e in shade_blocks:
            ax.axhspan(bi_s - 0.5, bi_e - 0.5, color=SHADE, alpha=0.8, zorder=0)
        for hs in h_splits:
            ax.axhline(hs - 0.5, color=INK2, lw=0.7, ls="--", zorder=2)

        span = xlims[1] - xlims[0]
        for i, r in enumerate(panel_a_rows):
            vc, vh, vs = _parse_triple(r[ck])
            if np.isnan(vc):
                ax.text(0.5 * (xlims[0] + xlims[1]), i, "n ≤ 6 only", ha="center", va="center",
                        fontsize=4.0, style="italic", color=INK3)
                continue
            hi_r = i in highlight_a
            lo_v, hi_v = min(vc, vh, vs), max(vc, vh, vs)
            ax.plot([lo_v, hi_v], [i, i], color=(TEAL if hi_r else SLATE), lw=(1.55 if hi_r else 0.95),
                    alpha=(0.9 if hi_r else 0.6), zorder=2)
            ax.scatter([vh], [i], s=16, marker="s", color=PURPLE, edgecolor="white", lw=0.35, zorder=3)
            ax.scatter([vs], [i], s=15, marker="D", facecolor="white", edgecolor=(INK if hi_r else INK2), lw=0.8, zorder=4)
            ax.scatter([vc], [i], s=(23 if hi_r else 18), marker="o", color=(TEAL if hi_r else BLUE),
                       edgecolor="white", lw=0.4, zorder=5)
            val_txt = f"{vh:.1f}" if i >= abl4_start else f"{vc:.1f}"
            ax.text(xlims[1] + 0.03 * span, i, val_txt, va="center", ha="left",
                    fontsize=(4.45 if hi_r else 4.2),
                    fontweight=("bold" if hi_r else "normal"),
                    color=(TEAL if hi_r else (PURPLE if i >= abl4_start else INK2)))

        ax.text(xlims[1] + 0.03 * span, -0.58, "Cnt%", fontsize=3.95, fontweight="bold", color=INK2, ha="left", va="bottom")
        ax.text(xlims[1] + 0.03 * span, abl4_start - 0.5, "Pos%", fontsize=3.75, fontweight="bold", color=PURPLE, ha="left", va="center",
                bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.92), zorder=6)
        ax.set_xlim(xlims[0], xlims[1] + 0.27 * span)
        ax.set_ylim(n_r - 0.5, -0.5)
        ax.set_yticks(yr); ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
        ax.set_title(ctitle, fontweight="bold", pad=13.0, fontsize=5.55)
        ax.set_xlabel("Accuracy (%)", fontsize=4.7, labelpad=1.8)

    add_section_header(fig, gs_a[0, 0], "a", "Isolated Progression, Active Sampling, InfoBatch & Physics-Loss Ablations (R = 0, 3-Seed)", y_pad=0.044)

    # ---- Panel (b): Zero-Retraining 5-Rung Decoding Ladder on Identical Weights ----
    dec_keys = [
        "pure_ml_r0",
        "update_x_r15",
        "log_newton_exact_stab_r15",
        "log_newton_keep_converged_r15",
        "brouwer_verified_r15",
    ]
    x_st = np.arange(len(dec_keys))
    st_lbls = ["Pure ML\n(R=0)", "Linear\nNewton", "Log-Newt.\n+ λ(J)", "All Conv.\n(no idx)", "+ Brouwer\n(Ours)"]

    d6_cnt = 100.0 * (float(dec["test_6p6"]["brouwer_verified_r15"]["count_exact"]) - float(dec["test_6p6"]["pure_ml_r0"]["count_exact"]))
    d10_hd = 100.0 * (float(dec["test_scc10"]["brouwer_verified_r15"]["fp_hd"]) - float(dec["test_scc10"]["pure_ml_r0"]["fp_hd"]))
    pk_prec = 100.0 * float(dec["racipe_krumsiek"]["brouwer_verified_r15"]["precision"])
    ps_prec = 100.0 * float(dec["racipe_shin"]["brouwer_verified_r15"]["precision"])

    dec_panels = [
        ("test_6p6", "6+6 Pairs (500)",
         [("count_exact", "Count", TEAL, "o", 1.1), ("fp_hd", "PosRec", PURPLE, "s", -1.2), ("stable_acc", "Stability", BLUE, "D", 0.0)],
         (52, 98), f"{d6_cnt:+.1f} pp Cnt"),
        ("test_scc10", "Unseen SCC 10* (500)",
         [("count_exact", "Count", TEAL, "o", -1.5), ("fp_hd", "PosRec", PURPLE, "s", 0.0), ("stable_acc", "Stability", BLUE, "D", 1.5)],
         (50, 99), f"{d10_hd:+.1f} pp Pos"),
        ("racipe_krumsiek", "RACIPE Krumsiek (2k)",
         [("count_exact", "Count", TEAL, "o", 0.0), ("fp_hd", "Recall", PURPLE, "s", 0.0),
          ("stable_recall", "StabRec", BLUE, "D", 0.0), ("precision", "Precision", ORANGE, "^", 0.0)],
         (24, 98), f"{pk_prec:.1f}% Prec"),
        ("racipe_shin", "RACIPE Shin (2k)",
         [("count_exact", "Count", TEAL, "o", 0.0), ("fp_hd", "Recall", PURPLE, "s", 0.0),
          ("stable_recall", "StabRec", BLUE, "D", 0.0), ("precision", "Precision", ORANGE, "^", 0.0)],
         (28, 102), f"{ps_prec:.1f}% Prec"),
    ]
    for bi, (dset, btitle, mspecs, ylims, badge) in enumerate(dec_panels):
        ax = fig.add_subplot(gs_b[0, bi])
        clean_ax(ax, xgrid=False, ygrid=True)
        ax.axvspan(3.55, 4.45, color=MINT_BG, alpha=0.75, zorder=0)
        for mk, mlbl, mcol, mkr, dy_lbl in mspecs:
            vals = [100.0 * float(dec[dset][dk][mk]) for dk in dec_keys]
            ax.plot(x_st, vals, color=mcol, lw=1.45, marker=mkr, markersize=4.0,
                    markeredgecolor="white", markeredgewidth=0.4, label=mlbl, zorder=4)
            ax.text(4.12, vals[-1] + dy_lbl, f"{vals[-1]:.1f}", fontsize=4.25, fontweight="bold",
                    color=mcol, va="center", ha="left")
        ax.text(0.04, 0.95, badge, transform=ax.transAxes, fontsize=4.3, fontweight="bold",
                color=TEAL, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=TEAL, lw=0.45))
        ax.set_xlim(-0.22, 4.82)
        ax.set_ylim(*ylims)
        ax.set_xticks(x_st)
        ax.set_xticklabels(st_lbls, fontsize=4.1)
        ax.set_title(btitle, fontweight="bold", pad=5.0, fontsize=5.6)
        if bi == 0:
            ax.set_ylabel("Score (%)", fontsize=4.9)
        if bi in (0, 2):
            ax.legend(loc="lower right", fontsize=4.2, handlelength=1.0, frameon=True,
                      facecolor="white", edgecolor="none", framealpha=0.9)

    add_section_header(fig, gs_b[0, 0], "b", "Zero-Retraining 5-Rung Decoding Ladder on Identical Ours (Full, 3-Seed) Weights", y_pad=0.036)
    save_fig(fig, FIG_DIR / "figTS1_isolated_ablations")


# ---------------------------------------------------------------------------
# Figure TS2 (Table S2): 4x From-Scratch Data Efficiency — Paired R=0 -> R=15 Dumbbell Lifts
# ---------------------------------------------------------------------------
def plot_figTS2():
    rows = load_csv("tableS2_from_scratch_efficiency.csv")
    idx = {(r["method"], int(r["R"]), r["benchmark"]): r for r in rows}

    arms = [
        ("Ours (Uniform 1.0x Data, n<=6, 3-seed)", "Uniform 1.0× (n≤6, 3s)", SKY, -0.27),
        ("From-Scratch 0.25x Random+IB (n<=8, 3-seed)", "0.25× Random+IB (n≤8, 3s)", AMBER, -0.09),
        ("From-Scratch 0.25x Active+IB (n<=8, seed 0)", "0.25× Active+IB (n≤8, s0)", BLUE, 0.09),
        ("Ours (From-Scratch 0.25x Active+IB, 3-seed)", "Ours 0.25× Scratch (3s)", FOREST, 0.27),
    ]
    ref_arm = "Ours (Full, 1.18x Data, 3-seed Ref.)"

    synth_benches = [("train", "Train (6g)"), ("6p6", "6+6 (12g)"), ("unseen", "Unseen Pairs"),
                     ("dags", "Multi-SCC DAGs"), ("pairs_7_8", "Pairs (n=7,8)"), ("scc_9_10", "SCC 9–10*")]
    bio_benches = [("real_all", "All 84 GRNs"), ("real_scc_2_6", "GRN 2–6 (57)"),
                   ("real_scc_7_10", "GRN 7–10 (27)"), ("real_scc_9_10", "GRN 9–10* (15)"),
                   ("pooled_all", "RACIPE 4k"), ("shin2025", "RACIPE Shin")]

    fig = plt.figure(figsize=(FULL, 170.0 * MM), facecolor="white")
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.0], hspace=0.38,
                  left=0.145, right=0.985, top=0.835, bottom=0.052)
    gs_a = gs[0].subgridspec(1, 3, wspace=0.14)
    gs_b = gs[1].subgridspec(1, 3, wspace=0.14)

    # Top shared legend + efficiency summary strip with generous separation above Panel (a)
    leg_s2 = [
        Line2D([0], [0], color=col, lw=1.8, marker="o", markersize=4.5, label=lbl)
        for _, lbl, col, _ in arms
    ] + [
        Line2D([0], [0], marker="o", color=INK2, lw=1.0, markerfacecolor="white", markersize=4.4, label="Hollow: R=0 (Pure ML)"),
        Line2D([0], [0], marker="o", color=INK2, lw=1.0, markerfacecolor=INK2, markersize=4.4, label="Filled: R=15 (Brouwer)"),
        Line2D([0], [0], marker="|", color=TEAL, lw=0, markersize=7.5, markeredgewidth=1.4, label="Full 1.18× Ref. (R=0 & R=15)"),
    ]
    fig.legend(handles=leg_s2, loc="upper center", bbox_to_anchor=(0.54, 0.994), ncol=4,
               fontsize=4.65, handletextpad=0.3, columnspacing=0.85)
    r_unif = idx[(arms[0][0], 0, "train")]
    r_rnd = idx[(arms[1][0], 0, "train")]
    r_fs = idx[(arms[3][0], 0, "train")]
    n_u, n_fs = int(r_unif["train_systems"]), int(r_fs["train_systems"])
    fig.text(0.54, 0.922,
             f"{n_u/n_fs:.2f}× fewer simulated systems ({n_fs:,} vs {n_u/1e6:.2f}M)  ·  {r_fs['steps']} vs {r_unif['steps']}  ·  {r_fs['gpu_time']} vs {r_rnd['gpu_time']} (Random+IB)",
             ha="center", va="center", fontsize=4.65, fontweight="bold", color=FOREST,
             bbox=dict(boxstyle="round,pad=0.22", fc=MINT_BG, ec=FOREST, lw=0.5))

    def draw_dumbbell_block(gs_row, benches, metric_specs, xlim_list, xticks_list, shade_rows=()):
        yb = np.arange(len(benches))
        for ci, ((mk, mtitle), xlims, xts) in enumerate(zip(metric_specs, xlim_list, xticks_list)):
            ax = fig.add_subplot(gs_row[0, ci])
            clean_ax(ax, xgrid=True, ygrid=False)
            for sr in shade_rows:
                ax.axhspan(sr - 0.45, sr + 0.45, color=SHADE, zorder=0)
            for i in range(len(benches) - 1):
                ax.axhline(i + 0.5, color=GRID, lw=0.55, zorder=1)

            for bi, (bkey, _) in enumerate(benches):
                # Reference ticks for Full 1.18x at R=0 and R=15
                r0_ref = 100.0 * float(idx[(ref_arm, 0, bkey)][mk])
                r15_ref = 100.0 * float(idx[(ref_arm, 15, bkey)][mk])
                ax.plot([r0_ref, r0_ref], [bi - 0.36, bi + 0.36], color=TEAL, lw=1.0, ls=":", zorder=2)
                ax.plot([r15_ref, r15_ref], [bi - 0.36, bi + 0.36], color=TEAL, lw=1.25, ls="-", zorder=2)

                for akey, _, acol, dy in arms:
                    v0 = 100.0 * float(idx[(akey, 0, bkey)][mk])
                    v15 = 100.0 * float(idx[(akey, 15, bkey)][mk])
                    is_fs = (akey == arms[3][0])
                    yy = bi + dy
                    ax.plot([v0, v15], [yy, yy], color=acol, lw=(1.65 if is_fs else 1.05), alpha=(0.95 if is_fs else 0.78), zorder=3)
                    ax.scatter([v0], [yy], s=(18 if is_fs else 13), facecolor="white", edgecolor=acol, lw=(1.0 if is_fs else 0.8), zorder=4)
                    ax.scatter([v15], [yy], s=(22 if is_fs else 15), color=acol, edgecolor="white", lw=0.35, zorder=5)
                    if is_fs:
                        # Anchor outside both dot AND Full-1.18x reference bar so labels never collide with vertical ticks
                        x_r = max(v15, r15_ref) + 1.5
                        x_l = min(v0, r0_ref) - 1.5
                        ax.text(x_r, yy + 0.02, f"{v15:.1f}", va="center", ha="left",
                                fontsize=4.1, fontweight="bold", color=FOREST)
                        ax.text(x_l, yy + 0.02, f"{v0:.1f}", va="center", ha="right",
                                fontsize=3.95, fontweight="bold", color=FOREST)

            ax.set_xlim(*xlims)
            ax.set_xticks(xts)
            ax.set_xticklabels([str(t) for t in xts], fontsize=4.6)
            ax.set_ylim(len(benches) - 0.5, -0.5)
            ax.set_title(mtitle, fontweight="bold", pad=5.0, fontsize=5.65)
            if ci == 0:
                _style_row_labels(ax, [bl for _, bl in benches], bold_rows=shade_rows, fs=4.9)
            else:
                ax.set_yticks(yb); ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
            ax.set_xlabel("Score (% — green numbers: 0.25× Scratch 3s)", fontsize=4.5, labelpad=1.8)

    draw_dumbbell_block(
        gs_a, synth_benches,
        [("m1", "Count Exact (%)"), ("m2", "Position FP-HD (%)"), ("m3", "Stability Accuracy (%)")],
        [(43, 111), (38, 111), (38, 112)],
        [[50, 60, 70, 80, 90, 100], [50, 60, 70, 80, 90, 100], [50, 60, 70, 80, 90, 100]],
        shade_rows=(5,),
    )
    add_section_header(fig, gs[0], "a", "Synthetic Benchmarks — R = 0 (Hollow) to R = 15 (Filled) Accuracy Lifts", y_pad=0.032)

    draw_dumbbell_block(
        gs_b, bio_benches,
        [("m1", "Count Exact (%)"), ("m2", "FP-HD / Total Recall (%)"), ("m3", "Stability / Stable Recall (%)")],
        [(16, 113), (20, 113), (20, 114)],
        [[20, 40, 60, 80, 100], [40, 60, 80, 100], [40, 60, 80, 100]],
        shade_rows=(3,),
    )
    add_section_header(fig, gs[1], "b", "Zero-Shot Published GRNs & RACIPE — Parity at 4.1× Lower Simulation Budget", y_pad=0.032)
    save_fig(fig, FIG_DIR / "figTS2_from_scratch_efficiency")


# ---------------------------------------------------------------------------
# Figure TS3 (Table 3 / S3): GPU Latency-Accuracy Landscape & Certified Risk Deferral
# ---------------------------------------------------------------------------
def plot_figTS3():
    rows = load_csv("tableS3_latency_deferral.csv")
    idx = {(r["method"], r["benchmark"]): r for r in rows}
    sel = json.loads((R15_DIR / "select_ltt_full.json").read_text())

    methods = [
        ("Ours (1-seed, R=0)", "Ours (1-seed, R=0)", SKY, "-"),
        ("Ours (1-seed, R=15)", "Ours (1-seed, R=15)", TEAL, "-"),
        ("Ours (3-seed, R=0)", "Ours (3-seed, R=0)", BLUE, "--"),
        ("Ours (3-seed, R=15)", "Ours (3-seed, R=15)", FOREST, "-"),
        ("Rnd Log-Newton Whole (16s)", "Rnd Log-Newton Whole (16s)", ROSE, ":"),
        ("Rnd Log-Newton DAG (16s)", "Rnd Log-Newton DAG (16s)", ORANGE, "--"),
        ("Rnd Log-Newton DAG (64s)", "Rnd Log-Newton DAG (64s)", PURPLE, "-."),
        ("ODE Integration (32-IC)", "ODE Integration (32-IC)", AMBER, ":"),
        ("GPU Newton (DAG Full)", "GPU Newton (DAG Full)", CHARCOAL, "-"),
    ]
    benches_all = ["3+3", "4+4", "5+5", "6+6", "Diamond", "RACIPE Shin"]
    b_short = ["3+3", "4+4", "5+5", "6+6", "Diam.", "Shin"]

    fig = plt.figure(figsize=(FULL, 156.0 * MM), facecolor="white")
    # Independent GridSpecs create a clean gutter for middle y-axis method names and widen Panel (b) across full width
    gs_a_left = GridSpec(1, 1, figure=fig, left=0.068, right=0.358, top=0.892, bottom=0.510)
    gs_a_right = GridSpec(1, 2, figure=fig, left=0.558, right=0.985, top=0.892, bottom=0.510, wspace=0.14)
    gs_b = GridSpec(1, 3, figure=fig, left=0.068, right=0.985, top=0.372, bottom=0.062,
                    width_ratios=[1.12, 1.0, 1.18], wspace=0.28)

    # ---- Panel (a) Left: Log-Scale GPU Latency Trajectories Across All 6 Architectures ----
    ax_lat = fig.add_subplot(gs_a_left[0, 0])
    clean_ax(ax_lat, xgrid=False, ygrid=True)
    xb = np.arange(len(benches_all))
    plotted_ris = [ri for ri in range(len(methods)) if ri not in (2, 4)]
    all_vals = []
    shin_end = []
    for ri in plotted_ris:
        mkey = methods[ri][0]
        vals = [float(idx[(mkey, bk)]["median_ms"]) for bk in benches_all]
        all_vals.extend(vals)
        shin_end.append((vals[-1], ri))
    # Auto-space right-margin direct labels in log10 space so they never crowd or invert
    shin_end.sort()
    log_pos = [np.log10(v) for v, _ in shin_end]
    min_gap = 0.21
    for k in range(1, len(log_pos)):
        if log_pos[k] < log_pos[k - 1] + min_gap:
            log_pos[k] = log_pos[k - 1] + min_gap
    # Center the spread gently back toward the original median log position
    shift = np.mean([np.log10(v) for v, _ in shin_end]) - np.mean(log_pos)
    y_targets = {ri: float(10.0 ** (lp + 0.35 * shift)) for (_, ri), lp in zip(shin_end, log_pos)}

    for ri in plotted_ris:
        mkey, mlbl, mcol, mls = methods[ri]
        vals = [float(idx[(mkey, bk)]["median_ms"]) for bk in benches_all]
        is_main = ri in (1, 8)
        ax_lat.plot(xb, vals, color=mcol, linestyle=mls, lw=(1.8 if is_main else 1.1),
                    marker=("o" if ri < 4 else ("*" if ri == 8 else "s")),
                    markersize=(4.4 if ri == 1 else (5.4 if ri == 8 else 3.2)),
                    markeredgecolor="white", markeredgewidth=0.35, zorder=(5 if is_main else 3))
        tag = {0: "Ours 1s R=0", 1: "Ours 1s R=15", 3: "Ours 3s R=15",
               5: "DAG 16s", 6: "DAG 64s", 7: "ODE 32-IC", 8: "Full DAG"}[ri]
        yt = y_targets[ri]
        ax_lat.plot([5.06, 5.26], [vals[-1], yt], color=mcol, lw=0.45, alpha=0.7, zorder=2)
        ax_lat.text(5.30, yt, tag, fontsize=3.9,
                    fontweight=("bold" if ri in (1, 8) else "normal"), color=mcol, va="center", ha="left")
    # Vertical speedup bracket on RACIPE Shin
    shin_ours = float(idx[("Ours (1-seed, R=15)", "RACIPE Shin")]["median_ms"])
    shin_full = float(idx[("GPU Newton (DAG Full)", "RACIPE Shin")]["median_ms"])
    shin_spd = shin_full / max(shin_ours, 1e-9)
    ax_lat.annotate("", xy=(4.85, shin_ours * 1.04), xytext=(4.85, shin_full * 0.96),
                    arrowprops=dict(arrowstyle="<->", color=TEAL, lw=0.95))
    ax_lat.text(4.74, float(np.sqrt(shin_ours * shin_full)), f"{shin_spd:.1f}×\nfaster",
                fontsize=4.2, fontweight="bold", color=TEAL, ha="right", va="center")
    ax_lat.set_yscale("log")
    ax_lat.set_xlim(-0.25, 7.15)
    lo_y = min(min(all_vals), min(y_targets.values())) * 0.68
    hi_y = max(max(all_vals), max(y_targets.values())) * 1.40
    ax_lat.set_ylim(lo_y, hi_y)
    ax_lat.set_xticks(xb)
    ax_lat.set_xticklabels(b_short, fontsize=4.55)
    cand_ticks = [10, 30, 100, 300, 1000, 3000]
    use_ticks = [t for t in cand_ticks if lo_y <= t <= hi_y]
    ax_lat.set_yticks(use_ticks)
    ax_lat.set_yticklabels([str(t) for t in use_ticks], fontsize=4.5)
    ax_lat.set_ylabel("Median GPU Latency (ms, log)", fontsize=4.9)
    ax_lat.set_title("Single-Case RTX 4090 Scaling", fontweight="bold", pad=12.5, fontsize=5.55)

    # ---- Panel (a) Middle & Right: Exact Count & k>=3 Lollipops on Complex Benchmarks (6+6, Diamond, Shin) ----
    n_m = len(methods)
    ym = np.arange(n_m)
    row_lbls = [lbl for _, lbl, _, _ in methods]
    comp_specs = [("6+6", "6+6", TEAL, "o", -0.22),
                  ("Diamond", "Diam.", BLUE, "s", 0.0),
                  ("RACIPE Shin", "Shin", ORANGE, "D", 0.22)]

    for ci, (col_key, ctitle) in enumerate([("count_exact", "Exact Count (%)"),
                                            ("k3_count_exact", "Multistable k ≥ 3 (%)")]):
        ax = fig.add_subplot(gs_a_right[0, ci])
        clean_ax(ax, xgrid=True, ygrid=False)
        ax.axhspan(-0.5, 3.5, color=MINT_BG, alpha=0.55, zorder=0)
        ax.axhline(3.5, color=INK2, lw=0.75, ls="--", zorder=1)

        for ri, (mkey, _, _, _) in enumerate(methods):
            for bk, bl, bcol, bmkr, dy in comp_specs:
                v = 100.0 * float(idx[(mkey, bk)][col_key])
                yy = ri + dy
                ax.hlines(yy, 0, v, color=bcol, lw=(1.35 if ri in (1, 3, 8) else 0.85), alpha=0.82, zorder=2)
                ax.scatter([v], [yy], s=(17 if ri in (1, 3, 8) else 13), marker=bmkr,
                           color=bcol, edgecolor="white", lw=0.35, zorder=3)
            # Annotate Diamond ms & 6+6/Shin score cleanly on right edge
            if ci == 0:
                ms_d = float(idx[(mkey, "Diamond")]["median_ms"])
                ax.text(103.5, ri, f"{ms_d:5.1f}ms", va="center", ha="left",
                        fontsize=(4.25 if ri in (1, 8) else 4.0),
                        fontweight=("bold" if ri == 1 else "normal"),
                        color=(TEAL if ri == 1 else INK2))
            else:
                v6 = 100.0 * float(idx[(mkey, "6+6")][col_key])
                vs = 100.0 * float(idx[(mkey, "RACIPE Shin")][col_key])
                ax.text(103.5, ri, f"{v6:.0f}/{vs:.0f}", va="center", ha="left",
                        fontsize=(4.25 if ri in (1, 8) else 4.0),
                        fontweight=("bold" if ri == 1 else "normal"),
                        color=(TEAL if ri == 1 else INK2))

        ax.text(103.5, -0.58, ("Diam. ms" if ci == 0 else "6+6/Sh"), fontsize=3.9, fontweight="bold",
                color=INK2, ha="left", va="bottom")
        ax.set_xlim(-2, 130)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0", "25", "50", "75", "100"], fontsize=4.55)
        ax.set_ylim(n_m - 0.5, -0.5)
        ax.set_title(ctitle, fontweight="bold", pad=12.5, fontsize=5.5)
        if ci == 0:
            _style_row_labels(ax, row_lbls, bold_rows=(0, 1, 2, 3), accent_rows=(1,), fs=4.55)
            leg_c = [Line2D([0], [0], color=bcol, lw=1.3, marker=bmkr, markersize=3.8, label=bl)
                     for _, bl, bcol, bmkr, _ in comp_specs]
            ax.legend(handles=leg_c, loc="lower right", bbox_to_anchor=(0.81, 0.08), fontsize=3.95,
                      frameon=True, facecolor="white", edgecolor="none", framealpha=0.90, handlelength=0.9)
        else:
            ax.set_yticks(ym); ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Accuracy (%)", fontsize=4.8, labelpad=1.8)

    add_section_header(fig, gs_a_left[0, 0], "a", "Interleaved Single-Case RTX 4090 Latency & Accuracy (100 Cases / Architecture)", y_pad=0.048)

    # ---- Panel (b): Learn-then-Test Coverage, Risk-Ceiling Envelope & AURC Reduction Dumbbells ----
    alphas_str = ["0.05", "0.10", "0.15", "0.20"]
    alphas_pct = np.array([5.0, 10.0, 15.0, 20.0])
    ltt_arms = [
        ("ours_uniform_n6", "Uniform 1.0× (n≤6)", SKY, "s"),
        ("from_scratch_active_025x_ens", "0.25× Scratch (3s)", FOREST, "^"),
        ("ours_full", "Ours Full (+L∞/ODE)", TEAL, "o"),
    ]

    # b1: Certified Unseen Coverage across alpha
    ax_cov = fig.add_subplot(gs_b[0, 0])
    clean_ax(ax_cov, xgrid=False, ygrid=True)
    for ak, albl, acol, amkr in ltt_arms:
        c0 = [100.0 * sel["ltt"][ak]["0"][a]["pool_unseen"]["cov"] for a in alphas_str]
        c15 = [100.0 * sel["ltt"][ak]["15"][a]["pool_unseen"]["cov"] for a in alphas_str]
        ax_cov.plot(alphas_pct, c0, color=acol, lw=1.0, ls="--", marker=amkr, markersize=3.4,
                    markerfacecolor="white", markeredgecolor=acol, markeredgewidth=0.8, zorder=3)
        ax_cov.plot(alphas_pct, c15, color=acol, lw=(1.75 if ak == "ours_full" else 1.25), ls="-",
                    marker=amkr, markersize=(4.5 if ak == "ours_full" else 3.8),
                    markeredgecolor="white", markeredgewidth=0.4, label=albl, zorder=4)
        if ak == "ours_full":
            for i_a, (x_a, y_v) in enumerate(zip(alphas_pct, c15)):
                if i_a == 0:
                    ax_cov.text(x_a - 0.65, y_v, f"{y_v:.1f}%", fontsize=4.1, fontweight="bold",
                                color=TEAL, ha="right", va="center")
                else:
                    ax_cov.text(x_a, y_v + 2.5, f"{y_v:.1f}%", fontsize=4.15, fontweight="bold",
                                color=TEAL, ha="center", va="bottom")
    # Clean vertical double-arrow right at alpha=0.10 showing R=0 -> R=15 coverage lift
    c0_10 = 100.0 * sel["ltt"]["ours_full"]["0"]["0.10"]["pool_unseen"]["cov"]
    c15_10 = 100.0 * sel["ltt"]["ours_full"]["15"]["0.10"]["pool_unseen"]["cov"]
    if c15_10 > c0_10 + 1.0:
        ax_cov.annotate("", xy=(10.0, c15_10 - 1.2), xytext=(10.0, c0_10 + 1.2),
                        arrowprops=dict(arrowstyle="<->", color=TEAL, lw=0.9))
        ax_cov.text(10.55, 0.5 * (c0_10 + c15_10), f"{c15_10 - c0_10:+.1f} pp\n(R=15)",
                    fontsize=4.05, fontweight="bold", color=TEAL, ha="left", va="center")
    ax_cov.set_xlim(1.2, 22.0)
    ax_cov.set_ylim(42, 108)
    ax_cov.set_xticks(alphas_pct)
    ax_cov.set_xticklabels([f"α={a}" for a in alphas_str], fontsize=4.5)
    ax_cov.set_ylabel("Certified Unseen Coverage (%)", fontsize=4.8)
    ax_cov.set_xlabel("Target Risk Level α (δ = 0.10)", fontsize=4.8)
    ax_cov.set_title("Certified Coverage (Hollow: R=0, Solid: R=15)", fontweight="bold", pad=5.0, fontsize=5.35)
    ax_cov.legend(loc="lower right", fontsize=4.1, handlelength=1.1)

    # b2: Empirical Risk vs Risk Ceiling Envelope (diagonal safe zone)
    ax_rsk = fig.add_subplot(gs_b[0, 1])
    clean_ax(ax_rsk, xgrid=True, ygrid=True)
    ax_rsk.fill_between([0, 22], [0, 22], 0, color=MINT_BG, alpha=0.65, zorder=0)
    ax_rsk.plot([0, 22], [0, 22], color=ORANGE, lw=1.0, ls=":", zorder=2)
    ax_rsk.text(6.0, 14.5, "Violates\nRisk > α", fontsize=4.2, style="italic", color=ORANGE, ha="center")
    ax_rsk.text(16.0, 3.2, "Certified Safe\n(Risk ≤ α)", fontsize=4.3, fontweight="bold", color=TEAL, ha="center")
    for ak, _, acol, amkr in ltt_arms:
        r0 = [100.0 * sel["ltt"][ak]["0"][a]["pool_unseen"]["risk"] for a in alphas_str]
        r15 = [100.0 * sel["ltt"][ak]["15"][a]["pool_unseen"]["risk"] for a in alphas_str]
        ax_rsk.plot(alphas_pct, r0, color=acol, lw=0.95, ls="--", marker=amkr, markersize=3.2,
                    markerfacecolor="white", markeredgecolor=acol, zorder=3)
        ax_rsk.plot(alphas_pct, r15, color=acol, lw=(1.55 if ak == "ours_full" else 1.1), ls="-",
                    marker=amkr, markersize=4.0, markeredgecolor="white", markeredgewidth=0.35, zorder=4)
    ax_rsk.set_xlim(3.5, 21.5)
    ax_rsk.set_ylim(0, 21.5)
    ax_rsk.set_xticks(alphas_pct)
    ax_rsk.set_xticklabels([f"{int(a)}%" for a in alphas_pct], fontsize=4.55)
    ax_rsk.set_yticks([0, 5, 10, 15, 20])
    ax_rsk.set_yticklabels(["0%", "5%", "10%", "15%", "20%"], fontsize=4.55)
    ax_rsk.set_xlabel("Target Risk Ceiling α (%)", fontsize=4.8)
    ax_rsk.set_ylabel("Empirical Accepted Risk (%)", fontsize=4.8)
    ax_rsk.set_title("Empirical Risk Control (All ≤ α)", fontweight="bold", pad=5.0, fontsize=5.35)

    # b3: AURC Reduction Dumbbell (R=0 -> R=15) for Train & Unseen
    ax_au = fig.add_subplot(gs_b[0, 2])
    clean_ax(ax_au, xgrid=True, ygrid=False)
    au_rows = []
    for ak, albl, acol, _ in ltt_arms:
        au_rows.append((f"{albl}\n(Train)", sel["aurc"][ak]["0"]["train"]["aurc"],
                        sel["aurc"][ak]["15"]["train"]["aurc"], BLUE, ak == "ours_full"))
        au_rows.append((f"{albl}\n(Unseen)", sel["aurc"][ak]["0"]["unseen"]["aurc"],
                        sel["aurc"][ak]["15"]["unseen"]["aurc"], TEAL, ak == "ours_full"))
    yau = np.arange(len(au_rows))
    ax_au.axhspan(3.5, 5.5, color=MINT_BG, alpha=0.55, zorder=0)
    for i, (lbl, v0, v15, col, is_f) in enumerate(au_rows):
        ax_au.plot([v15, v0], [i, i], color=col, lw=(1.8 if is_f else 1.15), zorder=2)
        ax_au.scatter([v0], [i], s=18, facecolor="white", edgecolor=col, lw=0.95, zorder=3)
        ax_au.scatter([v15], [i], s=(24 if is_f else 18), color=col, edgecolor="white", lw=0.4, zorder=4)
        pct_drop = 100.0 * (v15 - v0) / v0
        ax_au.text(v0 + 0.0020, i, f"{pct_drop:.0f}%", va="center", ha="left",
                   fontsize=(4.35 if is_f else 4.0), fontweight=("bold" if is_f else "normal"), color=col)
        ax_au.text(v15 - 0.0016, i, f"{v15:.4f}", va="center", ha="right",
                   fontsize=3.9, color=INK2)
    ax_au.set_yticks(yau)
    ax_au.set_yticklabels(["Unif. Tr", "Unif. Un", "0.25× Tr", "0.25× Un", "Full Tr", "Full Un"], fontsize=4.6)
    for idx_y in (4, 5):
        ax_au.get_yticklabels()[idx_y].set_fontweight("bold")
        ax_au.get_yticklabels()[idx_y].set_color(TEAL)
    ax_au.set_ylim(len(au_rows) - 0.5, -0.5)
    ax_au.set_xlim(-0.015, 0.078)
    ax_au.set_xticks([0.0, 0.02, 0.04, 0.06])
    ax_au.set_xticklabels(["0", "0.02", "0.04", "0.06"], fontsize=4.5)
    ax_au.set_xlabel("AURC (↓ lower is better; ○ R=0 → ● R=15)", fontsize=4.6)
    drops = [100.0 * (v15 - v0) / max(v0, 1e-12) for _, v0, v15, _, _ in au_rows]
    ax_au.set_title(f"AURC Change ({min(drops):.0f}% to {max(drops):.0f}%)", fontweight="bold", pad=5.0, fontsize=5.35)

    add_section_header(fig, gs_b[0, 0], "b", "Learn-then-Test Selective Deferral at δ = 0.10 & Risk–Coverage AURC", y_pad=0.040)
    save_fig(fig, FIG_DIR / "figTS3_latency_deferral")


def main():
    ap = argparse.ArgumentParser(description="Render all CoFix-GRN tables as Nature-grade visual figures.")
    ap.add_argument("--only", nargs="*", default=None,
                    choices=["figT1", "figT2", "figTS1", "figTS2", "figTS3"])
    args = ap.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    set_style()
    tasks = {
        "figT1": plot_figT1,
        "figT2": plot_figT2,
        "figTS1": plot_figTS1,
        "figTS2": plot_figTS2,
        "figTS3": plot_figTS3,
    }
    wanted = args.only if args.only else list(tasks.keys())
    for k in wanted:
        tasks[k]()
    print("All requested table figures generated successfully.", flush=True)


if __name__ == "__main__":
    main()
