"""PNAS Figure 1: Unified Compositional Fixed-Point Framework schematic.

Draws a self-contained, publication-grade 4-panel vector schematic in millimetre coordinates
(183 mm double-column width, 128 mm height, Okabe-Ito/Tol colorblind-safe palette):
  (a) Exact DAG Reduction & Forcing Invariance (P' = P * u -> single unified operator)
  (b) Unified SCC Neural Operator (SCCNet) & Physics/Topological Supervision
  (c) Physics-Guided Data & Compute Efficiency (Power-SBAL + GPU solver + InfoBatch)
  (d) Compositional Global Assembly, Newton Polish & Learn-then-Test Selective Deferral

Usage:
    PYTHONPATH=$REPO python paper/schematics.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import ArrowStyle, Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "paper" / "figures"

MM = 1.0 / 25.4
FW = 183.0   # PNAS 2-column width (mm)
FH = 132.0   # balanced 2x2 height (mm)

# Colorblind-safe Okabe-Ito / Tol palette matching paper/figures.py
INK = "#1A1A1A"
INK2 = "#4D4D4D"
RULE = "#C8CFD8"
BG_CARD = "#FAFBFC"

BLUE = "#0072B2"
BLUE_LT = "#E8F2FA"
BLUE_MD = "#88BCE0"

TEAL = "#009E73"
TEAL_LT = "#E6F6F0"
TEAL_MD = "#76CEB4"

AMBER = "#E69F00"
AMBER_LT = "#FEF6E4"
ORANGE = "#D55E00"
ORANGE_LT = "#FDEEE5"

PURPLE = "#7570B3"
PURPLE_LT = "#F1EFF8"

GREY = "#7A7A7A"
GREY_LT = "#F0F1F3"


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.color": INK,
    })


def mm_ax(fig, x, y, w, h):
    ax = fig.add_axes([x / FW, y / FH, w / FW, h / FH])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_axis_off()
    return ax


def rbox(ax, cx, cy, w, h, fc="white", ec=RULE, lw=0.6, r=1.8, ls="-", z=2):
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    ))


def rot(v, ang):
    c, s = np.cos(ang), np.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def reg_edge(ax, p, q, sign=1, rad=0.0, r=2.0, col=INK, lw=0.7, scale=0.85, z=4):
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = (q - p) / np.linalg.norm(q - p)
    th = np.arctan(2.0 * rad)
    a = p + r * rot(d, -th)
    b = q - (r + 0.25 * scale) * rot(d, th)
    st = ArrowStyle("-|>", head_length=0.28 * scale, head_width=0.16 * scale) if sign > 0 else ArrowStyle("-[", widthB=0.34 * scale, lengthB=0.0)
    ax.add_patch(FancyArrowPatch(
        a, b, arrowstyle=st, mutation_scale=10, lw=lw, color=col,
        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z,
    ))


def flow_arrow(ax, p, q, col=INK2, lw=0.85, rad=0.0, ls="-", scale=0.95, z=5):
    ax.add_patch(FancyArrowPatch(
        p, q,
        arrowstyle=ArrowStyle("-|>", head_length=0.30 * scale, head_width=0.17 * scale),
        mutation_scale=10, lw=lw, color=col, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z,
    ))


def gene_node(ax, xy, lbl, r=2.05, fc="white", ec=INK, lw=0.75, fs=5.0, z=5):
    ax.add_patch(Circle(xy, r, facecolor=fc, edgecolor=ec, lw=lw, zorder=z))
    ax.text(xy[0], xy[1], lbl, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK, zorder=z + 1)


def fp_ball(ax, xy, stable=True, col=TEAL, r=1.15, z=6):
    fc = col if stable else "white"
    ax.add_patch(Circle(xy, r, facecolor=fc, edgecolor=col, lw=0.85, zorder=z))


def draw_panel_frame(ax, w, h, letter, title):
    rbox(ax, w / 2, h / 2, w - 0.6, h - 0.6, fc=BG_CARD, ec=RULE, lw=0.55, r=2.2, z=0)
    ax.text(2.4, h - 2.3, letter, fontsize=8.4, fontweight="bold", color=INK, ha="left", va="top", zorder=6)
    ax.text(6.6, h - 2.5, title, fontsize=6.7, fontweight="bold", color=INK, ha="left", va="top", zorder=6)


# ---------------------------------------------------------------------------
# Panel (a): Exact DAG Reduction & Forcing Invariance
# ---------------------------------------------------------------------------
def draw_panel_a(ax, w, h):
    draw_panel_frame(ax, w, h, "a", "Exact DAG Reduction & Forcing Invariance")

    # Left: Original 7-gene GRN decomposed into SCC1 (root) -> SCC2 (forced)
    rbox(ax, 14.5, 42.5, 22.0, 17.5, fc=BLUE_LT, ec=BLUE_MD, lw=0.75, r=2.2, ls="--", z=1)
    ax.text(5.2, 49.8, "SCC₁ (Root)", fontsize=5.2, fontweight="bold", color=BLUE, ha="left", va="top", zorder=6)
    g1 = (8.5, 42.2)
    g2 = (14.5, 37.0)
    g3 = (20.8, 42.8)
    gene_node(ax, g1, "1", fc="white", ec=BLUE)
    gene_node(ax, g2, "2", fc="white", ec=BLUE)
    gene_node(ax, g3, "3", fc="white", ec=BLUE)
    reg_edge(ax, g1, g3, +1, rad=-0.20, col=BLUE)
    reg_edge(ax, g3, g2, -1, rad=-0.18, col=BLUE)
    reg_edge(ax, g2, g1, -1, rad=-0.18, col=BLUE)

    rbox(ax, 14.5, 20.0, 22.0, 17.5, fc=TEAL_LT, ec=TEAL_MD, lw=0.75, r=2.2, ls="--", z=1)
    ax.text(14.5, 27.9, "SCC₂ (Downstream)", fontsize=5.1, fontweight="bold", color=TEAL, ha="center", va="top", zorder=6)
    g4 = (8.2, 21.0)
    g5 = (14.6, 14.8)
    g6 = (20.8, 21.0)
    g7 = (20.8, 14.8)
    for pt, lb in ((g4, "4"), (g5, "5"), (g6, "6"), (g7, "7")):
        gene_node(ax, pt, lb, fc="white", ec=TEAL)
    reg_edge(ax, g4, g6, -1, rad=0.18, col=TEAL)
    reg_edge(ax, g6, g4, -1, rad=0.18, col=TEAL)
    reg_edge(ax, g6, g7, +1, rad=0.0, col=TEAL)
    reg_edge(ax, g7, g5, +1, rad=0.0, col=TEAL)
    reg_edge(ax, g5, g4, -1, rad=0.0, col=TEAL)

    # One-way cross edges SCC1 -> SCC2
    reg_edge(ax, g2, g4, +1, rad=0.18, col=ORANGE, lw=0.85)
    reg_edge(ax, g3, g6, -1, rad=-0.10, col=ORANGE, lw=0.85)
    ax.text(26.6, 31.6, "one-way\ncross edges", fontsize=4.6, color=ORANGE, ha="center", va="center", fontweight="bold")

    # Middle: Tarjan condensation -> upstream states
    flow_arrow(ax, (26.2, 42.5), (34.4, 42.5), col=BLUE, lw=0.9)
    ax.text(30.3, 45.0, "Tarjan\nSCC", fontsize=4.6, color=INK2, ha="center", va="bottom")

    rbox(ax, 46.8, 42.5, 23.8, 17.5, fc="white", ec=BLUE, lw=0.75, r=2.0, z=2)
    ax.text(46.8, 49.7, "Solve Root SCC₁", fontsize=5.3, fontweight="bold", color=BLUE, ha="center", va="top", zorder=6)
    # Mini landscape curve with 2 stable valleys + 1 saddle
    xs = np.linspace(38.0, 55.6, 80)
    ys = 41.4 + 2.3 * np.cos((xs - 46.8) * 0.54)
    ax.plot(xs, ys, color=BLUE_MD, lw=0.95, zorder=4)
    fp_ball(ax, (41.0, 39.1), stable=True, col=BLUE, r=1.12)
    fp_ball(ax, (46.8, 43.7), stable=False, col=BLUE, r=1.12)
    fp_ball(ax, (52.6, 39.1), stable=True, col=BLUE, r=1.12)
    ax.text(46.8, 35.6, r"fixed points $\{x_1^{*(1)},\dots,x_1^{*(k_1)}\}$", fontsize=4.45, color=INK, ha="center", va="center")

    # Right: Forcing collapse into P' = P * u
    flow_arrow(ax, (59.2, 42.5), (65.0, 42.5), col=ORANGE, lw=0.9)
    rbox(ax, 76.2, 42.5, 21.5, 17.5, fc=ORANGE_LT, ec=ORANGE, lw=0.75, r=2.0, z=2)
    ax.text(76.2, 49.6, "Branch Forcing", fontsize=5.3, fontweight="bold", color=ORANGE, ha="center", va="top")
    ax.text(76.2, 42.5, r"$u_i^{(m)} = \prod_{j \to i} H_{ji}(x_{1,j}^{*(m)})$", fontsize=5.4, color=INK, ha="center", va="center")
    ax.text(76.2, 36.2, "constant scalar per node", fontsize=4.6, color=INK2, ha="center", va="center")

    # Arrow down into Forced-Frame SCC2 ODE
    flow_arrow(ax, (76.2, 33.4), (76.2, 28.8), col=TEAL, lw=0.95)
    flow_arrow(ax, (26.5, 20.5), (36.5, 20.5), col=TEAL, lw=0.9)
    rbox(ax, 61.8, 20.5, 50.0, 16.0, fc=TEAL_LT, ec=TEAL, lw=0.85, r=2.0, z=2)
    ax.text(61.8, 26.8, "Downstream SCC₂ in Exact Forced Frame", fontsize=5.4, fontweight="bold", color=TEAL, ha="center", va="top")
    ax.text(61.8, 20.6, r"$0 = P_i' \prod_{l \in \mathrm{SCC}_2} H_{li}(x_l) - K_i x_i,\;\; P_i' = P_i u_i^{(m)}$",
            fontsize=5.3, color=INK, ha="center", va="center")
    ax.text(61.8, 14.5, "Identical Hill ODE class to an autonomous root SCC", fontsize=4.7, color=INK2, ha="center", va="center")

    # Bottom takeaway banner
    rbox(ax, w / 2, 6.4, w - 6.4, 7.2, fc=TEAL, ec="none", r=1.8, z=3)
    ax.text(w / 2, 6.4, "Exact ODE Invariance:  P' = P · u  →  One Unified SCC Operator (SCCNet)",
            fontsize=5.4, fontweight="bold", color="white", ha="center", va="center", zorder=4)


# ---------------------------------------------------------------------------
# Panel (b): Unified SCC Neural Operator & Physics Supervision
# ---------------------------------------------------------------------------
def draw_panel_b(ax, w, h):
    draw_panel_frame(ax, w, h, "b", "Unified SCC Operator (SCCNet) & Physics Supervision")

    # Architecture pipeline (top row, y = 41.5)
    y_top = 42.2
    stages = [
        (11.8, 17.2, "Forced-Frame\nSCC Graph", "P'=P·u, K, x_max\nadj, T, n, F, TC", BLUE_LT, BLUE),
        (33.2, 18.8, "Edge-Conditioned\nGNN + Attn", "6 GraphNet layers\nd=256, readout g", TEAL_LT, TEAL),
        (55.4, 18.8, "DETR Set\nSlot Decoder", "16 learnable slots\n4 cross-attn layers", TEAL_LT, TEAL),
        (77.2, 17.8, "Set Prediction\nHeads", "exist, x*, charpoly\nstability, odd k", "white", TEAL),
    ]
    for cx, bw, t1, t2, fc, ec in stages:
        rbox(ax, cx, y_top, bw, 17.5, fc=fc, ec=ec, lw=0.8, r=2.0, z=2)
        ax.text(cx, y_top + 6.4, t1, fontsize=5.2, fontweight="bold", color=(BLUE if ec == BLUE else TEAL),
                ha="center", va="top", linespacing=1.15)
        ax.text(cx, y_top - 1.4, t2, fontsize=4.5, color=INK, ha="center", va="top", linespacing=1.22)

    flow_arrow(ax, (20.7, y_top), (23.5, y_top), col=INK2, lw=0.85)
    flow_arrow(ax, (42.9, y_top), (45.7, y_top), col=INK2, lw=0.85)
    flow_arrow(ax, (65.1, y_top), (68.0, y_top), col=INK2, lw=0.85)

    # Hungarian matching note connecting Decoder -> Loss cards
    ax.text(41.5, 31.3, "Hungarian Set Matching (10.4M params, shared across all SCCs)",
            fontsize=4.75, fontweight="bold", color=INK2, ha="center", va="center")
    flow_arrow(ax, (77.2, 33.2), (77.2, 27.3), col=TEAL, lw=0.8)
    flow_arrow(ax, (44.4, 29.0), (44.4, 27.3), col=TEAL, lw=0.8)
    flow_arrow(ax, (15.6, 29.0), (15.6, 27.3), col=BLUE, lw=0.8)
    ax.plot([15.6, 77.2], [29.0, 29.0], color=RULE, lw=0.65, zorder=2)

    # Three clean supervision cards at bottom (y = 14.8)
    y_bot = 14.8
    cards = [
        (15.6, 26.2, "Topological Constraints",
         "• Brouwer: Σ sgn det(−J) = +1\n• Odd count (k = 1, 3, …, 15)\n• Thomas: no +loop → k = 1",
         BLUE_LT, BLUE, 4.25),
        (44.4, 26.8, "Worst-Gene (L∞) Loss",
         r"$\mathcal{L}_{\infty} = \max_{i \leq n}\,\mathrm{Huber}_\delta(\hat{z}_i, z_i^*)$" + "\nTargets single outlier genes\nthat break max-norm FP-HD",
         PURPLE_LT, PURPLE, 4.35),
        (73.2, 26.4, "Log-Balanced Rel-ODE",
         r"$r_i = \frac{f_i}{P_i' R_i + K_i x_i} = \tanh\!\left(\frac{1}{2}\log\frac{P_i' R_i}{K_i x_i}\right)$" + "\nEqual gradient on ON & OFF genes",
         TEAL_LT, TEAL, 4.35),
    ]
    for cx, bw, title, body, fc, ec, fs in cards:
        rbox(ax, cx, y_bot, bw, 23.0, fc=fc, ec=ec, lw=0.75, r=2.0, z=2)
        ax.text(cx, y_bot + 9.4, title, fontsize=5.1, fontweight="bold", color=ec, ha="center", va="top")
        ax.text(cx, y_bot + 3.6, body, fontsize=fs, color=INK, ha="center", va="top", linespacing=1.42)


# ---------------------------------------------------------------------------
# Panel (c): Physics-Guided Data & Compute Efficiency
# ---------------------------------------------------------------------------
def draw_panel_c(ax, w, h):
    draw_panel_frame(ax, w, h, "c", "Physics-Guided Data & Compute Efficiency")

    # 4-node cyclic efficiency loop
    # Top-left: Candidate Pool
    rbox(ax, 20.0, 43.2, 33.4, 15.5, fc=GREY_LT, ec=GREY, lw=0.75, r=2.0, z=2)
    ax.text(20.0, 49.0, "1. Unsolved Candidate Pool", fontsize=5.2, fontweight="bold", color=INK, ha="center", va="top")
    ax.text(20.0, 43.8, "8×–10× random (G, θ, u), n = 2–8\nZero ODE solves; train topologies only",
            fontsize=4.5, color=INK2, ha="center", va="top", linespacing=1.28)

    # Top-right: Power-SBAL GPU Scoring
    rbox(ax, 66.8, 43.2, 36.8, 15.5, fc=AMBER_LT, ec=AMBER, lw=0.8, r=2.0, z=2)
    ax.text(66.8, 49.0, "2. Physics-Residual Power-SBAL", fontsize=5.2, fontweight="bold", color=ORANGE, ha="center", va="top")
    ax.text(66.8, 44.0, r"Score $s_i = \tau_{\mathrm{tract}}(\log(1{+}r_i/0.05) + H_k)$" + "\nGumbel top-k + uniform floor → 1.5–2.4× k ≥ 3",
            fontsize=4.45, color=INK, ha="center", va="top", linespacing=1.28)

    # Bottom-right: GPU Float64 Certified Solver
    rbox(ax, 66.8, 16.5, 36.8, 17.5, fc=BLUE_LT, ec=BLUE, lw=0.8, r=2.0, z=2)
    ax.text(66.8, 23.4, "3. Certified Float64 Solver", fontsize=5.2, fontweight="bold", color=BLUE, ha="center", va="top")
    ax.text(66.8, 18.0, "Multi-start Newton + Brouwer degree check\nOnly solve selected high-value systems\n→ 4.1× fewer solves (0.57M vs 2.31M)",
            fontsize=4.45, color=INK, ha="center", va="top", linespacing=1.26)

    # Bottom-left: InfoBatch Dynamic Pruning + Calib Tail
    rbox(ax, 20.0, 16.5, 33.4, 17.5, fc=TEAL_LT, ec=TEAL, lw=0.85, r=2.0, z=2)
    ax.text(20.0, 23.4, "4. InfoBatch + Calib Tail", fontsize=5.2, fontweight="bold", color=TEAL, ha="center", va="top")
    ax.text(20.0, 18.0, "Drop easy samples w.p. r; rescale\nkept loss by 1/(1−r) (unbiased)\n→ −21% to −27% steps + uniform tail",
            fontsize=4.45, color=INK, ha="center", va="top", linespacing=1.26)

    # Loop arrows
    flow_arrow(ax, (37.1, 43.2), (48.0, 43.2), col=ORANGE, lw=0.95)
    flow_arrow(ax, (66.8, 35.1), (66.8, 25.8), col=BLUE, lw=0.95)
    flow_arrow(ax, (48.0, 16.5), (37.1, 16.5), col=TEAL, lw=0.95)
    flow_arrow(ax, (20.0, 25.8), (20.0, 35.1), col=TEAL, lw=0.9, ls="--")
    ax.text(11.6, 30.5, "Iterative\nrounds\n(R0→R2)", fontsize=4.5, fontweight="bold", color=TEAL, ha="center", va="center")
    ax.text(74.8, 30.5, "Selected\n10–12%", fontsize=4.5, fontweight="bold", color=BLUE, ha="left", va="center")
    ax.text(42.5, 19.2, "Certified\nlabels", fontsize=4.5, fontweight="bold", color=INK2, ha="center", va="bottom")


# ---------------------------------------------------------------------------
# Panel (d): Compositional Global Assembly & Certified Deployment
# ---------------------------------------------------------------------------
def draw_panel_d(ax, w, h):
    draw_panel_frame(ax, w, h, "d", "Compositional Assembly & Certified Deployment")

    # Stage 1 (left): Branch Enumeration & Block-Triangular Stability
    rbox(ax, 17.8, 29.8, 30.0, 45.2, fc="white", ec=TEAL, lw=0.8, r=2.0, z=2)
    ax.text(17.8, 50.8, "1. Topological Assembly", fontsize=5.3, fontweight="bold", color=TEAL, ha="center", va="top")
    # Crisp branching tree diagram
    root_pt = (17.8, 44.6)
    b1, b2, b3 = (9.2, 37.6), (17.8, 37.6), (26.4, 37.6)
    c1, c2, c3, c4 = (7.0, 30.2), (11.4, 30.2), (17.8, 30.2), (26.4, 30.2)
    for b in (b1, b2, b3):
        ax.plot([root_pt[0], b[0]], [root_pt[1], b[1]], color=BLUE_MD, lw=0.85, zorder=3)
    for p, q in ((b1, c1), (b1, c2), (b2, c3), (b3, c4)):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=TEAL_MD, lw=0.85, zorder=3)
    ax.add_patch(Circle(root_pt, 1.8, facecolor=BLUE_LT, edgecolor=BLUE, lw=0.8, zorder=4))
    ax.text(root_pt[0], root_pt[1], "R", fontsize=4.6, fontweight="bold", color=BLUE, ha="center", va="center", zorder=5)
    fp_ball(ax, b1, stable=True, col=BLUE, r=1.15)
    fp_ball(ax, b2, stable=False, col=BLUE, r=1.15)
    fp_ball(ax, b3, stable=True, col=BLUE, r=1.15)
    fp_ball(ax, c1, stable=True, col=TEAL, r=1.15)
    fp_ball(ax, c2, stable=False, col=TEAL, r=1.15)
    fp_ball(ax, c3, stable=True, col=TEAL, r=1.15)
    fp_ball(ax, c4, stable=True, col=TEAL, r=1.15)

    # Legend for balls
    fp_ball(ax, (8.2, 25.0), stable=True, col=INK, r=0.85)
    ax.text(10.0, 25.0, "stable", fontsize=4.4, color=INK, ha="left", va="center")
    fp_ball(ax, (19.0, 25.0), stable=False, col=INK, r=0.85)
    ax.text(20.8, 25.0, "saddle", fontsize=4.4, color=INK, ha="left", va="center")

    ax.text(17.8, 21.6, r"$K_{\mathrm{global}} = \sum_{b} k_b$", fontsize=5.2, fontweight="bold", color=INK, ha="center", va="top")
    ax.text(17.8, 16.0, "Block-triangular Jacobian:\n" + r"$\lambda(J) = \bigcup\,\lambda(J_{\mathrm{SCC}})$ (exact)",
            fontsize=4.35, color=INK2, ha="center", va="top", linespacing=1.25)

    # Arrow Stage 1 -> Stage 2
    flow_arrow(ax, (33.2, 41.8), (38.0, 41.8), col=INK2, lw=0.85)
    # Arrow Stage 1 -> Stage 3
    flow_arrow(ax, (33.2, 19.0), (38.0, 19.0), col=PURPLE, lw=0.85)

    # Stage 2 (top-right): Optional Brouwer-Verified Log-Newton (R = 15)
    rbox(ax, 62.2, 42.4, 46.8, 20.0, fc=ORANGE_LT, ec=ORANGE, lw=0.75, r=2.0, z=2)
    ax.text(62.2, 50.8, "2. Brouwer-Verified Log-Newton (R = 15)", fontsize=5.2, fontweight="bold", color=ORANGE, ha="center", va="top")
    # Mini valley showing slot sliding to exact root
    vx = np.linspace(42.0, 57.6, 60)
    vy = 37.6 + 0.088 * (vx - 49.8) ** 2
    ax.plot(vx, vy, color=ORANGE, lw=0.95, zorder=3)
    fp_ball(ax, (44.8, 37.6 + 0.088 * (44.8 - 49.8) ** 2), stable=False, col=GREY, r=1.05)
    fp_ball(ax, (49.8, 37.6), stable=True, col=TEAL, r=1.15)
    flow_arrow(ax, (45.7, 39.8), (48.8, 38.3), col=ORANGE, lw=0.8, rad=0.22, scale=0.75)
    ax.text(44.5, 43.4, "ML slot", fontsize=4.3, color=INK2, ha="center")
    ax.text(49.8, 34.4, r"$x^*$", fontsize=4.8, color=TEAL, fontweight="bold", ha="center")
    ax.text(71.4, 41.2, "• Damped log-space Newton (y = log x)\n• Exact eigvals(J) & Brouwer parity check\n• Batched SCCs: 2.5–3.2× faster vs. DAG",
            fontsize=4.15, color=INK, ha="center", va="center", linespacing=1.35)

    # Stage 3 (bottom-right): Learn-then-Test Selective Deferral
    rbox(ax, 62.2, 18.8, 46.8, 23.2, fc=PURPLE_LT, ec=PURPLE, lw=0.8, r=2.0, z=2)
    ax.text(62.2, 28.8, "3. Learn-then-Test Selective Deferral", fontsize=5.2, fontweight="bold", color=PURPLE, ha="center", va="top")
    # Decision gate inside box
    rbox(ax, 48.0, 19.6, 15.0, 8.2, fc="white", ec=PURPLE, lw=0.7, r=1.4, z=3)
    ax.text(48.0, 19.6, "Uncertainty\n" + r"$S(x) \leq \hat{\tau}_\alpha$?", fontsize=4.4, fontweight="bold", color=PURPLE, ha="center", va="center")
    flow_arrow(ax, (55.8, 21.4), (62.5, 23.4), col=TEAL, lw=0.8, scale=0.8)
    flow_arrow(ax, (55.8, 17.8), (62.5, 15.8), col=ORANGE, lw=0.8, scale=0.8)
    rbox(ax, 73.2, 23.6, 20.5, 5.2, fc=TEAL_LT, ec=TEAL, lw=0.7, r=1.2, z=3)
    ax.text(73.2, 23.6, "Accept (Risk ≤ α, δ=0.10)", fontsize=4.45, fontweight="bold", color=TEAL, ha="center", va="center")
    rbox(ax, 73.2, 15.6, 20.5, 5.2, fc=GREY_LT, ec=GREY, lw=0.7, r=1.2, z=3)
    ax.text(73.2, 15.6, "Defer to Certified Solver", fontsize=4.45, fontweight="bold", color=INK2, ha="center", va="center")
    ax.text(62.2, 10.0, "Bonferroni guarantee: 66.8% (R=0) / 87.6% (R=15) unseen cov. at α=0.10",
            fontsize=3.8, color=INK2, ha="center", va="center")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    set_style()
    fig = plt.figure(figsize=(FW * MM, FH * MM))

    # 2x2 balanced panels with 3.5 mm gutter
    pw, ph = 88.0, 62.5
    ax_a = mm_ax(fig, 1.8, 67.8, pw, ph)
    ax_b = mm_ax(fig, 93.2, 67.8, pw, ph)
    ax_c = mm_ax(fig, 1.8, 1.8, pw, ph)
    ax_d = mm_ax(fig, 93.2, 1.8, pw, ph)

    draw_panel_a(ax_a, pw, ph)
    draw_panel_b(ax_b, pw, ph)
    draw_panel_c(ax_c, pw, ph)
    draw_panel_d(ax_d, pw, ph)

    base = OUT_DIR / "fig1_method_schematic"
    for ext in ("pdf", "png"):
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(f"{base}.{ext}", bbox_inches="tight", pad_inches=0.03, **kw)
    plt.close(fig)
    print(f"wrote {base}.pdf and .png", flush=True)


if __name__ == "__main__":
    main()
