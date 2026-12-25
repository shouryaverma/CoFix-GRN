"""Figure 1: Conceptual overview of CoFix-GRN (Nature editorial Navy/Crimson palette).

Three acts across 180 mm double-column width:
  A  Why cell fates need all fixed points (Waddington landscape & solver bottlenecks)
  B  Exact modular factorization (Tarjan condensation & forcing invariance P' = P u)
  C  Shared neural solver + physics verification -> complete global cell-fate landscape

Usage:
    PYTHONPATH=$REPO python paper/fig1_schematic.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402

FW = 180.0   # Nature double-column width (mm)
FH = 94.0    # Compact panoramic height (mm)

# Unified Nature editorial palette (Deep Oxford Navy + Muted Crimson + Cool Slate)
WHITE = ps.WHITE
INK = ps.INK
SLATE = "#475569"
MUTED = "#7B8794"
SILVER = "#CBD5E1"
DIVIDER = "#E2E8F0"
MIST = "#F4F6F9"

NAVY = ps.C_COFIX           # #1F4E79: stable attractors, exact factorization, CoFix-GRN
NAVY_MD = "#5B8DB8"         # Mid steel-blue for contours & secondary curves
NAVY_LT = "#E5EFF7"         # Soft navy wash
NAVY_PALE = "#F1F6FA"       # Whisper-light valley & module fill

CRIMSON = ps.C_RAND16       # #B83A2D: unstable transition saddles, cross-SCC forcing, bottlenecks
CRIMSON_MD = "#D67A70"      # Soft crimson accent
CRIMSON_LT = "#F9EAE8"      # Whisper-soft crimson wash


def mm_ax(fig, x, y, w, h, frame=False):
    ax = fig.add_axes([x / FW, y / FH, w / FW, h / FH])
    if not frame:
        ax.set_xlim(0, w)
        ax.set_ylim(0, h)
        ax.axis("off")
    return ax


def rbox(ax, cx, cy, w, h, fc=WHITE, ec=SILVER, lw=0.6, r=1.7, ls="-", alpha=1.0, z=2):
    p = FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=z,
    )
    ax.add_patch(p)
    return p


def reg_arrow(ax, p1, p2, activating=True, color=SLATE, lw=0.75, rad=0.12, shrink=5.4, z=4):
    if activating:
        arr = FancyArrowPatch(
            p1, p2, connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=2.3,head_width=1.35",
            color=color, lw=lw, shrinkA=shrink, shrinkB=shrink, zorder=z,
        )
    else:
        arr = FancyArrowPatch(
            p1, p2, connectionstyle=f"arc3,rad={rad}",
            arrowstyle="|-|,widthA=0.0,widthB=1.65",
            color=color, lw=lw, shrinkA=shrink, shrinkB=shrink + 0.5, zorder=z,
        )
    ax.add_patch(arr)


def clean_arrow(ax, p1, p2, color=MUTED, lw=0.9, rad=0.0, shrinkA=0.0, shrinkB=0.0, z=4):
    ax.add_patch(FancyArrowPatch(
        p1, p2, connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=2.9,head_width=1.65",
        color=color, lw=lw, shrinkA=shrinkA, shrinkB=shrinkB, zorder=z,
    ))


def cell_dot(ax, xy, stable=True, r=1.5, z=7):
    if stable:
        ax.add_patch(Circle(xy, r * 1.36, fc=NAVY_LT, ec="none", alpha=0.88, zorder=z - 1))
        ax.add_patch(Circle(xy, r, fc=NAVY, ec=WHITE, lw=0.55, zorder=z))
        ax.add_patch(Circle((xy[0] - r * 0.27, xy[1] + r * 0.27), r * 0.23,
                            fc=WHITE, ec="none", alpha=0.50, zorder=z + 1))
    else:
        ax.add_patch(Circle(xy, r * 1.38, fc=CRIMSON_LT, ec="none", alpha=0.90, zorder=z - 1))
        ax.add_patch(Circle(xy, r, fc=WHITE, ec=CRIMSON, lw=1.05, zorder=z))


def draw_panel_header(ax, h, letter, title):
    ax.text(0.4, h - 0.8, letter, fontsize=8.8, fontweight="bold", color=INK, ha="left", va="top")
    ax.text(5.0, h - 1.5, title, fontsize=6.2, fontweight="bold", color=INK, ha="left", va="top")


def draw_checkmark(ax, cx, cy, size=1.4, color=NAVY, lw=1.1, z=8):
    xs = [cx - 0.55 * size, cx - 0.12 * size, cx + 0.62 * size]
    ys = [cy + 0.02 * size, cy - 0.42 * size, cy + 0.48 * size]
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=z)


def draw_cross(ax, cx, cy, size=1.2, color=CRIMSON, lw=1.0, z=8):
    d = 0.5 * size
    ax.plot([cx - d, cx + d], [cy - d, cy + d], color=color, lw=lw, solid_capstyle="round", zorder=z)
    ax.plot([cx - d, cx + d], [cy + d, cy - d], color=color, lw=lw, solid_capstyle="round", zorder=z)


# ---------------------------------------------------------------------------
# Panel A: Motivation (Waddington Landscape) & Solver Failure Modes
# ---------------------------------------------------------------------------
def draw_panel_a(fig, x0, y0, w, h):
    ax = mm_ax(fig, x0, y0, w, h)
    draw_panel_header(ax, h, "A", "Why cell fates need all fixed points")

    ax.text(w / 2.0, 82.8, "Cell-fate energy landscape", fontsize=5.2, fontweight="bold", color=INK, ha="center", va="bottom")

    xs = np.linspace(-1.45, 1.45, 220)
    V = 0.42 * (xs ** 4 - 2.05 * xs ** 2) + 0.05 * xs + 0.65
    px = w / 2.0 + xs * 16.4
    py = 52.8 + V * 16.4

    base_y = 49.4
    for k, (al, shift) in enumerate([(0.34, 0.0), (0.28, 2.8), (0.22, 5.8)]):
        py_s = np.maximum(base_y, py - shift)
        ax.fill_between(px, base_y, py_s, color=NAVY_LT, alpha=al, lw=0, zorder=1 + k * 0.1)
    for shift in (3.0, 6.2):
        py_e = py - shift
        mask = py_e > base_y + 0.5
        ax.plot(px[mask], py_e[mask], color=NAVY_MD, lw=0.4, alpha=0.35, zorder=2)

    ax.plot(px, py, color=NAVY, lw=1.6, solid_capstyle="round", zorder=4)

    i_left = int(np.argmin(V[:110]))
    i_right = 110 + int(np.argmin(V[110:]))
    i_sad = i_left + int(np.argmax(V[i_left:i_right]))

    p_l = (px[i_left], py[i_left] + 1.4)
    p_s = (px[i_sad], py[i_sad] + 1.55)
    p_r = (px[i_right], py[i_right] + 1.4)

    t_arc = np.linspace(0.08, 0.92, 60)
    ax_c = (1 - t_arc) ** 2 * (p_l[0] + 1.0) + 2 * (1 - t_arc) * t_arc * p_s[0] + t_arc ** 2 * (p_r[0] - 1.0)
    ay_c = (1 - t_arc) ** 2 * (p_l[1] + 2.3) + 2 * (1 - t_arc) * t_arc * (p_s[1] + 6.6) + t_arc ** 2 * (p_r[1] + 2.3)
    ax.plot(ax_c, ay_c, color=CRIMSON_MD, lw=0.85, ls="--", zorder=3)
    ax.add_patch(FancyArrowPatch(
        (ax_c[-4], ay_c[-4]), (ax_c[-1], ay_c[-1]),
        arrowstyle="-|>,head_length=2.1,head_width=1.25", color=CRIMSON_MD, lw=0.85, zorder=4,
    ))

    cell_dot(ax, p_l, stable=True, r=1.75, z=7)
    cell_dot(ax, p_s, stable=False, r=1.7, z=7)
    cell_dot(ax, p_r, stable=True, r=1.75, z=7)

    ax.text(p_l[0], p_l[1] - 4.3, "Fate A", fontsize=5.0, fontweight="bold", color=NAVY, ha="center", va="top")
    ax.text(p_r[0], p_r[1] - 4.3, "Fate B", fontsize=5.0, fontweight="bold", color=NAVY, ha="center", va="top")
    ax.text(p_s[0], p_s[1] + 4.1, "Transition saddle", fontsize=4.85, fontweight="bold", color=CRIMSON, ha="center", va="bottom")

    cell_dot(ax, (12.0, 43.8), stable=True, r=1.05, z=7)
    ax.text(14.2, 43.8, "Stable attractor", fontsize=4.65, color=SLATE, va="center", ha="left")
    cell_dot(ax, (33.8, 43.8), stable=False, r=1.05, z=7)
    ax.text(36.0, 43.8, "Unstable saddle", fontsize=4.65, color=SLATE, va="center", ha="left")

    ax.plot([2.0, w - 2.0], [39.0, 39.0], color=DIVIDER, lw=0.6, zorder=1)
    ax.text(2.0, 36.8, "Existing solvers break down", fontsize=5.1, fontweight="bold", color=SLATE, ha="left", va="top")

    row_ys = [27.5, 16.8, 6.2]

    # 1. ODE integration
    y1 = row_ys[0]
    xm = np.linspace(-1.25, 1.25, 80)
    ym_c = y1 - 1.2 + 1.8 * (xm ** 4 - 1.8 * xm ** 2) + 2.3
    px1 = 10.8 + xm * 6.0
    ax.plot(px1, ym_c, color=SILVER, lw=1.0, zorder=2)
    ax.add_patch(FancyArrowPatch((9.4, y1 + 2.1), (6.2, y1 - 0.1), connectionstyle="arc3,rad=0.22",
                                 arrowstyle="-|>,head_length=1.7,head_width=1.05", color=SLATE, lw=0.75, zorder=4))
    ax.add_patch(FancyArrowPatch((12.2, y1 + 2.1), (15.4, y1 - 0.1), connectionstyle="arc3,rad=-0.22",
                                 arrowstyle="-|>,head_length=1.7,head_width=1.05", color=SLATE, lw=0.75, zorder=4))
    ax.add_patch(Circle((5.4, y1 - 0.6), 0.88, fc=NAVY, ec=WHITE, lw=0.4, zorder=5))
    ax.add_patch(Circle((16.2, y1 - 0.6), 0.88, fc=NAVY, ec=WHITE, lw=0.4, zorder=5))
    draw_cross(ax, 10.8, y1 + 2.6, size=1.75, color=CRIMSON, lw=1.05, z=6)
    ax.text(21.4, y1 + 1.5, "ODE integration", fontsize=5.15, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(21.4, y1 - 1.5, "Misses unstable saddles", fontsize=4.65, color=CRIMSON, ha="left", va="center")

    # 2. Exact polynomial solvers
    y2 = row_ys[1]
    ax.plot([3.8, 17.6], [y2 - 2.5, y2 - 2.5], color=SILVER, lw=0.6, zorder=1)
    ax.plot([3.8, 3.8], [y2 - 2.5, y2 + 3.5], color=SILVER, lw=0.6, zorder=1)
    xe = np.linspace(0, 1, 50)
    ye = y2 - 2.3 + 0.24 * (np.exp(3.2 * xe) - 1.0)
    ax.plot(4.2 + xe * 12.0, ye, color=CRIMSON, lw=1.2, zorder=3)
    ax.plot([3.8, 17.4], [y2 + 2.8, y2 + 2.8], color=MUTED, lw=0.55, ls=":", zorder=2)
    ax.text(14.8, y2 + 3.2, "intractable", fontsize=3.7, color=CRIMSON, ha="right", va="bottom", style="italic")
    ax.text(21.4, y2 + 1.5, "Exact polynomial solvers", fontsize=5.15, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(21.4, y2 - 1.5, "Exponential blow-up with size", fontsize=4.65, color=CRIMSON, ha="left", va="center")

    # 3. Monolithic GNNs
    y3 = row_ys[2]
    rbox(ax, 7.8, y3 + 0.3, 6.6, 5.4, fc=MIST, ec=SILVER, lw=0.65, r=1.0, ls="--", z=1)
    sm_pts = [(6.2, y3 - 1.0), (9.4, y3 - 1.0), (7.8, y3 + 1.6)]
    for p, q in ((0, 1), (1, 2), (2, 0)):
        ax.plot([sm_pts[p][0], sm_pts[q][0]], [sm_pts[p][1], sm_pts[q][1]], color=SLATE, lw=0.55, zorder=2)
    for pt in sm_pts:
        ax.add_patch(Circle(pt, 0.72, fc=SLATE, ec=WHITE, lw=0.35, zorder=3))
    ax.plot([11.6, 13.1], [y3 + 0.3, y3 + 0.3], color=MUTED, lw=0.65, zorder=2)
    rbox(ax, 15.9, y3 + 0.3, 4.3, 4.3, fc=CRIMSON_LT, ec=CRIMSON_MD, lw=0.6, r=0.8, ls=":", z=1)
    lg_pts = [(14.6, y3 - 1.5), (17.2, y3 - 1.5), (18.1, y3 + 0.5), (16.9, y3 + 2.5), (14.4, y3 + 2.1), (15.9, y3 + 0.3)]
    for p, q in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (5, 0), (5, 2), (5, 3)):
        ax.plot([lg_pts[p][0], lg_pts[q][0]], [lg_pts[p][1], lg_pts[q][1]], color=CRIMSON_MD, lw=0.45, zorder=2)
    for pt in lg_pts:
        ax.add_patch(Circle(pt, 0.52, fc=CRIMSON, ec=WHITE, lw=0.3, zorder=3))
    ax.text(21.4, y3 + 1.5, "Whole-network GNNs", fontsize=5.15, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(21.4, y3 - 1.5, "Fail beyond training size", fontsize=4.65, color=CRIMSON, ha="left", va="center")


# ---------------------------------------------------------------------------
# Panel B: Exact Modular Factorization & Forcing Invariance
# ---------------------------------------------------------------------------
def draw_panel_b(fig, x0, y0, w, h):
    ax = mm_ax(fig, x0, y0, w, h)
    draw_panel_header(ax, h, "B", "Exact modular factorization")

    rbox(ax, 14.8, 72.2, 22.4, 15.2, fc=NAVY_PALE, ec=NAVY_MD, lw=0.65, r=3.8, ls="--", z=1)
    rbox(ax, 14.8, 51.2, 24.0, 15.8, fc=NAVY_PALE, ec=NAVY_MD, lw=0.65, r=3.8, ls="--", z=1)

    m1 = [(8.8, 73.6), (14.8, 67.8), (20.8, 73.8)]
    reg_arrow(ax, m1[0], m1[1], True, NAVY, 0.85, rad=0.18, shrink=5.4)
    reg_arrow(ax, m1[1], m1[2], True, NAVY, 0.85, rad=0.18, shrink=5.4)
    reg_arrow(ax, m1[2], m1[0], False, NAVY, 0.85, rad=0.18, shrink=5.4)
    for pt in m1:
        ax.add_patch(Circle(pt, 1.8, fc=WHITE, ec=NAVY, lw=0.95, zorder=5))

    m2 = [(8.2, 54.4), (21.2, 54.4), (11.5, 46.6), (18.2, 46.6)]
    reg_arrow(ax, m2[0], m2[1], False, NAVY, 0.85, rad=0.18, shrink=5.4)
    reg_arrow(ax, m2[1], m2[0], False, NAVY, 0.85, rad=0.18, shrink=5.4)
    reg_arrow(ax, m2[0], m2[2], True, NAVY, 0.8, rad=0.16, shrink=5.4)
    reg_arrow(ax, m2[2], m2[3], True, NAVY, 0.8, rad=0.14, shrink=5.4)
    reg_arrow(ax, m2[3], m2[1], True, NAVY, 0.8, rad=0.16, shrink=5.4)
    for pt in m2:
        ax.add_patch(Circle(pt, 1.8, fc=WHITE, ec=NAVY, lw=0.95, zorder=5))

    # Cross-SCC edges (crimson)
    reg_arrow(ax, m1[1], m2[0], True, CRIMSON, 1.0, rad=0.16, shrink=5.6, z=6)
    reg_arrow(ax, m1[2], m2[1], False, CRIMSON, 1.0, rad=-0.08, shrink=5.6, z=6)

    ax.text(14.8, 82.8, "Any large GRN", fontsize=5.15, fontweight="bold", color=INK, ha="center", va="bottom")
    ax.text(5.0, 78.2, "SCC 1", fontsize=4.2, fontweight="bold", color=NAVY, ha="left", va="center")
    ax.text(4.8, 45.2, "SCC 2", fontsize=4.2, fontweight="bold", color=NAVY, ha="left", va="center")

    clean_arrow(ax, (28.6, 61.8), (37.2, 61.8), color=SLATE, lw=1.0)
    ax.text(32.9, 63.8, "Tarjan\ncondensation", fontsize=4.2, color=SLATE, ha="center", va="bottom", linespacing=1.15)

    dag_pts = [(47.8, 73.8), (42.4, 59.6), (53.2, 59.6), (47.8, 47.4)]
    for p, q in ((0, 1), (0, 2), (1, 3), (2, 3)):
        clean_arrow(ax, dag_pts[p], dag_pts[q], color=CRIMSON_MD, lw=0.95, shrinkA=9.4, shrinkB=9.4, z=3)
    for i, (dx, dy) in enumerate(dag_pts):
        ax.add_patch(Circle((dx, dy), 3.1, fc=NAVY_LT, ec=NAVY, lw=0.95, zorder=5))
        ax.text(dx, dy, f"$M_{i+1}$", fontsize=4.8, fontweight="bold", color=NAVY, ha="center", va="center", zorder=6)
    ax.text(47.8, 82.8, "Acyclic DAG of modules", fontsize=5.15, fontweight="bold", color=INK, ha="center", va="bottom")
    ax.text(47.8, 41.8, "All feedback stays inside SCCs", fontsize=4.35, color=SLATE, ha="center", va="top", style="italic")

    ax.plot([2.0, w - 2.0], [37.0, 37.0], color=DIVIDER, lw=0.6, zorder=1)

    ax.text(w / 2.0, 34.8, "Exact forcing invariance", fontsize=5.3, fontweight="bold", color=INK, ha="center", va="top")

    ax.text(10.4, 28.8, "Upstream state", fontsize=4.6, fontweight="bold", color=SLATE, ha="center", va="bottom")
    up_ys = [24.0, 18.4, 12.8]
    cell_dot(ax, (10.4, up_ys[0]), stable=True, r=1.45, z=6)
    cell_dot(ax, (10.4, up_ys[1]), stable=False, r=1.4, z=6)
    cell_dot(ax, (10.4, up_ys[2]), stable=True, r=1.45, z=6)
    ax.add_patch(Circle((10.4, up_ys[0]), 2.6, fc="none", ec=CRIMSON, lw=0.8, ls="--", zorder=7))
    ax.text(10.4, 8.0, "fixed along\nbranch", fontsize=4.1, color=MUTED, ha="center", va="top", linespacing=1.15)

    ax.add_patch(FancyArrowPatch(
        (14.2, 24.0), (33.6, 24.0),
        arrowstyle="-|>,head_length=2.9,head_width=1.7", color=CRIMSON, lw=1.2, zorder=5,
    ))
    rbox(ax, 23.9, 24.0, 13.4, 6.0, fc=CRIMSON_LT, ec=CRIMSON_MD, lw=0.7, r=1.7, z=6)
    ax.text(23.9, 24.0, r"$P_i' = P_i\,u_i$", fontsize=5.5, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=7)
    ax.text(23.9, 16.2, "Cross-SCC edges\ncollapse into scalar\nproduction rescaling",
            fontsize=4.2, color=SLATE, ha="center", va="center", linespacing=1.2)

    rbox(ax, 46.4, 18.6, 21.4, 17.0, fc=NAVY_PALE, ec=NAVY, lw=0.95, r=3.3, z=2)
    fm = [(41.0, 22.0), (51.8, 22.0), (43.5, 14.3), (49.3, 14.3)]
    for fp in (fm[0], fm[1]):
        ax.add_patch(Circle(fp, 2.65, fc=CRIMSON_LT, ec=CRIMSON, lw=0.75, ls="--", zorder=3))
    reg_arrow(ax, fm[0], fm[1], False, NAVY, 0.85, rad=0.18, shrink=5.1)
    reg_arrow(ax, fm[1], fm[0], False, NAVY, 0.85, rad=0.18, shrink=5.1)
    reg_arrow(ax, fm[0], fm[2], True, NAVY, 0.8, rad=0.16, shrink=5.1)
    reg_arrow(ax, fm[2], fm[3], True, NAVY, 0.8, rad=0.14, shrink=5.1)
    reg_arrow(ax, fm[3], fm[1], True, NAVY, 0.8, rad=0.16, shrink=5.1)
    for pt in fm:
        ax.add_patch(Circle(pt, 1.7, fc=WHITE, ec=NAVY, lw=0.9, zorder=5))
    ax.text(46.4, 28.8, "Autonomous module", fontsize=4.6, fontweight="bold", color=NAVY, ha="center", va="bottom")
    ax.text(46.4, 8.0, "Same ODE family at every\ndepth — no adapters needed",
            fontsize=4.2, fontweight="bold", color=NAVY, ha="center", va="top", linespacing=1.2)


# ---------------------------------------------------------------------------
# Panel C: One Neural Operator + Physics Verification -> Complete Landscape
# ---------------------------------------------------------------------------
def draw_panel_c(fig, x0, y0, w, h):
    ax = mm_ax(fig, x0, y0, w, h)
    draw_panel_header(ax, h, "C", "One neural solver + physics verification")

    ax.text(9.4, 82.8, "Shared SCCNet", fontsize=5.1, fontweight="bold", color=INK, ha="center", va="bottom")
    for k in range(3):
        dx = 4.2 + k * 1.9
        dy = 59.5 + k * 1.35
        fc = [NAVY_LT, "#B7D0E6", NAVY][k]
        ec = [NAVY_MD, NAVY, NAVY][k]
        rbox(ax, dx + 2.9, dy + 8.2, 6.6, 16.0, fc=fc, ec=ec, lw=0.75, r=1.4, z=2 + k)
    front_x = 10.9
    for ny in (64.4, 68.3, 72.2, 76.1):
        ax.add_patch(Circle((front_x, ny), 0.7, fc=WHITE, ec="none", alpha=0.92, zorder=6))
    ax.text(9.4, 55.5, "Predicts candidate\nbasins for any SCC", fontsize=4.25, color=SLATE, ha="center", va="top", linespacing=1.2)

    clean_arrow(ax, (15.8, 69.2), (21.2, 69.2), color=SLATE, lw=0.95)

    ax.text(41.0, 82.8, "Log-Newton & Brouwer check", fontsize=5.1, fontweight="bold", color=INK, ha="center", va="bottom")

    ax_ph = mm_ax(fig, x0 + 26.8, y0 + 55.2, 28.6, 25.0, frame=True)
    for sp in ("top", "right"):
        ax_ph.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_ph.spines[sp].set_color(SILVER)
        ax_ph.spines[sp].set_linewidth(0.6)

    P_t, K_t, T_t, n_t, F_t = 2.0, 1.0, 0.8, 4.0, 0.02

    def hill_rep(z):
        r = (z / T_t) ** n_t
        return (1.0 + F_t * r) / (1.0 + r)

    gx = np.linspace(-1.55, 0.42, 11)
    GY1, GY2 = np.meshgrid(gx, gx)
    X1, X2 = 10.0 ** GY1, 10.0 ** GY2
    U1 = (P_t * hill_rep(X2) - K_t * X1) / (X1 * np.log(10.0))
    U2 = (P_t * hill_rep(X1) - K_t * X2) / (X2 * np.log(10.0))
    mag = np.hypot(U1, U2) + 1e-9
    ax_ph.quiver(GY1, GY2, U1 / mag, U2 / mag, color="#DCE3EB", scale=15, width=0.006, headwidth=3.2, zorder=1)

    z_line = np.linspace(-1.58, 0.46, 240)
    nc = np.log10((P_t / K_t) * hill_rep(10.0 ** z_line))
    ax_ph.plot(nc, z_line, color=NAVY_MD, lw=1.05, alpha=0.9, zorder=2)
    ax_ph.plot(z_line, nc, color=SLATE, lw=0.95, ls="--", alpha=0.65, zorder=2)

    xs_d = 10.0 ** np.linspace(-1.55, 0.45, 3000)
    idx_s = np.nonzero(np.diff(np.sign((P_t / K_t) * hill_rep(xs_d) - xs_d)))[0][0]
    x_sad = xs_d[idx_s]
    xa = 1.99
    for _ in range(60):
        xa = (P_t / K_t) * hill_rep((P_t / K_t) * hill_rep(xa))
    xb = (P_t / K_t) * hill_rep(xa)
    eqs = [(np.log10(xa), np.log10(xb), True),
           (np.log10(x_sad), np.log10(x_sad), False),
           (np.log10(xb), np.log10(xa), True)]
    starts = [(-0.08, -0.78), (-0.52, 0.08), (-1.15, -0.06)]

    for (sx, sy), (ex, ey, is_st) in zip(starts, eqs):
        ax_ph.scatter([sx], [sy], s=17, facecolor=MIST, edgecolor=SLATE, lw=0.75, zorder=4)
        ax_ph.annotate("", xy=(ex, ey), xytext=(sx, sy),
                       arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.14",
                                       color=NAVY, lw=1.05, connectionstyle="arc3,rad=0.18",
                                       shrinkA=2.8, shrinkB=3.8), zorder=5)
        if is_st:
            ax_ph.scatter([ex], [ey], s=36, color=NAVY, edgecolor=WHITE, lw=0.65, zorder=6)
        else:
            ax_ph.scatter([ex], [ey], s=34, facecolor=WHITE, edgecolor=CRIMSON, lw=1.2, zorder=6)

    ax_ph.text(eqs[0][0] - 0.08, eqs[0][1] - 0.16, "+1", fontsize=4.6, fontweight="bold", color=NAVY, ha="right", va="top")
    ax_ph.text(eqs[1][0] + 0.14, eqs[1][1] + 0.14, "−1", fontsize=4.6, fontweight="bold", color=CRIMSON, ha="left", va="bottom")
    ax_ph.text(eqs[2][0] + 0.16, eqs[2][1] + 0.10, "+1", fontsize=4.6, fontweight="bold", color=NAVY, ha="left", va="bottom")

    ax_ph.set_xlim(-1.68, 0.56)
    ax_ph.set_ylim(-1.68, 0.56)
    ax_ph.set_xticks([])
    ax_ph.set_yticks([])
    ax_ph.set_xlabel(r"Gene $x_1$", fontsize=4.4, color=SLATE, labelpad=1.5)
    ax_ph.set_ylabel(r"Gene $x_2$", fontsize=4.4, color=SLATE, labelpad=1.5)

    rbox(ax, 40.4, 47.6, 30.8, 5.0, fc=NAVY_LT, ec=NAVY_MD, lw=0.6, r=1.8, z=3)
    draw_checkmark(ax, 27.8, 47.6, size=1.75, color=NAVY, lw=1.2, z=5)
    ax.text(30.2, 47.6, "Brouwer: (+1) + (−1) + (+1) = +1", fontsize=4.35, fontweight="bold", color=NAVY, va="center", ha="left", zorder=5)

    ax.plot([2.0, w - 2.0], [41.2, 41.2], color=DIVIDER, lw=0.6, zorder=1)

    ax.text(w / 2.0, 39.0, "Global assembly recovers the full landscape", fontsize=5.25, fontweight="bold", color=INK, ha="center", va="top")

    r_pt = (12.4, 29.8)
    lvl1 = [(6.0, 21.0), (12.4, 21.0), (18.8, 21.0)]
    lvl2 = [(4.0, 12.2), (8.0, 12.2), (12.4, 12.2), (16.8, 12.2), (20.8, 12.2)]
    for p in lvl1:
        ax.plot([r_pt[0], p[0]], [r_pt[1], p[1]], color=SILVER, lw=0.95, zorder=2)
    for p, q in ((lvl1[0], lvl2[0]), (lvl1[0], lvl2[1]), (lvl1[1], lvl2[2]),
                 (lvl1[2], lvl2[3]), (lvl1[2], lvl2[4])):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=NAVY_MD, lw=0.95, zorder=2)
    ax.add_patch(Circle(r_pt, 1.6, fc=MIST, ec=SLATE, lw=0.8, zorder=4))
    cell_dot(ax, lvl1[0], True, 1.12, z=5)
    cell_dot(ax, lvl1[1], False, 1.12, z=5)
    cell_dot(ax, lvl1[2], True, 1.12, z=5)
    for idx_l, is_s in enumerate((True, False, True, False, True)):
        cell_dot(ax, lvl2[idx_l], is_s, 1.12, z=5)
    ax.text(12.4, 7.2, "Branch-by-branch\nassembly", fontsize=4.3, color=SLATE, ha="center", va="top", linespacing=1.2)

    clean_arrow(ax, (22.8, 21.0), (27.8, 21.0), color=SLATE, lw=0.95)

    xg = np.linspace(-2.05, 2.05, 240)
    Vg = 0.085 * xg ** 6 - 0.56 * xg ** 4 + 0.88 * xg ** 2 + 0.015 * xg
    Vg = (Vg - Vg.min()) / (Vg.max() - Vg.min())
    pgx = 42.4 + xg * 6.3
    pgy = 13.4 + Vg * 12.2

    base_g = 11.0
    for k, (al, sh) in enumerate([(0.34, 0.0), (0.26, 2.0)]):
        ax.fill_between(pgx, base_g, np.maximum(base_g, pgy - sh), color=NAVY_LT, alpha=al, lw=0, zorder=1 + k * 0.1)
    ax.plot(pgx, pgy, color=NAVY, lw=1.55, solid_capstyle="round", zorder=4)

    dV = np.diff(Vg)
    mins = np.where((dV[:-1] < 0) & (dV[1:] >= 0))[0] + 1
    maxs = np.where((dV[:-1] > 0) & (dV[1:] <= 0))[0] + 1
    for im in mins:
        cell_dot(ax, (pgx[im], pgy[im] + 1.15), stable=True, r=1.2, z=7)
    for ix in maxs:
        cell_dot(ax, (pgx[ix], pgy[ix] + 1.15), stable=False, r=1.15, z=7)

    draw_checkmark(ax, 31.4, 32.4, size=1.55, color=NAVY, lw=1.2, z=7)
    ax.text(33.5, 32.4, "Parity-checked & exact stability", fontsize=4.25, fontweight="bold", color=NAVY, va="center", ha="left")
    ax.text(42.4, 7.2, "Complete cell-fate map\n(all attractors & saddles)", fontsize=4.3, fontweight="bold",
            color=INK, ha="center", va="top", linespacing=1.2)


def main():
    ps.set_nature_style()
    fig = plt.figure(figsize=(FW * ps.MM, FH * ps.MM), facecolor=WHITE)

    ax_bg = mm_ax(fig, 0, 0, FW, FH)
    ax_bg.plot([59.2, 59.2], [3.5, FH - 3.5], color=DIVIDER, lw=0.7, zorder=0)
    ax_bg.plot([121.6, 121.6], [3.5, FH - 3.5], color=DIVIDER, lw=0.7, zorder=0)

    draw_panel_a(fig, 1.0, 1.5, 57.2, FH - 3.0)
    draw_panel_b(fig, 60.4, 1.5, 60.0, FH - 3.0)
    draw_panel_c(fig, 122.8, 1.5, 56.2, FH - 3.0)

    ps.save_fig(fig, "fig1_method_schematic")


if __name__ == "__main__":
    main()
