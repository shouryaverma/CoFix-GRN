"""Minimalist Nature-grade conceptual illustration for Figure 1 of CoFix-GRN.

Pure conceptual overview (zero empirical results, minimal color palette, minimal text)
telling the scientific story in three clean acts at a glance:
  (a) Motivation & bottleneck: cell-fate landscapes require both stable attractors and
      unstable transition saddles, yet ODE integration, algebraic solvers and monolithic
      GNNs each break down.
  (b) Mathematical insight: exact SCC condensation and forcing invariance (P' = P u)
      reduce any large GRN to one autonomous module equation family.
  (c) Compositional neural-physics solver: one shared neural operator proposes basins,
      log-Newton and Brouwer parity certify every attractor and saddle, and topological
      assembly reconstructs the complete global cell-fate landscape.

Generates:
  paper/figures/fig1_method_schematic.{pdf,png}

Usage:
  PYTHONPATH=$REPO python paper/schematics.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Arc
import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "paper" / "figures"

MM = 1.0 / 25.4
FW = 183.0   # Double-column Nature/PNAS width (mm)
FH = 98.0    # Sleek, airy panoramic overview height (mm)

# Minimalist 2-hue + neutral palette (Nature editorial restraint)
WHITE = "#FFFFFF"
INK = "#1E242B"
SLATE = "#5B6572"
MUTED = "#8B95A2"
SILVER = "#D4DCE4"
DIVIDER = "#E4E9EF"
MIST = "#F5F7FA"

TEAL = "#0E7C66"       # Primary: stable cell fates / exact factorization / CoFix-GRN
TEAL_MD = "#5BA897"    # Mid teal for contours & secondary curves
TEAL_LT = "#E6F4F0"    # Whisper-soft teal wash
TEAL_PALE = "#F1FAF7"  # Ultra-light valley fill

CORAL = "#C85A32"      # Single accent: unstable transition saddles / cross-SCC forcing / bottlenecks
CORAL_MD = "#DF8B6B"   # Soft coral accent
CORAL_LT = "#FCEEE8"   # Whisper-soft coral wash


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def mm_ax(fig, x, y, w, h, frame=False):
    ax = fig.add_axes([x / FW, y / FH, w / FW, h / FH])
    if not frame:
        ax.set_xlim(0, w)
        ax.set_ylim(0, h)
        ax.axis("off")
    return ax


def rbox(ax, cx, cy, w, h, fc=WHITE, ec=SILVER, lw=0.6, r=1.8, ls="-", alpha=1.0, z=2):
    p = FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=z,
    )
    ax.add_patch(p)
    return p


def reg_arrow(ax, p1, p2, activating=True, color=SLATE, lw=0.75, rad=0.12, shrink=5.6, z=4):
    if activating:
        arr = FancyArrowPatch(
            p1, p2, connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=2.4,head_width=1.4",
            color=color, lw=lw, shrinkA=shrink, shrinkB=shrink, zorder=z,
        )
    else:
        arr = FancyArrowPatch(
            p1, p2, connectionstyle=f"arc3,rad={rad}",
            arrowstyle="|-|,widthA=0.0,widthB=1.7",
            color=color, lw=lw, shrinkA=shrink, shrinkB=shrink + 0.5, zorder=z,
        )
    ax.add_patch(arr)


def clean_arrow(ax, p1, p2, color=MUTED, lw=0.95, rad=0.0, shrinkA=0.0, shrinkB=0.0, z=4):
    ax.add_patch(FancyArrowPatch(
        p1, p2, connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=3.0,head_width=1.75",
        color=color, lw=lw, shrinkA=shrinkA, shrinkB=shrinkB, zorder=z,
    ))


def cell_dot(ax, xy, stable=True, r=1.55, z=7):
    if stable:
        ax.add_patch(Circle(xy, r * 1.38, fc=TEAL_LT, ec="none", alpha=0.85, zorder=z - 1))
        ax.add_patch(Circle(xy, r, fc=TEAL, ec=WHITE, lw=0.6, zorder=z))
        # Subtle specular highlight for organic bead feel
        ax.add_patch(Circle((xy[0] - r * 0.28, xy[1] + r * 0.28), r * 0.24,
                            fc=WHITE, ec="none", alpha=0.55, zorder=z + 1))
    else:
        ax.add_patch(Circle(xy, r * 1.42, fc=CORAL_LT, ec="none", alpha=0.9, zorder=z - 1))
        ax.add_patch(Circle(xy, r, fc=WHITE, ec=CORAL, lw=1.05, zorder=z))


def draw_panel_header(ax, h, letter, title):
    ax.text(0.6, h - 1.2, letter, fontsize=9.2, fontweight="bold", color=INK, ha="left", va="top")
    ax.text(5.2, h - 1.8, title, fontsize=6.4, fontweight="bold", color=INK, ha="left", va="top")


def draw_checkmark(ax, cx, cy, size=1.4, color=TEAL, lw=1.1, z=8):
    """Draw a crisp vector checkmark (zero font-glyph dependency)."""
    xs = [cx - 0.55 * size, cx - 0.12 * size, cx + 0.62 * size]
    ys = [cy + 0.02 * size, cy - 0.42 * size, cy + 0.48 * size]
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=z)


def draw_cross(ax, cx, cy, size=1.2, color=CORAL, lw=1.0, z=8):
    """Draw a crisp vector X mark."""
    d = 0.5 * size
    ax.plot([cx - d, cx + d], [cy - d, cy + d], color=color, lw=lw, solid_capstyle="round", zorder=z)
    ax.plot([cx - d, cx + d], [cy + d, cy - d], color=color, lw=lw, solid_capstyle="round", zorder=z)


# ---------------------------------------------------------------------------
# Panel (a): Motivation (Waddington Landscape) & Why Existing Solvers Fail
# ---------------------------------------------------------------------------
def draw_panel_a(fig, x0, y0, w, h):
    ax = mm_ax(fig, x0, y0, w, h)
    draw_panel_header(ax, h, "a", "Why cell fates need all fixed points")

    # ---- Top: Iconic Waddington Double-Well Landscape ----
    ax.text(29.0, 85.4, "Cell-fate energy landscape", fontsize=5.15, fontweight="bold", color=INK, ha="center", va="bottom")

    # Smooth asymmetric double-well energy curve spanning x = 4..54, y = 53..80
    xs = np.linspace(-1.45, 1.45, 220)
    V = 0.42 * (xs ** 4 - 2.05 * xs ** 2) + 0.05 * xs + 0.65
    px = 29.0 + xs * 16.8
    py = 54.5 + V * 17.0

    # Soft layered topographical valley shading (pure vector, ultra-clean)
    base_y = 51.0
    for k, (al, shift) in enumerate([(0.30, 0.0), (0.28, 3.0), (0.25, 6.2)]):
        py_s = np.maximum(base_y, py - shift)
        ax.fill_between(px, base_y, py_s, color=TEAL_LT, alpha=al, lw=0, zorder=1 + k * 0.1)
    # Subtle smooth contour echoes below the ridge
    for shift in (3.2, 6.5):
        py_e = py - shift
        mask = py_e > base_y + 0.5
        ax.plot(px[mask], py_e[mask], color=TEAL_MD, lw=0.4, alpha=0.35, zorder=2)

    # Main smooth potential curve
    ax.plot(px, py, color=TEAL, lw=1.65, solid_capstyle="round", zorder=4)

    # Exact minima & saddle along curve
    i_left = int(np.argmin(V[:110]))
    i_right = 110 + int(np.argmin(V[110:]))
    i_sad = i_left + int(np.argmax(V[i_left:i_right]))

    p_l = (px[i_left], py[i_left] + 1.45)
    p_s = (px[i_sad], py[i_sad] + 1.6)
    p_r = (px[i_right], py[i_right] + 1.45)

    # Delicate dotted fate-switching path arching gently across the saddle
    t_arc = np.linspace(0.08, 0.92, 60)
    ax_c = (1 - t_arc) ** 2 * (p_l[0] + 1.0) + 2 * (1 - t_arc) * t_arc * p_s[0] + t_arc ** 2 * (p_r[0] - 1.0)
    ay_c = (1 - t_arc) ** 2 * (p_l[1] + 2.4) + 2 * (1 - t_arc) * t_arc * (p_s[1] + 7.0) + t_arc ** 2 * (p_r[1] + 2.4)
    ax.plot(ax_c, ay_c, color=CORAL_MD, lw=0.85, ls="--", zorder=3)
    ax.add_patch(FancyArrowPatch(
        (ax_c[-4], ay_c[-4]), (ax_c[-1], ay_c[-1]),
        arrowstyle="-|>,head_length=2.2,head_width=1.3", color=CORAL_MD, lw=0.85, zorder=4,
    ))

    cell_dot(ax, p_l, stable=True, r=1.8, z=7)
    cell_dot(ax, p_s, stable=False, r=1.75, z=7)
    cell_dot(ax, p_r, stable=True, r=1.8, z=7)

    # Minimal clean labels on the landscape
    ax.text(p_l[0], p_l[1] - 4.5, "Fate A", fontsize=5.1, fontweight="bold", color=TEAL, ha="center", va="top")
    ax.text(p_r[0], p_r[1] - 4.5, "Fate B", fontsize=5.1, fontweight="bold", color=TEAL, ha="center", va="top")
    ax.text(p_s[0], p_s[1] + 4.4, "Transition saddle", fontsize=4.9, fontweight="bold", color=CORAL, ha="center", va="bottom")

    # Minimal 2-item legend bar directly beneath landscape
    cell_dot(ax, (12.5, 45.2), stable=True, r=1.1, z=7)
    ax.text(14.8, 45.2, "Stable attractor", fontsize=4.65, color=SLATE, va="center", ha="left")
    cell_dot(ax, (34.8, 45.2), stable=False, r=1.1, z=7)
    ax.text(37.1, 45.2, "Unstable saddle", fontsize=4.65, color=SLATE, va="center", ha="left")

    # Subtle separator hairline
    ax.plot([2.5, w - 2.5], [40.2, 40.2], color=DIVIDER, lw=0.65, zorder=1)
    ax.text(2.5, 37.8, "Existing solvers break down", fontsize=5.15, fontweight="bold", color=SLATE, ha="left", va="top")

    # ---- Bottom: 3 Iconic Mini-Visuals of Existing Solver Bottlenecks ----
    row_ys = [28.4, 17.6, 6.8]

    # 1. ODE Integration: trajectories roll into valleys, miss saddle
    y1 = row_ys[0]
    xm = np.linspace(-1.25, 1.25, 80)
    ym_c = y1 - 1.2 + 1.8 * (xm ** 4 - 1.8 * xm ** 2) + 2.3
    px1 = 11.2 + xm * 6.2
    ax.plot(px1, ym_c, color=SILVER, lw=1.0, zorder=2)
    # Two balls rolling away from ridge into valleys
    ax.add_patch(FancyArrowPatch((9.8, y1 + 2.2), (6.5, y1 - 0.1), connectionstyle="arc3,rad=0.22",
                                 arrowstyle="-|>,head_length=1.8,head_width=1.1", color=SLATE, lw=0.75, zorder=4))
    ax.add_patch(FancyArrowPatch((12.6, y1 + 2.2), (15.9, y1 - 0.1), connectionstyle="arc3,rad=-0.22",
                                 arrowstyle="-|>,head_length=1.8,head_width=1.1", color=SLATE, lw=0.75, zorder=4))
    ax.add_patch(Circle((5.7, y1 - 0.6), 0.9, fc=TEAL, ec=WHITE, lw=0.4, zorder=5))
    ax.add_patch(Circle((16.7, y1 - 0.6), 0.9, fc=TEAL, ec=WHITE, lw=0.4, zorder=5))
    draw_cross(ax, 11.2, y1 + 2.7, size=1.8, color=CORAL, lw=1.05, z=6)
    ax.text(22.2, y1 + 1.6, "ODE integration", fontsize=5.2, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(22.2, y1 - 1.5, "Misses unstable saddles", fontsize=4.7, color=CORAL, ha="left", va="center")

    # 2. Exact Algebra / Homotopy: exponential explosion curve
    y2 = row_ys[1]
    ax.plot([4.2, 18.2], [y2 - 2.6, y2 - 2.6], color=SILVER, lw=0.6, zorder=1)
    ax.plot([4.2, 4.2], [y2 - 2.6, y2 + 3.6], color=SILVER, lw=0.6, zorder=1)
    xe = np.linspace(0, 1, 50)
    ye = y2 - 2.4 + 0.25 * (np.exp(3.2 * xe) - 1.0)
    ax.plot(4.6 + xe * 12.2, ye, color=CORAL, lw=1.25, zorder=3)
    ax.plot([4.2, 18.0], [y2 + 2.9, y2 + 2.9], color=MUTED, lw=0.55, ls=":", zorder=2)
    ax.text(15.2, y2 + 3.4, "intractable", fontsize=3.7, color=CORAL, ha="right", va="bottom", style="italic")
    ax.text(22.2, y2 + 1.6, "Exact polynomial solvers", fontsize=5.2, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(22.2, y2 - 1.5, "Exponential blow-up with size", fontsize=4.7, color=CORAL, ha="left", va="center")

    # 3. Monolithic GNN: fixed training frame overflowing on a larger graph
    y3 = row_ys[2]
    rbox(ax, 8.2, y3 + 0.3, 6.8, 5.6, fc=MIST, ec=SILVER, lw=0.65, r=1.0, ls="--", z=1)
    # Small 3-node graph inside frame
    sm_pts = [(6.6, y3 - 1.0), (9.8, y3 - 1.0), (8.2, y3 + 1.7)]
    for p, q in ((0, 1), (1, 2), (2, 0)):
        ax.plot([sm_pts[p][0], sm_pts[q][0]], [sm_pts[p][1], sm_pts[q][1]], color=SLATE, lw=0.55, zorder=2)
    for pt in sm_pts:
        ax.add_patch(Circle(pt, 0.75, fc=SLATE, ec=WHITE, lw=0.35, zorder=3))
    # Tiny arrow to overflowing larger graph
    ax.plot([12.2, 13.7], [y3 + 0.3, y3 + 0.3], color=MUTED, lw=0.65, zorder=2)
    rbox(ax, 16.5, y3 + 0.3, 4.4, 4.4, fc=CORAL_LT, ec=CORAL_MD, lw=0.6, r=0.8, ls=":", z=1)
    lg_pts = [(15.2, y3 - 1.6), (17.8, y3 - 1.6), (18.8, y3 + 0.5), (17.5, y3 + 2.6), (14.9, y3 + 2.2), (16.5, y3 + 0.3)]
    for p, q in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (5, 0), (5, 2), (5, 3)):
        ax.plot([lg_pts[p][0], lg_pts[q][0]], [lg_pts[p][1], lg_pts[q][1]], color=CORAL_MD, lw=0.45, zorder=2)
    for pt in lg_pts:
        ax.add_patch(Circle(pt, 0.55, fc=CORAL, ec=WHITE, lw=0.3, zorder=3))
    ax.text(22.2, y3 + 1.6, "Monolithic GNNs", fontsize=5.2, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(22.2, y3 - 1.5, "Fail beyond training size", fontsize=4.7, color=CORAL, ha="left", va="center")


# ---------------------------------------------------------------------------
# Panel (b): Mathematical Insight — Exact SCC Factorization & Forcing Invariance
# ---------------------------------------------------------------------------
def draw_panel_b(fig, x0, y0, w, h):
    ax = mm_ax(fig, x0, y0, w, h)
    draw_panel_header(ax, h, "b", "Exact modular factorization")

    # ---- Top Half: Large GRN -> Condensation DAG of Feedback Modules ----
    # Left: Organic multi-module regulatory network (two coupled feedback modules)
    # Soft background enclosures showing hidden modular structure
    rbox(ax, 15.2, 74.6, 22.8, 15.8, fc=TEAL_PALE, ec=TEAL_MD, lw=0.65, r=4.0, ls="--", z=1)
    rbox(ax, 15.2, 52.8, 24.4, 16.4, fc=TEAL_PALE, ec=TEAL_MD, lw=0.65, r=4.0, ls="--", z=1)

    # Module 1 (3-gene feedback core)
    m1 = [(9.0, 76.0), (15.2, 70.0), (21.4, 76.2)]
    reg_arrow(ax, m1[0], m1[1], True, TEAL, 0.85, rad=0.18, shrink=5.6)
    reg_arrow(ax, m1[1], m1[2], True, TEAL, 0.85, rad=0.18, shrink=5.6)
    reg_arrow(ax, m1[2], m1[0], False, TEAL, 0.85, rad=0.18, shrink=5.6)
    for pt in m1:
        ax.add_patch(Circle(pt, 1.85, fc=WHITE, ec=TEAL, lw=0.95, zorder=5))

    # Module 2 (4-gene feedback core)
    m2 = [(8.4, 56.2), (21.6, 56.2), (11.8, 48.0), (18.6, 48.0)]
    reg_arrow(ax, m2[0], m2[1], False, TEAL, 0.85, rad=0.18, shrink=5.6)
    reg_arrow(ax, m2[1], m2[0], False, TEAL, 0.85, rad=0.18, shrink=5.6)
    reg_arrow(ax, m2[0], m2[2], True, TEAL, 0.8, rad=0.16, shrink=5.6)
    reg_arrow(ax, m2[2], m2[3], True, TEAL, 0.8, rad=0.14, shrink=5.6)
    reg_arrow(ax, m2[3], m2[1], True, TEAL, 0.8, rad=0.16, shrink=5.6)
    for pt in m2:
        ax.add_patch(Circle(pt, 1.85, fc=WHITE, ec=TEAL, lw=0.95, zorder=5))

    # Strictly one-way cross-SCC edges (coral)
    reg_arrow(ax, m1[1], m2[0], True, CORAL, 1.05, rad=0.16, shrink=5.8, z=6)
    reg_arrow(ax, m1[2], m2[1], False, CORAL, 1.05, rad=-0.08, shrink=5.8, z=6)

    ax.text(15.2, 85.4, "Any large GRN", fontsize=5.15, fontweight="bold", color=INK, ha="center", va="bottom")
    ax.text(5.2, 80.7, "SCC 1", fontsize=4.2, fontweight="bold", color=TEAL, ha="left", va="center")
    ax.text(5.0, 46.6, "SCC 2", fontsize=4.2, fontweight="bold", color=TEAL, ha="left", va="center")

    # Single clean horizontal transition arrow: Tarjan condensation
    clean_arrow(ax, (29.2, 64.0), (38.0, 64.0), color=SLATE, lw=1.05)
    ax.text(33.6, 66.2, "Tarjan\ncondensation", fontsize=4.25, color=SLATE, ha="center", va="bottom", linespacing=1.15)

    # Right: Ultra-clean Condensation DAG (4 super-nodes, acyclic, crisp arrowheads at rims)
    dag_pts = [(48.8, 76.2), (43.2, 61.5), (54.4, 61.5), (48.8, 49.0)]
    for p, q in ((0, 1), (0, 2), (1, 3), (2, 3)):
        clean_arrow(ax, dag_pts[p], dag_pts[q], color=CORAL_MD, lw=0.95, shrinkA=9.8, shrinkB=9.8, z=3)
    for i, (dx, dy) in enumerate(dag_pts):
        ax.add_patch(Circle((dx, dy), 3.2, fc=TEAL_LT, ec=TEAL, lw=0.95, zorder=5))
        ax.text(dx, dy, f"$M_{i+1}$", fontsize=4.8, fontweight="bold", color=TEAL, ha="center", va="center", zorder=6)
    ax.text(48.8, 85.4, "Acyclic DAG of modules", fontsize=5.15, fontweight="bold", color=INK, ha="center", va="bottom")
    ax.text(48.8, 43.2, "All feedback stays inside SCCs", fontsize=4.4, color=SLATE, ha="center", va="top", style="italic")

    # Subtle horizontal hairline dividing top (topology) & bottom (forcing invariance)
    ax.plot([2.5, w - 2.5], [38.2, 38.2], color=DIVIDER, lw=0.65, zorder=1)

    # ---- Bottom Half: Visual Forcing Invariance (Upstream state -> scalar P' = P u -> same module family) ----
    ax.text(w / 2.0, 35.8, "Key insight: exact forcing invariance", fontsize=5.35, fontweight="bold", color=INK, ha="center", va="top")

    # Left: Upstream equilibria (branch choice)
    ax.text(10.8, 29.6, "Upstream state", fontsize=4.6, fontweight="bold", color=SLATE, ha="center", va="bottom")
    # Three tiny equilibrium nodes representing a chosen upstream branch
    up_ys = [24.6, 18.8, 13.0]
    cell_dot(ax, (10.8, up_ys[0]), stable=True, r=1.5, z=6)
    cell_dot(ax, (10.8, up_ys[1]), stable=False, r=1.45, z=6)
    cell_dot(ax, (10.8, up_ys[2]), stable=True, r=1.5, z=6)
    # Soft selection highlight around top upstream state
    ax.add_patch(Circle((10.8, up_ys[0]), 2.7, fc="none", ec=CORAL, lw=0.8, ls="--", zorder=7))
    ax.text(10.8, 8.2, "fixed along\nbranch", fontsize=4.1, color=MUTED, ha="center", va="top", linespacing=1.15)

    # Center: Single crisp coral forcing arrow with P' = P u
    ax.add_patch(FancyArrowPatch(
        (14.6, 24.6), (34.4, 24.6),
        arrowstyle="-|>,head_length=3.0,head_width=1.8", color=CORAL, lw=1.25, zorder=5,
    ))
    rbox(ax, 24.5, 24.6, 13.8, 6.2, fc=CORAL_LT, ec=CORAL_MD, lw=0.7, r=1.8, z=6)
    ax.text(24.5, 24.6, r"$P_i' = P_i\,u_i$", fontsize=5.6, fontweight="bold", color=CORAL, ha="center", va="center", zorder=7)
    ax.text(24.5, 16.8, "Cross-SCC edges\ncollapse into scalar\nproduction rescaling",
            fontsize=4.25, color=SLATE, ha="center", va="center", linespacing=1.2)

    # Right: Forced downstream module (identical autonomous form!)
    rbox(ax, 47.4, 19.2, 21.8, 17.6, fc=TEAL_PALE, ec=TEAL, lw=0.95, r=3.5, z=2)
    fm = [(41.8, 22.8), (53.0, 22.8), (44.4, 14.8), (50.4, 14.8)]
    # Glowing coral forcing rings around the two entry nodes
    for fp in (fm[0], fm[1]):
        ax.add_patch(Circle(fp, 2.75, fc=CORAL_LT, ec=CORAL, lw=0.75, ls="--", zorder=3))
    reg_arrow(ax, fm[0], fm[1], False, TEAL, 0.85, rad=0.18, shrink=5.3)
    reg_arrow(ax, fm[1], fm[0], False, TEAL, 0.85, rad=0.18, shrink=5.3)
    reg_arrow(ax, fm[0], fm[2], True, TEAL, 0.8, rad=0.16, shrink=5.3)
    reg_arrow(ax, fm[2], fm[3], True, TEAL, 0.8, rad=0.14, shrink=5.3)
    reg_arrow(ax, fm[3], fm[1], True, TEAL, 0.8, rad=0.16, shrink=5.3)
    for pt in fm:
        ax.add_patch(Circle(pt, 1.75, fc=WHITE, ec=TEAL, lw=0.9, zorder=5))
    ax.text(47.4, 29.6, "Autonomous module", fontsize=4.6, fontweight="bold", color=TEAL, ha="center", va="bottom")
    ax.text(47.4, 8.2, "Same ODE family at every\ndepth — no adapters needed",
            fontsize=4.25, fontweight="bold", color=TEAL, ha="center", va="top", linespacing=1.2)


# ---------------------------------------------------------------------------
# Panel (c): One Neural Operator + Physics Certification -> Complete Landscape
# ---------------------------------------------------------------------------
def draw_panel_c(fig, x0, y0, w, h):
    ax = mm_ax(fig, x0, y0, w, h)
    draw_panel_header(ax, h, "c", "One neural solver + physics verification")

    # ---- Top Left: Sleek Minimal Shared Neural Operator Icon ----
    ax.text(9.6, 85.4, "Shared SCCNet", fontsize=5.1, fontweight="bold", color=INK, ha="center", va="bottom")
    # Three sleek layered translucent isometric neural slabs (minimalist icon, zero clutter)
    for k in range(3):
        dx = 4.4 + k * 2.0
        dy = 61.5 + k * 1.4
        fc = [TEAL_LT, "#C9E8DF", TEAL][k]
        ec = [TEAL_MD, TEAL, TEAL][k]
        rbox(ax, dx + 3.0, dy + 8.5, 6.8, 16.6, fc=fc, ec=ec, lw=0.75, r=1.5, z=2 + k)
    # Crisp minimal internal nodes on front slab
    front_x = 11.4
    for ny in (66.5, 70.5, 74.5, 78.5):
        ax.add_patch(Circle((front_x, ny), 0.72, fc=WHITE, ec="none", alpha=0.92, zorder=6))
    ax.text(9.6, 57.5, "Predicts candidate\nbasins for any SCC", fontsize=4.3, color=SLATE, ha="center", va="top", linespacing=1.2)

    # Single graceful arrow from neural operator to phase portrait (clear of Gene x_2 label)
    clean_arrow(ax, (16.2, 71.5), (21.6, 71.5), color=SLATE, lw=1.0)

    # ---- Top Right: Minimalist Real 2D Phase Portrait (Proposals -> Log-Newton -> Brouwer) ----
    ax.text(41.8, 85.4, "Log-Newton & Brouwer check", fontsize=5.1, fontweight="bold", color=INK, ha="center", va="bottom")

    ax_ph = mm_ax(fig, x0 + 27.2, y0 + 57.2, 29.4, 25.8, frame=True)
    for sp in ("top", "right"):
        ax_ph.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_ph.spines[sp].set_color(SILVER)
        ax_ph.spines[sp].set_linewidth(0.6)

    # Real symmetric toggle-switch nullclines in log10 space
    P_t, K_t, T_t, n_t, F_t = 2.0, 1.0, 0.8, 4.0, 0.02

    def hill_rep(z):
        r = (z / T_t) ** n_t
        return (1.0 + F_t * r) / (1.0 + r)

    # Very faint soft flow field
    gx = np.linspace(-1.55, 0.42, 11)
    GY1, GY2 = np.meshgrid(gx, gx)
    X1, X2 = 10.0 ** GY1, 10.0 ** GY2
    U1 = (P_t * hill_rep(X2) - K_t * X1) / (X1 * np.log(10.0))
    U2 = (P_t * hill_rep(X1) - K_t * X2) / (X2 * np.log(10.0))
    mag = np.hypot(U1, U2) + 1e-9
    ax_ph.quiver(GY1, GY2, U1 / mag, U2 / mag, color="#DCE3EB", scale=15, width=0.006, headwidth=3.2, zorder=1)

    z_line = np.linspace(-1.58, 0.46, 240)
    nc = np.log10((P_t / K_t) * hill_rep(10.0 ** z_line))
    ax_ph.plot(nc, z_line, color=TEAL_MD, lw=1.05, alpha=0.9, zorder=2)
    ax_ph.plot(z_line, nc, color=SLATE, lw=0.95, ls="--", alpha=0.65, zorder=2)

    # Exact fixed points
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
        ax_ph.scatter([sx], [sy], s=18, facecolor=MIST, edgecolor=SLATE, lw=0.75, zorder=4)
        ax_ph.annotate("", xy=(ex, ey), xytext=(sx, sy),
                       arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.14",
                                       color=TEAL, lw=1.05, connectionstyle="arc3,rad=0.18",
                                       shrinkA=2.8, shrinkB=3.8), zorder=5)
        if is_st:
            ax_ph.scatter([ex], [ey], s=38, color=TEAL, edgecolor=WHITE, lw=0.65, zorder=6)
        else:
            ax_ph.scatter([ex], [ey], s=36, facecolor=WHITE, edgecolor=CORAL, lw=1.2, zorder=6)

    # Minimal clean topological indices (+1, -1, +1)
    ax_ph.text(eqs[0][0] - 0.08, eqs[0][1] - 0.16, "+1", fontsize=4.6, fontweight="bold", color=TEAL, ha="right", va="top")
    ax_ph.text(eqs[1][0] + 0.14, eqs[1][1] + 0.14, "−1", fontsize=4.6, fontweight="bold", color=CORAL, ha="left", va="bottom")
    ax_ph.text(eqs[2][0] + 0.16, eqs[2][1] + 0.10, "+1", fontsize=4.6, fontweight="bold", color=TEAL, ha="left", va="bottom")

    ax_ph.set_xlim(-1.68, 0.56)
    ax_ph.set_ylim(-1.68, 0.56)
    ax_ph.set_xticks([])
    ax_ph.set_yticks([])
    ax_ph.set_xlabel(r"Gene $x_1$", fontsize=4.4, color=SLATE, labelpad=1.5)
    ax_ph.set_ylabel(r"Gene $x_2$", fontsize=4.4, color=SLATE, labelpad=1.5)

    # Crisp minimal Brouwer certification pill right below the phase portrait
    rbox(ax, 41.2, 49.4, 31.4, 5.2, fc=TEAL_LT, ec=TEAL_MD, lw=0.6, r=2.0, z=3)
    draw_checkmark(ax, 28.4, 49.4, size=1.8, color=TEAL, lw=1.25, z=5)
    ax.text(30.8, 49.4, "Brouwer: (+1) + (−1) + (+1) = +1", fontsize=4.35, fontweight="bold", color=TEAL, va="center", ha="left", zorder=5)

    # Subtle horizontal separator hairline
    ax.plot([2.5, w - 2.5], [42.6, 42.6], color=DIVIDER, lw=0.65, zorder=1)

    # ---- Bottom Half: Compositional Assembly -> Complete Global Cell-Fate Map ----
    ax.text(w / 2.0, 40.2, "Global assembly recovers the full landscape", fontsize=5.3, fontweight="bold", color=INK, ha="center", va="top")

    # Left: Minimal equilibrium branching tree
    r_pt = (12.8, 30.8)
    lvl1 = [(6.2, 21.8), (12.8, 21.8), (19.4, 21.8)]
    lvl2 = [(4.2, 12.6), (8.2, 12.6), (12.8, 12.6), (17.4, 12.6), (21.4, 12.6)]
    for p in lvl1:
        ax.plot([r_pt[0], p[0]], [r_pt[1], p[1]], color=SILVER, lw=0.95, zorder=2)
    for p, q in ((lvl1[0], lvl2[0]), (lvl1[0], lvl2[1]), (lvl1[1], lvl2[2]),
                 (lvl1[2], lvl2[3]), (lvl1[2], lvl2[4])):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=TEAL_MD, lw=0.95, zorder=2)
    ax.add_patch(Circle(r_pt, 1.65, fc=MIST, ec=SLATE, lw=0.8, zorder=4))
    cell_dot(ax, lvl1[0], True, 1.15, z=5)
    cell_dot(ax, lvl1[1], False, 1.15, z=5)
    cell_dot(ax, lvl1[2], True, 1.15, z=5)
    for idx_l, is_s in enumerate((True, False, True, False, True)):
        cell_dot(ax, lvl2[idx_l], is_s, 1.15, z=5)
    ax.text(12.8, 7.6, "Branch-by-branch\nassembly", fontsize=4.35, color=SLATE, ha="center", va="top", linespacing=1.2)

    # Clean arrow from assembly tree to complete global landscape
    clean_arrow(ax, (23.4, 21.8), (28.6, 21.8), color=SLATE, lw=1.0)

    # Right: Complete Multi-Attractor + Saddle Global Landscape (mirrors Panel a, closing the visual story!)
    xg = np.linspace(-2.05, 2.05, 240)
    # Smooth symmetric 3-valley potential with 2 internal saddles
    Vg = 0.085 * xg ** 6 - 0.56 * xg ** 4 + 0.88 * xg ** 2 + 0.015 * xg
    Vg = (Vg - Vg.min()) / (Vg.max() - Vg.min())
    pgx = 43.2 + xg * 6.4
    pgy = 13.8 + Vg * 12.6

    base_g = 11.4
    for k, (al, sh) in enumerate([(0.32, 0.0), (0.28, 2.0)]):
        ax.fill_between(pgx, base_g, np.maximum(base_g, pgy - sh), color=TEAL_LT, alpha=al, lw=0, zorder=1 + k * 0.1)
    ax.plot(pgx, pgy, color=TEAL, lw=1.55, solid_capstyle="round", zorder=4)

    # Locate the 3 minima and 2 saddles on the global curve
    dV = np.diff(Vg)
    mins = np.where((dV[:-1] < 0) & (dV[1:] >= 0))[0] + 1
    maxs = np.where((dV[:-1] > 0) & (dV[1:] <= 0))[0] + 1
    for im in mins:
        cell_dot(ax, (pgx[im], pgy[im] + 1.2), stable=True, r=1.22, z=7)
    for ix in maxs:
        cell_dot(ax, (pgx[ix], pgy[ix] + 1.2), stable=False, r=1.18, z=7)

    # Small parity-checked badge cleanly above the global landscape with generous air
    draw_checkmark(ax, 32.0, 33.4, size=1.6, color=TEAL, lw=1.2, z=7)
    ax.text(34.2, 33.4, "Parity-checked & exact stability", fontsize=4.25, fontweight="bold", color=TEAL, va="center", ha="left")
    ax.text(43.2, 7.6, "Complete cell-fate map\n(all attractors & saddles)", fontsize=4.35, fontweight="bold",
            color=INK, ha="center", va="top", linespacing=1.2)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    set_style()
    fig = plt.figure(figsize=(FW * MM, FH * MM), facecolor=WHITE)

    # Full-canvas overlay purely for two whisper-thin vertical panel dividers
    ax_bg = mm_ax(fig, 0, 0, FW, FH)
    ax_bg.plot([60.2, 60.2], [4.0, FH - 4.0], color=DIVIDER, lw=0.75, zorder=0)
    ax_bg.plot([123.6, 123.6], [4.0, FH - 4.0], color=DIVIDER, lw=0.75, zorder=0)

    # Three open, airy panels spanning the full 183 mm width
    draw_panel_a(fig, 1.0, 2.0, 58.2, FH - 4.0)
    draw_panel_b(fig, 61.4, 2.0, 61.0, FH - 4.0)
    draw_panel_c(fig, 124.8, 2.0, 57.2, FH - 4.0)

    base = OUT_DIR / "fig1_method_schematic"
    for ext in ("pdf", "png"):
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(f"{base}.{ext}", bbox_inches="tight", pad_inches=0.04, facecolor=WHITE, **kw)
    plt.close(fig)
    print(f"wrote {base}.pdf and .png", flush=True)


if __name__ == "__main__":
    main()
