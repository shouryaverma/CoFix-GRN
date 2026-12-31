"""Generate camera-ready Fig. 1 (overview) and Fig. 2 (SCCNet architecture).

Writes vector PDF, SVG, and 600 DPI PNG files into figures/ in the working directory:
  - regulatory_network_figure.{pdf,png,svg}
  - sccnet_architecture_figure.{pdf,png,svg}

All coordinates are in pixels of the 2576 x 1438 reference canvas (origin top-left).
"""

from itertools import combinations
from pathlib import Path
from urllib.request import Request, urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
try:
    from IPython.display import Image, display
except ImportError:
    Image = display = None
from matplotlib import font_manager
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle
from matplotlib.textpath import TextPath

DPI = 600
WIDTH, HEIGHT = 2576, 1438
PT = 0.36  # points per reference pixel

HERE = Path.cwd()
FIG_DIR = HERE / "figures"
FONT_DIR = HERE / ".fonts_cache"

NAVY = "#1E293B"
RED = "#F0506E"
TEXT = "#0F172A"
SLATE = "#64748B"
FRAME = "#94A3B8"
MUTED = "#7C8BA5"
STREAM = "#C3CDDB"
PANEL_LIGHT, PANEL_DARK = "#FAFBFD", "#EEF2F7"
SLOT, SLOT_EDGE = "#B9A2FB", "#7C3AED"

# (top / inner colour, bottom / outer colour, edge colour)
LEARNED = ("#F6F2FF", "#EAE2FF", "#8B5CF6")
EXACT = ("#E9FBF9", "#D2F5F1", "#14A89D")
MODULE = ("#F6FDFC", "#EAF9F7", "#14A89D")
TEAL_NODE = ("#C9F2EE", "#9DE3DC", "#14A89D")
VIOLET_NODE = ("#E6DDFF", "#CDBDFD", "#8B5CF6")
AMBER_NODE = ("#FEE9B8", "#FCD57E", "#E08E0B")
GREY_NODE = ("#FFFFFF", "#E8EDF4", NAVY)


# ---------------------------------------------------------------- typography

def setup_font():
    """Register Google Sans if downloadable/cached, else fall back to Noto/Liberation Sans."""
    family = "Google Sans"
    base = "https://cdn.jsdelivr.net/fontsource/fonts/google-sans@5.3.5/"
    FONT_DIR.mkdir(exist_ok=True)
    ok = True
    for weight in (400, 700):
        for style in ("normal", "italic"):
            name = f"latin-{weight}-{style}.ttf"
            target = FONT_DIR / f"google-sans-{name}"
            if not target.exists():
                try:
                    req = Request(base + name, headers={"User-Agent": "Mozilla/5.0"})
                    with urlopen(req, timeout=15) as resp:
                        target.write_bytes(resp.read())
                except Exception:
                    ok = False
                    break
            if target.exists():
                font_manager.fontManager.ttflist.append(font_manager.FontEntry(
                    fname=str(target), name=family, style=style, variant="normal",
                    weight=weight, stretch="normal", size="scalable"))
        if not ok:
            break
    if not ok:
        avail = {f.name for f in font_manager.fontManager.ttflist}
        family = "Noto Sans" if "Noto Sans" in avail else "Liberation Sans"

    plt.rcParams.update({
        "font.family": family,
        "mathtext.fontset": "custom",
        "mathtext.rm": family,
        "mathtext.it": f"{family}:italic",
        "mathtext.bf": f"{family}:bold",
        "mathtext.sf": family,
        "mathtext.tt": family,
        "mathtext.cal": family,
        "mathtext.fallback": "stixsans",
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
    })
    return family


FAMILY = setup_font()


def width_scale(sample, weight, nominal_px, target_px):
    prop = FontProperties(family=FAMILY, weight=weight)
    unit = TextPath((0, 0), sample, size=100, prop=prop).get_extents().width / 100
    return target_px / (unit * nominal_px)


# ------------------------------------------------------------------ geometry

def bezier(p0, p1, p2, p3, n=120):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = (np.asarray(p, float) for p in (p0, p1, p2, p3))
    return ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1
            + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3)


def quad_bezier(p0, p1, p2, n=80):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = (np.asarray(p, float) for p in (p0, p1, p2))
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def spline(points, n=40):
    p = np.asarray(points, float)
    if len(p) == 2:
        return p
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    pieces = []
    for a, b, c, d in zip(p[:-3], p[1:-2], p[2:-1], p[3:]):
        t0 = 0.0
        t1 = t0 + np.linalg.norm(b - a) ** 0.5
        t2 = t1 + np.linalg.norm(c - b) ** 0.5
        t3 = t2 + np.linalg.norm(d - c) ** 0.5
        t = np.linspace(t1, t2, n)[:, None]
        a1 = (t1 - t) / (t1 - t0) * a + (t - t0) / (t1 - t0) * b
        a2 = (t2 - t) / (t2 - t1) * b + (t - t1) / (t2 - t1) * c
        a3 = (t3 - t) / (t3 - t2) * c + (t - t2) / (t3 - t2) * d
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        pieces.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.vstack([pieces[0]] + [q[1:] for q in pieces[1:]])


def round_corners(points, radius, n=16):
    p = np.asarray(points, float)
    out = [p[:1]]
    t = np.linspace(0, 1, n)[:, None]
    for prev, corner, nxt in zip(p[:-2], p[1:-1], p[2:]):
        start = corner + radius * (prev - corner) / np.linalg.norm(prev - corner)
        end = corner + radius * (nxt - corner) / np.linalg.norm(nxt - corner)
        out.append((1 - t) ** 2 * start + 2 * (1 - t) * t * corner + t ** 2 * end)
    out.append(p[-1:])
    return np.vstack(out)


def rounded_hull(centers, radius, n=40):
    c = np.asarray(centers, float)
    edges = np.roll(c, -1, axis=0) - c
    normals = np.arctan2(-edges[:, 0], edges[:, 1])
    outline = []
    for i, center in enumerate(c):
        start = normals[i - 1]
        sweep = (normals[i] - start) % (2 * np.pi)
        a = np.linspace(start, start + sweep, n)
        outline.append(center + radius * np.column_stack([np.cos(a), np.sin(a)]))
    return np.vstack(outline)


def arc_length(points):
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def point_at(points, s, distance):
    return np.array([np.interp(distance, s, points[:, 0]),
                     np.interp(distance, s, points[:, 1])])


def bowed_edge(p0, p1, r0, r1, offset):
    """Curved edge between circles at p0 (radius r0) and p1 (radius r1), bowed sideways by offset."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = np.linalg.norm(d)
    u = d / L
    n = np.array([-u[1], u[0]])
    mid = 0.5 * (p0 + p1) + offset * n
    # Trim curve to circle rims
    q = quad_bezier(p0, mid, p1, n=120)
    dist0 = np.linalg.norm(q - p0, axis=1)
    dist1 = np.linalg.norm(q - p1, axis=1)
    i0 = int(np.searchsorted(dist0, r0 + 3.0))
    i1 = len(q) - 1 - int(np.searchsorted(dist1[::-1], r1 + 4.0))
    return q[i0:max(i0 + 2, i1 + 1)]


# -------------------------------------------------------------------- canvas

class Canvas:
    def __init__(self, font_scale):
        self.font_scale = font_scale
        self.fig = plt.figure(figsize=(WIDTH * PT / 72, HEIGHT * PT / 72),
                              dpi=DPI, facecolor="white")
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, WIDTH)
        self.ax.set_ylim(HEIGHT, 0)
        self.ax.autoscale(False)
        self.ax.axis("off")

    def text(self, x, y, s, size=32, weight="normal", color=TEXT,
             ha="center", style="normal"):
        px = size * self.font_scale[weight]
        self.ax.text(x, y + 0.36 * px, s, fontsize=px * PT, color=color,
                     fontweight=weight, fontstyle=style, ha=ha,
                     va="baseline", zorder=20)

    def lines(self, x, y, rows, step=35, **kwargs):
        for i, row in enumerate(rows):
            self.text(x, y + i * step, row, **kwargs)

    def curve(self, points, color=NAVY, lw=3.5, dash=None, zorder=5, cap="butt"):
        p = np.asarray(points, float)
        self.ax.plot(p[:, 0], p[:, 1], color=color, lw=lw * PT,
                     linestyle=(0, dash) if dash else "-",
                     dash_capstyle="butt", solid_capstyle=cap,
                     solid_joinstyle="round", zorder=zorder)

    def head(self, tip, direction, color, length, width, zorder, notched=True):
        d = np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        side = np.array([-d[1], d[0]]) * width / 2
        tip = np.asarray(tip, float)
        base = tip - d * length
        if notched:
            notch = tip - d * length * 0.86
            poly = [tip, base + side, notch, base - side]
        else:
            poly = [tip, base + side, base - side]
        self.ax.add_patch(Polygon(poly, closed=True, facecolor=color,
                                  edgecolor="none", zorder=zorder))

    def arrow(self, points, color=NAVY, lw=3.5, length=20, width=18,
              dash=None, zorder=6, notched=True):
        p = np.asarray(points, float)
        s = arc_length(p)
        neck = max(0.0, s[-1] - 0.8 * length)
        shaft = np.vstack([p[s < neck], point_at(p, s, neck)])
        self.curve(shaft, color, lw, dash, zorder)
        self.head(p[-1], p[-1] - point_at(p, s, max(0.0, s[-1] - length)),
                  color, length, width, zorder, notched=notched)

    def connector(self, points, radius=17, lw=3.5, length=20, width=18, notched=False):
        self.arrow(round_corners(points, radius), lw=lw, length=length,
                   width=width, notched=notched)

    def inhibit(self, start, end, bar=24, color=NAVY, lw=3.5):
        start, end = np.asarray(start, float), np.asarray(end, float)
        d = (end - start) / np.linalg.norm(end - start)
        side = np.array([-d[1], d[0]]) * bar / 2
        self.curve([start, end], color, lw)
        self.curve([end - side, end + side], color, lw)

    def stream(self, points, at=0.5):
        p = spline(points)
        self.curve(p, STREAM, 3, zorder=3)
        s = arc_length(p)
        length = 17
        tip = min(at * s[-1] + length / 2, s[-1])
        end = point_at(p, s, tip)
        self.head(end, end - point_at(p, s, tip - length), STREAM, length, 16, 3)

    def shade(self, patch, rgb, extent, zorder):
        left, right, top, bottom = extent
        image = self.ax.imshow(rgb, extent=(left, right, bottom, top),
                               origin="upper", aspect="auto",
                               interpolation="bilinear", zorder=zorder)
        image.set_clip_path(patch)

    def gradient_shape(self, make_patch, extent, palette, lw=3.5, zorder=1):
        top, bottom, edge = palette
        x0, x1, y0, y1 = extent
        fill = make_patch(facecolor=bottom, edgecolor="none", zorder=zorder)
        self.ax.add_patch(fill)
        t = np.linspace(0, 1, 128)[:, None, None]
        rgb = (1 - t) * np.array(to_rgb(top)) + t * np.array(to_rgb(bottom))
        self.shade(fill, np.repeat(rgb, 2, axis=1), (x0, x1, y0, y1), zorder + 0.01)
        self.ax.add_patch(make_patch(facecolor="none", edgecolor=edge,
                                     lw=lw * PT, zorder=zorder + 0.02))

    def grad_box(self, x0, y0, x1, y1, palette, radius=18, lw=3.5, zorder=1):
        def make_patch(**style):
            return FancyBboxPatch(
                (x0, y0), x1 - x0, y1 - y0,
                boxstyle=f"round,pad=0,rounding_size={radius}", **style)
        self.gradient_shape(make_patch, (x0, x1, y0, y1), palette, lw, zorder)

    def shape(self, points, palette, lw=3.5, zorder=1):
        p = np.asarray(points, float)
        def make_patch(**style):
            return Polygon(p, closed=True, joinstyle="round", **style)
        extent = (p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max())
        self.gradient_shape(make_patch, extent, palette, lw, zorder)

    def panel_box(self, x0, y0, x1, y1, radius, edge, lw=4, zorder=1):
        self.grad_box(x0, y0, x1, y1, (PANEL_LIGHT, PANEL_DARK, edge),
                      radius=radius, lw=lw, zorder=zorder)

    def disc(self, x, y, r, palette, lw=4, zorder=10):
        inner, outer, edge = palette
        fill = Circle((x, y), r, facecolor=outer, edgecolor="none", zorder=zorder)
        self.ax.add_patch(fill)
        g = np.linspace(-1, 1, 128)
        gx, gy = np.meshgrid(g, g)
        t = np.clip(np.hypot(gx, gy), 0, 1)[..., None] ** 1.5
        rgb = (1 - t) * np.array(to_rgb(inner)) + t * np.array(to_rgb(outer))
        self.shade(fill, rgb, (x - r, x + r, y - r, y + r), zorder + 0.1)
        self.ax.add_patch(Circle((x, y), r, facecolor="none", edgecolor=edge,
                                 lw=lw * PT, zorder=zorder + 0.2))

    def cell(self, x, y, w, h, face, edge, lw=2.5, zorder=3):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge,
                                    lw=lw * PT, joinstyle="miter", zorder=zorder))

    def node(self, x, y, r, face=SLATE, edge=NAVY, lw=3.5, zorder=10):
        self.ax.add_patch(Circle((x, y), r, facecolor=face, edgecolor=edge,
                                 lw=lw * PT, zorder=zorder))

    def dot(self, x, y, r, zorder=12):
        self.ax.add_patch(Circle((x, y), r, facecolor=NAVY, edgecolor="none", zorder=zorder))

    def ring(self, x, y, r, lw=4, zorder=12):
        self.ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=RED,
                                 lw=lw * PT, zorder=zorder))

    def slot_diamond(self, x, y, half=19.5):
        self.ax.add_patch(Polygon(
            [(x, y - half), (x + half, y), (x, y + half), (x - half, y)],
            closed=True, facecolor=SLOT, edgecolor=SLOT_EDGE, lw=3 * PT, zorder=8))

    def gene(self, x0, y0, x1, y1, loop_right, loop_top, loop_left):
        self.ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                    facecolor="#FAFBFC", edgecolor=NAVY,
                                    lw=4 * PT, joinstyle="miter", zorder=7))
        mid = (y0 + y1) / 2
        path = round_corners([(x1, mid), (loop_right, mid), (loop_right, loop_top),
                              (loop_left, loop_top), (loop_left, y0 - 3)], 17)
        self.arrow(path, lw=4, length=22, width=20)

    def panel_title(self, x, y, letter, title, offset=54):
        self.text(x, y - 2, letter, size=50, weight="bold", color="black", ha="left")
        self.text(x + offset, y, title, size=40, weight="bold", color="black", ha="left")


# ===========================================================================
# FIGURE 1: regulatory_network_figure
# ===========================================================================

def draw_fig1_factorization(c):
    c.panel_title(69, 90, "a", "Modular factorization of a regulatory network")

    genes = {
        "g1": (245, 233, TEAL_NODE), "g2": (137, 359, TEAL_NODE),
        "g3": (341, 359, TEAL_NODE), "g4": (225, 496, TEAL_NODE),
        "g5": (393, 496, TEAL_NODE),
        "g6": (516, 228, VIOLET_NODE), "g7": (613, 349, VIOLET_NODE),
        "g8": (605, 518, AMBER_NODE), "g9": (508, 630, AMBER_NODE),
    }
    modules = [
        (("g1", "g3", "g5", "g4", "g2"), "#E6F8F6"),
        (("g6", "g7"), "#F2EDFF"),
        (("g8", "g9"), "#FFF5DE"),
    ]
    for members, color in modules:
        outline = rounded_hull([genes[m][:2] for m in members], 72)
        c.ax.add_patch(Polygon(outline, closed=True, facecolor=color,
                               edgecolor="none", zorder=1))

    R = 43.5
    for name, (x, y, palette) in genes.items():
        c.disc(x, y, R, palette)
        c.text(x, y, rf"$\mathit{{g}}_{{\mathregular{{{name[1:]}}}}}$", size=32)

    c.text(115, 194, "SCC 1", size=31.5, weight="bold", color="#0F857C")
    c.text(658, 194, "SCC 2", size=31.5, weight="bold", color="#7C3AED")
    c.text(658, 660, "SCC 3", size=31.5, weight="bold", color="#B45309")

    # Intra-SCC 1 forward edges
    for start, end in [
        ((166, 324), (214, 269)),  # g2 -> g1
        ((272, 268), (312, 321)),  # g1 -> g3
        ((160, 397), (199, 457)),  # g2 -> g4
        ((254, 462), (312, 396)),  # g4 -> g3
    ]:
        c.arrow([start, end], lw=4, length=23, width=21)

    for start, end in [
        ((181, 358), (285, 358)),  # g2 -| g3
        ((242, 277), (230, 438)),  # g1 -| g4
        ((358, 401), (373, 442)),  # g3 -| g5
        ((269, 495), (337, 495)),  # g4 -| g5
    ]:
        c.inhibit(start, end, bar=25, lw=4)

    # Return edge g5 -> g2 closing SCC 1 into a genuine 5-gene directed cycle
    # (g2 -> g1 -> g3 -| g5 -> g2 and g2 -> g4 -| g5 -> g2)
    ret_scc1 = bezier((362, 530), (285, 588), (138, 560), (123, 406))
    c.arrow(ret_scc1, lw=4, length=23, width=21)

    # Genuine 2-gene feedback cycle inside SCC 2 (g6 <-> g7)
    c.arrow(bowed_edge(genes["g6"][:2], genes["g7"][:2], R, R, -16), lw=4, length=21, width=19)
    c.arrow(bowed_edge(genes["g7"][:2], genes["g6"][:2], R, R, -16), lw=4, length=21, width=19)

    # Genuine 2-gene feedback cycle inside SCC 3 (g8 <-> g9)
    c.arrow(bowed_edge(genes["g8"][:2], genes["g9"][:2], R, R, -16), lw=4, length=21, width=19)
    c.arrow(bowed_edge(genes["g9"][:2], genes["g8"][:2], R, R, -16), lw=4, length=21, width=19)

    # Cross-module edges run strictly forward: SCC1 -> SCC2, SCC1 -> SCC3, SCC2 -> SCC3
    for start, end in [
        ((377, 332), (479, 259)),  # g3 -> g6 (SCC1 -> SCC2)
        ((430, 471), (572, 377)),  # g5 -> g7   (SCC1 -> SCC2)
        ((379, 382), (565, 493)),  # g3 -> g8   (SCC1 -> SCC3)
        ((422, 530), (477, 594)),  # g5 -> g9   (SCC1 -> SCC3)
        ((611, 394), (607, 471)),  # g7 -> g8    (SCC2 -> SCC3, matches M2 -> M3)
    ]:
        c.arrow([start, end], color=RED, lw=4, length=23, width=21)

    c.lines(818, 329, ["Tarjan", "condensation"], step=37)
    c.arrow([(718, 399), (935, 399)], lw=4, length=23, width=21)

    for x, y, index in [(1089, 253, 1), (1010, 401, 2), (1148, 508, 3)]:
        c.disc(x, y, 40, GREY_NODE)
        c.text(x, y, rf"$\mathregular{{M_{index}}}$", size=35)
    c.arrow([(1069, 289), (1031, 362)], lw=4, length=23, width=21)  # M1 -> M2
    c.arrow([(1098, 293), (1138, 465)], lw=4, length=23, width=21)  # M1 -> M3
    c.arrow([(1042, 427), (1113, 482)], lw=4, length=23, width=21)  # M2 -> M3

    c.text(1079, 601, "Condensation DAG", size=34, weight="bold", color="black")
    c.lines(1079, 638, ["All feedback stays", "inside modules"], step=37)


def draw_fig1_invariance(c):
    c.panel_title(1334, 90, "b", "Exact forcing invariance")

    c.panel_box(1461, 294, 1732, 499, 22, FRAME)
    c.panel_box(2120, 294, 2392, 499, 22, FRAME)
    c.text(1597, 260, r"$\mathregular{M_1}$", size=35)
    c.text(2256, 261, r"$\mathregular{M_2}$", size=35)

    c.text(1598, 365, "x*", size=35, weight="bold", style="italic", color="black")
    c.dot(1596, 405, 14.5)
    c.text(1596, 447, "steady state")
    c.arrow([(1621, 405), (1886, 405)], color=RED, lw=4, length=23, width=21)

    c.lines(1926, 237, ["Upstream state", "rescales production",
                        r"($\mathit{P}' = \mathit{P}\,\mathit{u}$)"])

    c.disc(1926, 405, 38, GREY_NODE)
    c.arrow([(1834, 346), (1892, 381)], lw=4, length=23, width=21)
    c.arrow([(1834, 465), (1892, 429)], lw=4, length=23, width=21)
    for sign in (-1, 1):
        hook = bezier((1897, 405 + sign * 22), (1904, 405 + sign * 16),
                      (1912, 405 + sign * 13), (1920, 405 + sign * 16))
        c.curve(hook, lw=3.5, zorder=13, cap="round")
        c.dot(1919, 405 + sign * 17, 4, zorder=13)

    c.arrow([(1965, 405), (2186, 405)], lw=4, length=23, width=21)
    c.gene(2190, 388, 2303, 422, loop_right=2346, loop_top=335, loop_left=2246)
    c.text(2255, 447, "target gene")

    c.text(1922, 601, "Cross-module invariance", size=34, weight="bold", color="black")
    c.lines(1925, 638, ["Downstream modules obey the same autonomous",
                        "dynamics; no adapter networks needed"], step=37)


def draw_fig1_phase_portrait(c):
    """Two-gene toggle switch dx1/dt = a / (1 + x2^2) - x1, dx2/dt = a / (1 + x1^2) - x2,
    with its nullclines (solid), separatrix (dashed) and three fixed points."""
    a, scale, left, bottom = 3.5, 87.0, 877.0, 1250.0

    def to_canvas(points):
        p = np.asarray(points, float)
        return np.column_stack([left + scale * p[:, 0], bottom - scale * p[:, 1]])

    def flow(p):
        return np.array([a / (1 + p[1] ** 2) - p[0], a / (1 + p[0] ** 2) - p[1]])

    # Stable points satisfy x1 * x2 = 1 and x1 + x2 = a; the saddle has x1 = x2.
    root = np.sqrt(a ** 2 - 4)
    low, high = (a - root) / 2, (a + root) / 2
    cubic = np.roots([1.0, 0.0, 1.0, -a])
    mid = float(cubic[np.argmin(np.abs(cubic.imag))].real)
    stable = np.array([[low, high], [high, low]])

    for start in [(0.1, 0.3), (0.1, 0.9), (0.9, 3.7), (1.9, 3.7), (2.9, 3.7),
                  (0.3, 0.1), (0.9, 0.1), (3.7, 0.9), (3.7, 1.9), (3.7, 2.9)]:
        path = [np.array(start, float)]
        while len(path) < 600:
            if np.linalg.norm(stable - path[-1], axis=1).min() < 0.15:
                break
            v = flow(path[-1])
            path.append(path[-1] + 0.02 * v / np.linalg.norm(v))
        c.stream(to_canvas(path[::10]), 0.4)

    s = np.linspace(0, 3.75, 300)
    nullcline = a / (1 + s ** 2)
    c.curve(to_canvas(np.column_stack([s, nullcline])), MUTED, 4, zorder=4)
    c.curve(to_canvas(np.column_stack([nullcline, s])), MUTED, 4, zorder=4)
    c.curve(to_canvas([(0, 0), (3.7, 3.7)]), MUTED, 3, dash=(2.6, 1.7), zorder=4)

    c.arrow([(877, 1252), (877, 899)], lw=4, length=21, width=19, zorder=8)
    c.arrow([(875, 1250), (1234, 1250)], lw=4, length=21, width=19, zorder=8)
    c.text(845, 918, r"$\mathit{x}_{\mathregular{2}}$", size=38)
    c.text(1213, 1283, r"$\mathit{x}_{\mathregular{1}}$", size=38)

    # Newton refinement from the neural guesses to each fixed point
    for curve in [
        bezier((756, 1039), (790, 985), (835, 968), (889, 970)),
        bezier((754, 1140), (830, 1160), (910, 1155), (975, 1141)),
        bezier((745, 1148), (850, 1215), (1020, 1250), (1139, 1228)),
    ]:
        c.arrow(curve, lw=4.5, length=23, width=21, zorder=9)

    points = to_canvas([(low, high), (mid, mid), (high, low)])
    c.dot(*points[0], 13)
    c.ring(*points[1], 11.5)
    c.dot(*points[2], 13)
    c.text(940, 957, "+1", size=31, color=NAVY)
    c.text(1032, 1135, "\u22121", size=31, color=RED)
    c.text(1182, 1196, "+1", size=31, color=NAVY)


def draw_fig1_solver(c):
    c.panel_title(69, 808, "c", "Shared neural solver and Newton refinement")

    c.panel_box(69, 1018, 235, 1155, 20, FRAME)
    for start, end in [((160, 1063), (187, 1107)), ((180, 1122), (125, 1122)),
                       ((115, 1109), (142, 1065))]:
        c.arrow([start, end], length=15, width=14)
    for x, y in [(152, 1050), (107, 1122), (197, 1122)]:
        c.node(x, y, 13)
    c.arrow([(236, 1086), (298, 1086)], lw=4, length=23, width=21)

    c.panel_box(303, 957, 538, 1216, 16, NAVY)
    c.text(420, 993, "SCCNet", size=34, weight="bold")
    c.panel_box(324, 1029, 517, 1086, 12, "#64748B", lw=2.5, zorder=2)
    c.text(420, 1057, "GNN layers")
    c.panel_box(324, 1102, 517, 1194, 12, "#64748B", lw=2.5, zorder=2)
    c.lines(420, 1130, ["Transformer", "slots"], step=37)
    c.arrow([(539, 1086), (601, 1086)], lw=4, length=23, width=21)

    c.lines(694, 929, ["Coarse neural", "guesses"], step=37)
    c.arrow([(609, 1174), (609, 999)], color=FRAME, lw=3, length=19, width=18)
    c.arrow([(608, 1173), (782, 1173)], color=FRAME, lw=3, length=19, width=18)
    for x, y in [(651, 1041), (737, 1049), (689, 1090), (649, 1135), (733, 1129)]:
        c.disc(x, y, 10, VIOLET_NODE, lw=3)
    c.arrow([(799, 1086), (859, 1086)], lw=4, length=23, width=21)

    draw_fig1_phase_portrait(c)

    c.lines(694, 1329, ["Log-Newton", "refinement"], step=38,
            size=34, weight="bold", color="black")
    c.text(1047, 1329, "Parity check", size=34, weight="bold", color="black")
    c.text(1047, 1367, "(+1) + (\u22121) + (+1) = +1")


def draw_fig1_assembly_tree(c):
    """Odd branching at every node (3 at M1; 3, 1, 3 at M2) and strict
    stability inheritance (global state is stable iff every module is stable).
    Yields exactly 4 global stable fates (A, B, C, D) + 3 global saddles = 7 leaves."""
    nodes = {
        "root": (1605, 920, 38),
        # Level 1 (M1 equilibria: 3 branches -> odd!)
        "S1": (1465, 1048, 18),    # stable (+1)
        "U":  (1605, 1048, 17.5),  # unstable saddle (-1)
        "S2": (1745, 1048, 18),    # stable (+1)
        # Level 2 (M2 equilibria under each M1 forcing: 3, 1, 3 branches -> ALL odd!)
        "A":  (1395, 1185, 18),    # S1 (stable) + M2 stable -> Stable Fate A (+1)
        "s1": (1465, 1185, 17.5),  # S1 (stable) + M2 saddle -> Unstable saddle (-1)
        "B":  (1535, 1185, 18),    # S1 (stable) + M2 stable -> Stable Fate B (+1)
        "s2": (1605, 1185, 17.5),  # U (unstable) + M2 unique -> Unstable saddle (-1)!
        "C":  (1675, 1185, 18),    # S2 (stable) + M2 stable -> Stable Fate C (+1)
        "s3": (1745, 1185, 17.5),  # S2 (stable) + M2 saddle -> Unstable saddle (-1)
        "D":  (1815, 1185, 18),    # S2 (stable) + M2 stable -> Stable Fate D (+1)
    }
    unstable = {"U", "s1", "s2", "s3"}
    edges = [
        ("root", "S1", NAVY), ("root", "U", RED), ("root", "S2", NAVY),
        ("S1", "A", NAVY), ("S1", "s1", RED), ("S1", "B", NAVY),
        ("U", "s2", RED),  # Upstream unstable => global child stays unstable!
        ("S2", "C", NAVY), ("S2", "s3", RED), ("S2", "D", NAVY),
    ]
    for parent, child, color in edges:
        a, b = np.array(nodes[parent][:2], float), np.array(nodes[child][:2], float)
        d = (b - a) / np.linalg.norm(b - a)
        c.arrow([a + d * nodes[parent][2], b - d * (nodes[child][2] + 5)],
                color=color, lw=3.8, length=21, width=19)

    for name, (x, y, r) in nodes.items():
        if name == "root":
            c.disc(x, y, r, GREY_NODE)
            c.text(x, y, r"$\mathregular{M_1}$", size=34)
        elif name in unstable:
            c.ring(x, y, r)
        else:
            c.dot(x, y, r)

    # Clean module-step labels aligned with each expansion level
    c.text(1352, 988, r"$\mathregular{M_1}$", size=28, color=SLATE, ha="right")
    c.text(1352, 1118, r"$\mathregular{M_2}$", size=28, color=SLATE, ha="right")

    # Leaf labels matching the 4 fates and 3 saddles on the landscape
    for x, lbl in [(1395, "A"), (1535, "B"), (1675, "C"), (1815, "D")]:
        c.text(x, 1230, lbl, size=27, weight="bold", color=NAVY)
    for x in (1465, 1605, 1745):
        c.text(x, 1230, "\u22121", size=24, color=RED)

    c.lines(1605, 1278, ["4 stable fates + 3 saddles",
                         r"($\mathregular{M_3}$ adds one stable state per leaf)"],
            step=34, size=26.5, color=SLATE)
    c.text(1605, 1367, "Branch-by-branch assembly", size=34, weight="bold", color="black")


def draw_fig1_landscape(c):
    """Four stable wells (Fates A, B, C, D) separated by THREE transition saddles
    (index sum = +4 - 3 = +1), matching the 7 leaves of the assembly tree 1-to-1."""
    edge = "#7C8CF0"
    rims = [
        [(2112, 1130), (2051, 1150), (2005, 1115)],
        [(2268, 1160), (2240, 1193), (2199, 1209), (2155, 1181), (2112, 1130)],
        [(2425, 1125), (2391, 1152), (2345, 1127)],
    ]
    for rim in rims:
        c.ax.add_patch(Polygon(spline(rim), closed=True, facecolor="#A5B4FC",
                               edgecolor=edge, lw=3 * PT, zorder=1))

    back = spline([(1947, 1056), (2020, 1041), (2075, 1008), (2122, 958),
                   (2167, 929), (2212, 963), (2265, 989), (2330, 977),
                   (2385, 996), (2440, 1025), (2497, 1021)])
    front_right = spline([(2497, 1021), (2455, 1070), (2425, 1125),
                          (2391, 1140), (2345, 1127), (2300, 1167)])
    front_left = spline([(2300, 1167), (2268, 1160), (2240, 1183), (2199, 1197),
                         (2155, 1173), (2112, 1130), (2051, 1138), (2005, 1115),
                         (1947, 1056)])
    surface = Polygon(np.vstack([back, front_right, front_left]), closed=True,
                      facecolor="#E6EAFE", edgecolor="none", zorder=2)
    c.ax.add_patch(surface)

    gx, gy = np.meshgrid(np.linspace(1947, 2497, 550), np.linspace(925, 1215, 290))
    depth = np.full(gx.shape, 0.18)
    for x, y, sx, sy, weight in [
        (2051, 1125, 48, 34, 0.55), (2199, 1182, 50, 38, 0.60),
        (2391, 1125, 48, 34, 0.55), (2166, 1020, 42, 26, 0.32),
        (2262, 1010, 34, 30, 0.22), (2105, 1062, 34, 36, -0.18),
        (2305, 1095, 36, 42, -0.18), (2340, 1005, 50, 22, -0.15),
        (2167, 945, 28, 22, -0.12),
    ]:
        depth += weight * np.exp(-((gx - x) / sx) ** 2 - ((gy - y) / sy) ** 2)
    t = np.clip(depth, 0, 1)[..., None]
    rgb = (1 - t) * np.array(to_rgb("#F7F8FF")) + t * np.array(to_rgb("#A5B4FC"))
    c.shade(surface, rgb, (1947, 2497, 925, 1215), 2.1)

    for border in (back, front_right, front_left):
        c.curve(border, edge, 3.5, zorder=3, cap="round")

    # 3 transition saddles between the 4 stable fates:
    # S_AB = (2098, 1066) separating Fate A & Fate B
    # S_BC = (2182, 1094) separating Fate B & Fate C
    # S_CD = (2286, 1082) separating Fate C & Fate D
    s_ab = (2098, 1066)
    s_bc = (2182, 1094)
    s_cd = (2286, 1082)

    dash = (2.8, 1.7)
    # Downhill unstable-manifold arrows from each saddle into its two flanking attractors
    for points in [
        [s_ab, (2076, 1088), (2061, 1106)],          # S_AB -> Fate A
        [s_ab, (2128, 1044), (2152, 1026)],          # S_AB -> Fate B
        [s_bc, (2175, 1060), (2169, 1034)],          # S_BC -> Fate B
        [s_bc, (2190, 1130), (2196, 1160)],          # S_BC -> Fate C
        [s_cd, (2246, 1118), (2211, 1162)],          # S_CD -> Fate C
        [s_cd, (2338, 1089), (2377, 1109)],          # S_CD -> Fate D
    ]:
        c.arrow(spline(points), color=MUTED, lw=3.6, dash=dash, length=19, width=17)

    # 4 stable attractors (solid navy) + 3 transition saddles (open red)
    for x, y in [(2051, 1116), (2166, 1020), (2199, 1174), (2391, 1114)]:
        c.dot(x, y, 12)
    for sx, sy in (s_ab, s_bc, s_cd):
        c.ring(sx, sy, 10.8)

    # Clean leader lines from "Transition saddles (3)" avoiding "Fate B" completely
    c.lines(2372, 888, ["Transition", "saddles (3)"], step=35, size=29.5)
    c.curve([(2276, 922), (2110, 1056)], TEXT, 1.8, zorder=9)
    c.curve([(2312, 944), (2191, 1081)], TEXT, 1.8, zorder=9)
    c.curve([(2345, 948), (2291, 1068)], TEXT, 1.8, zorder=9)

    for x, y, name in [(2130, 976, "Fate B"), (2041, 1176, "Fate A"),
                       (2200, 1234, "Fate C"), (2396, 1176, "Fate D")]:
        c.text(x, y, name, size=30.5)


def draw_fig1_legend(c):
    c.ax.add_patch(Rectangle((2016, 1288), 491, 94, facecolor="white",
                             edgecolor="#CBD5E1", lw=3 * PT, zorder=1))
    c.dot(2045, 1315, 12)
    c.ring(2045, 1354, 10.5)
    c.text(2068, 1315, "= Stable attractor (cell fate)", size=28.5, ha="left")
    c.text(2068, 1354, "= Unstable saddle (transition state)", size=28.5, ha="left")


def build_fig1():
    fscale = {
        "normal": width_scale("Downstream modules obey the same autonomous", "normal", 32, 671),
        "bold": width_scale("Branch-by-branch assembly into complete cell-fate map", "bold", 40, 955),
    }
    c = Canvas(fscale)
    draw_fig1_factorization(c)
    draw_fig1_invariance(c)
    draw_fig1_solver(c)
    c.panel_title(1334, 808, "d", "Branch-by-branch assembly into a global landscape")
    draw_fig1_assembly_tree(c)
    c.arrow([(1836, 1086), (1924, 1086)], lw=4, length=23, width=21)
    draw_fig1_landscape(c)
    draw_fig1_legend(c)

    FIG_DIR.mkdir(exist_ok=True)
    stem = FIG_DIR / "regulatory_network_figure"
    for suffix in (".png", ".pdf", ".svg"):
        c.fig.savefig(stem.with_suffix(suffix), dpi=DPI, facecolor="white")
    plt.close(c.fig)
    print(f"Saved {stem}.{{png,pdf,svg}}")


# ===========================================================================
# FIGURE 2: sccnet_architecture_figure
# ===========================================================================

def draw_fig2_legend(c):
    c.grad_box(1676, 70, 1712, 106, LEARNED, radius=7, lw=3)
    c.text(1726, 89, "Learned", size=29, ha="left")
    c.grad_box(1875, 70, 1911, 106, EXACT, radius=7, lw=3)
    c.text(1925, 89, "Exact, not learned", size=29, ha="left")
    c.node(2207, 89, 12, face=NAVY, edge="none")
    c.text(2233, 89, "Stable", size=29, ha="left")
    c.node(2371, 89, 12, face="white", edge=RED, lw=4)
    c.text(2398, 89, "Unstable", size=29, ha="left")


def draw_fig2_rescaled_module(c):
    """Genuine 4-gene SCC with outer directed cycle left -> top -> right -> bottom -> left
    plus two internal inhibitory chords (left -| right, top -| bottom)."""
    c.text(251, 260, "Rescaled SCC", size=33, weight="bold")
    c.grad_box(69, 296, 433, 654, MODULE, radius=20)
    # Outer 4-cycle: left -> top -> right -> bottom -> left
    for start, end in [
        ((132, 465), (181, 406)),  # left -> top
        ((214, 404), (275, 464)),  # top -> right
        ((275, 502), (214, 562)),  # right -> bottom (return edge!)
        ((181, 560), (132, 501)),  # bottom -> left  (return edge!)
    ]:
        c.arrow([start, end], lw=4, length=20, width=18, notched=False)
    c.inhibit((140, 483), (260, 483))  # left -| right
    c.inhibit((198, 410), (198, 546))  # top -| bottom
    for x, y in [(198, 387), (117, 483), (293, 483), (198, 579)]:
        c.node(x, y, 22, lw=4)

    c.text(323, 339, "Node features", size=29.5)
    c.text(323, 374, r"($\mathit{P}'$, $\mathit{K}$, $\mathit{x}_{\mathregular{max}}$)", size=29.5)
    c.curve([(279, 394), (248, 425)], lw=2.5)
    c.text(324, 581, "Edge features", size=29.5)
    c.text(323, 615, r"($\mathit{T}$, $\mathit{F}$, $\mathit{n}_{\mathit{ji}}$)", size=29.5)
    c.curve([(281, 562), (254, 535)], lw=2.5)


def draw_fig2_encoder(c):
    c.arrow([(434, 460), (500, 460)], notched=False)
    c.grad_box(503, 395, 686, 524, LEARNED)
    c.lines(594, 443, ["Shared", "encoders"], step=35, size=31)
    c.lines(594, 552, ["any module", r"size $\mathit{n}$"], size=29.5)

    c.arrow([(687, 460), (753, 460)], notched=False)
    c.grad_box(756, 338, 971, 581, LEARNED)
    c.lines(863, 376, ["6\u00d7 Message", "passing"], step=35, size=31)
    genes = {"top": (861, 456), "left": (812, 510),
             "right": (915, 494), "bottom": (868, 547)}
    dark, light = "#475569", "#A5B0C0"
    # Cyclic directed edges matching the SCC input
    for source, target, color in [
        ("top", "right", dark), ("right", "bottom", dark),
        ("bottom", "left", dark), ("left", "top", dark),
        ("left", "right", light), ("top", "bottom", light),
    ]:
        a, b = np.array(genes[source], float), np.array(genes[target], float)
        d = (b - a) / np.linalg.norm(b - a)
        c.arrow([a + 11 * d, b - 13 * d], color=color, lw=3, length=15, width=14, notched=False)
    for x, y in genes.values():
        c.node(x, y, 11, lw=3)
    c.lines(863, 609, ["updates genes", "and edges"], size=29.5)

    c.arrow([(972, 460), (1038, 460)], notched=False)
    c.grad_box(1042, 349, 1264, 571, LEARNED)
    c.text(1153, 386, "Self-attention", size=31.5)
    attention_genes = [(1153, 435), (1204, 486), (1153, 537), (1102, 486)]
    for a, b in combinations(attention_genes, 2):
        c.curve([a, b], color="#475569", lw=3)
    for x, y in attention_genes:
        c.node(x, y, 11.5, lw=3)


def draw_fig2_embeddings_and_pool(c):
    c.connector([(1265, 437), (1314, 437), (1314, 320), (1360, 320)])
    c.connector([(1265, 483), (1314, 483), (1314, 612), (1360, 612)])

    c.lines(1413, 192, ["Gene", "embeddings"], step=35, size=32, weight="bold")
    shades = {"D": "#64748B", "L": "#DCE3EC"}
    for y, row in zip((259, 292, 325, 357), ("DLDL", "LDDL", "LDDL", "DLLD")):
        for i, key in enumerate(row):
            c.cell(1368 + 22.5 * i, y, 22.5, 23, shades[key], "#475569")

    cone = np.vstack([
        bezier((1382, 566), (1396, 570), (1408, 597), (1430, 597)),
        [(1452, 597)],
        bezier((1452, 597), (1457, 603), (1457, 621), (1452, 627)),
        bezier((1430, 627), (1408, 627), (1396, 654), (1382, 658)),
    ])
    c.shape(cone, ("#F1EBFF", "#DDD0FE", SLOT_EDGE), lw=3)
    c.ax.add_patch(Ellipse((1382, 612), 25, 92, facecolor=SLOT,
                           edgecolor=SLOT_EDGE, lw=3 * PT, zorder=2))
    c.lines(1411, 685, ["Mean + max", "pool + size"], size=29.5)
    c.arrow([(1457, 612), (1509, 612)], notched=False)
    c.lines(1586, 594, ["Graph", "summary"], step=35, size=32, weight="bold")


def draw_fig2_decoder(c):
    """Exactly 16 cells in the Slot predictions column (labeled 1, 2, 3 ... 16)."""
    # The decoder reads gene embeddings and graph summary; the slots receive the summary only
    c.connector([(1469, 290), (1878, 290), (1878, 384)])
    c.arrow([(1878, 612), (1878, 536)], notched=False)
    c.connector([(1512, 580), (1512, 490), (1566, 490)])
    c.lines(1634, 336, ["16 learned", "slots"], step=35, size=32, weight="bold")
    for y in (401, 432.5, 464, 495.5):
        for x in (1576, 1607.5, 1639, 1670.5):
            c.cell(x, y, 23.5, 23, SLOT, SLOT_EDGE)

    c.arrow([(1705, 460), (1770, 460)], notched=False)
    c.grad_box(1774, 388, 1982, 532, LEARNED)
    c.lines(1878, 425, ["4-layer", "Transformer", "decoder"], step=35, size=31)

    c.connector([(1983, 437), (2033, 437), (2033, 323), (2080, 323)])
    y_top, y_bot = 166.0, 486.0
    n_slots = 16
    cell_h = (y_bot - y_top) / n_slots  # exact 20.0 px each
    for i in range(n_slots):
        y = y_top + i * cell_h
        if i >= 3:
            c.cell(2086, y, 46, cell_h, "#F1F5F9", "#A3B0C2", lw=2.2)
    for i in range(3):
        y = y_top + i * cell_h
        c.cell(2086, y, 46, cell_h, SLOT, SLOT_EDGE, lw=2.4, zorder=4)
        c.text(2109, y + cell_h / 2, str(i + 1), size=19)
    c.text(2109, y_top + 15.5 * cell_h, "16", size=17.5, color=SLATE)

    c.text(2159, 287, "Slot predictions", size=32, weight="bold", ha="left")
    c.lines(2159, 322.5, ["Per-gene coordinates,", "existence, stability", "(16 slots)"],
            step=34.5, size=29.5, ha="left")


def draw_fig2_count_head(c):
    """Thomas feedback flag accurately labeled 'input to count head'."""
    c.connector([(1983, 483), (2033, 483), (2033, 581), (2083, 581)])
    c.arrow([(1663, 612), (2083, 612)], notched=False)
    c.grad_box(1763, 661, 1984, 758, EXACT)
    c.lines(1873, 692, ["Thomas", "feedback flag"], step=35, size=31.5)
    c.text(1874, 786, "input to count head", size=29.5)
    c.connector([(1985, 710), (2033, 710), (2033, 642), (2083, 642)])

    c.grad_box(2086, 555, 2272, 669, LEARNED)
    c.lines(2179, 595, ["Odd-count", "head"], step=35, size=31)
    c.arrow([(2273, 612), (2333, 612)], notched=False)
    c.lines(2346, 596, ["Odd count", r"$\mathit{k}$ = 1, 3, ..., 15"], size=29.5, ha="left")


def draw_fig2_supervision(c):
    c.panel_title(69, 906, "b", "Physics-aware supervision", offset=53)

    c.text(70, 988, "1-to-1 Hungarian matching", size=33, weight="bold", ha="left")
    c.arrow([(113, 1269.5), (113, 1040)], notched=False)
    c.arrow([(111.5, 1268), (402, 1268)], notched=False)
    c.text(84, 1058, r"$\mathit{x}_{\mathregular{2}}$", size=32)
    c.text(385, 1295, r"$\mathit{x}_{\mathregular{1}}$", size=32)
    dash = (2.4, 1.5)
    c.curve([(295, 1131), (341, 1083)], dash=dash)
    c.curve([(217, 1168), (170, 1216)], dash=dash)
    c.slot_diamond(341, 1083)
    c.slot_diamond(170, 1216)
    c.slot_diamond(314, 1214)
    c.curve([(294, 1194), (334, 1234)], lw=3, zorder=9)
    c.curve([(294, 1234), (334, 1194)], lw=3, zorder=9)
    c.node(295, 1131, 13.5, face="white", edge=RED, lw=4)
    c.node(217, 1168, 14, face=NAVY, edge="none")
    c.lines(251, 1332, ["Pair slots to true roots;", "penalize unmatched"], size=29.5)

    c.text(511, 988, "Repressed OFF-gene balance", size=33, weight="bold", ha="left")
    for x, top in [(533, 1071), (583, 1104), (634, 1123)]:
        c.cell(x, top, 32, 1275 - top, SLATE, NAVY, lw=3)
    c.cell(685, 1248, 32, 27, "#FB9BAD", RED, lw=3)
    c.curve([(511, 1047), (511, 1275), (737, 1275)], zorder=6)
    c.lines(571, 1303, ["Active", "(ON)"], size=29.5)
    c.lines(692, 1303, ["Repressed", "(OFF)"], size=29.5)
    c.lines(742, 1082, ["Worst-gene", "(L-infinity) &", "relative ODE loss",
                        "penalize errors in", "repressed genes"], step=34.25, size=29.5, ha="left")


def draw_fig2_decoding(c):
    """Newton refinement, parity check with count-based fallback, and confidence-based deferral."""
    c.panel_title(1045, 906, "c", "Zero-retraining refinement and selective deferral", offset=50)

    for i, shift in enumerate((21, 10.5, 0)):
        c.grad_box(1044 + shift, 1092 + shift, 1195 + shift, 1220 + shift,
                   LEARNED, radius=16, zorder=1 + 0.1 * i)
    c.lines(1120, 1139, ["3-seed", "SCCNet"], step=35, size=30.5)
    c.text(1129, 1267, "16 slots", size=29.5)

    c.arrow([(1217, 1162), (1261, 1162)], notched=False)
    c.grad_box(1264, 1092, 1446, 1232, EXACT)
    c.lines(1354, 1128, ["Batched", "log-Newton", r"($\mathit{R}$ = 15)"], size=29.5)
    c.lines(1354, 1267, ["float64", "refinement"], size=29.5)

    c.arrow([(1447, 1162), (1491, 1162)], notched=False)
    c.grad_box(1494, 1092, 1675, 1232, EXACT)
    c.lines(1584, 1128, ["Exact", "Jacobian", "eigenvalues"], size=29.5)
    c.lines(1584, 1267, ["deduplicate", "& stability"], size=29.5)

    c.arrow([(1676, 1162), (1720, 1162)], notched=False)
    c.shape([(1807, 1078), (1892, 1162), (1807, 1246), (1722, 1162)], EXACT)
    c.lines(1807, 1148, ["Brouwer", "parity?"], size=29.5)
    c.lines(1807, 1271, ["odd &", "sum = +1"], size=29.5)

    c.connector([(1871, 1141), (1912, 1141), (1912, 1054), (1944, 1054)])
    c.connector([(1871, 1183), (1912, 1183), (1912, 1271), (1944, 1271)])
    c.text(1912, 1024, "Pass", size=29)
    c.text(1896, 1304, "Fail", size=29)
    c.lines(2034, 1020, ["Keep", "converged", "roots"], step=34, size=28.5)
    c.lines(2038, 1244, ["Fallback to", r"$\mathit{k}$*, converged", "first"],
            step=30, size=25.5)

    c.connector([(2120, 1054), (2146, 1054), (2146, 1141), (2179, 1141)])
    c.connector([(2128, 1271), (2146, 1271), (2146, 1183), (2179, 1183)])
    angle = np.linspace(-np.pi / 2, np.pi / 2, 60)
    nose = np.column_stack([2225 + 41 * np.cos(angle), 1162 + 41 * np.sin(angle)])
    back = bezier((2176, 1203), (2191, 1180), (2191, 1144), (2176, 1121))
    c.shape(np.vstack([nose, back]), LEARNED)
    c.lines(2220, 1232, ["Ensemble", "confidence", "(Learn", "then Test)"], step=34, size=29)

    c.connector([(2264, 1149), (2308, 1149), (2308, 1070), (2364, 1070)])
    c.connector([(2264, 1177), (2308, 1177), (2308, 1264), (2364, 1264)])
    c.text(2336, 1042, "High", size=29.5)
    c.text(2336, 1293, "Low", size=29.5)
    c.lines(2446, 1053, ["Accept", "prediction"], step=35, size=29.5)
    c.lines(2446, 1231, ["Defer to", "interval", "solver"], step=34, size=29.5)


def build_fig2():
    fscale = {
        "normal": width_scale("Pair slots to true roots;", "normal", 29.5, 277),
        "bold": width_scale("Zero-retraining verification and selective deferral", "bold", 40, 836),
    }
    c = Canvas(fscale)
    c.panel_title(69, 90, "a", "Size-agnostic neural operator (SCCNet)", offset=53)
    draw_fig2_legend(c)
    draw_fig2_rescaled_module(c)
    draw_fig2_encoder(c)
    draw_fig2_embeddings_and_pool(c)
    draw_fig2_decoder(c)
    draw_fig2_count_head(c)
    draw_fig2_supervision(c)
    draw_fig2_decoding(c)

    FIG_DIR.mkdir(exist_ok=True)
    stem = FIG_DIR / "sccnet_architecture_figure"
    for suffix in (".png", ".pdf", ".svg"):
        c.fig.savefig(stem.with_suffix(suffix), dpi=DPI, facecolor="white")
    plt.close(c.fig)
    print(f"Saved {stem}.{{png,pdf,svg}}")


def main():
    print(f"Using font family: {FAMILY}")
    build_fig1()
    build_fig2()
    if display is not None and Image is not None:
        for name in ("regulatory_network_figure", "sccnet_architecture_figure"):
            display(Image(filename=str(FIG_DIR / f"{name}.png"), width=1200))


if __name__ == "__main__":
    main()
