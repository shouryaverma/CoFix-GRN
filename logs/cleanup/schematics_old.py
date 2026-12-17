"""Method figures of the paper in millimetre coordinates (183 mm double-column width, sans-serif
5-7 pt, lowercase bold 8 pt panel letters), into paper/figures/fig1_overview.{pdf,png} and
paper/figures/fig2_architecture.{pdf,png}.

    PYTHONPATH=$REPO python paper/schematics.py

fig1  a  decomposition of a GRN into SCCs and its condensation DAG
      b  inference along the DAG: RootNet on the root SCC, ForcedNet on the forced SCC once per root
         fixed point, global count as a sum over branches
      c  exact count against network size (paper/results/main.csv)
fig2  a  RootNet          b  ForcedNet on the frozen RootNet
      c  training corpora and the ensemble
      d  risk-controlled deferral of the count
      e  Newton polish of the released ensemble's slots on a toggle switch, computed with the
         pipeline's own functions (assemble.scc_batch, model.decode_slots, model.newton_refine)
Layer sizes and training budgets are read from the release checkpoints (train.py defaults when they
are missing), corpus sizes from work/full/<corpus>/cache/meta.json.
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from figures import COLOR, FULL, GENES, GRID, INK, INK2, LIGHT, MM, NEUTRAL, SHADE, fl, read, save, style
from data import NUM_STABILITY
from model import MAX_COUNT_FORCED

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ArrowStyle, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle, Wedge

FW = FULL / MM                                      # 183.0 mm
ROOT_EDGE, FORCED_EDGE = COLOR["v2"], "#6A4C93"     # RootNet cobalt, ForcedNet plum
TINT_ROOT, TINT_FORCED = "#EBF3FA", "#F2EEF9"
MID_ROOT, MID_FORCED = "#BDD7EE", "#D4C6EC"
PANEL = "#F4F6F8"
BORDER = "#D0D7DE"
FROZEN = (0, (2.5, 1.5))                            # dashed outline: RootNet weights, frozen
R_GENE = 2.5
ROW_TOTAL = 179.0                                   # width of an architecture row
CY = 16.0                                           # content and arrow height of an architecture row
N_SEEDS = 3


# ---------------------------------------------------------------------------
# 1. Drawing primitives (millimetre coordinates)
# ---------------------------------------------------------------------------
def mm_axes(fig, fh, x, y, w, h):
    ax = fig.add_axes([x / FW, y / fh, w / FW, h / fh])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_axis_off()
    return ax


def letter_mm(fig, fh, x, y, s):
    fig.text(x / FW, y / fh, s, fontsize=8.0, fontweight="bold", color=INK, ha="left", va="top")


def title(ax, x, y, s, fs=6.6, color=INK):
    ax.text(x, y, s, fontsize=fs, fontweight="bold", color=color, ha="left", va="top")


def rot(v, ang):
    c, s = np.cos(ang), np.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def head(sign, scale=1.0):
    if sign > 0:
        return ArrowStyle("-|>", head_length=0.28 * scale, head_width=0.16 * scale)
    return ArrowStyle("-[", widthB=0.34 * scale, lengthB=0.0)


def node(ax, xy, label="", r=R_GENE, face="white", edge=INK, fs=5.5, lw=0.7, z=3):
    ax.add_patch(Circle(xy, r, facecolor=face, edgecolor=edge, lw=lw, zorder=z))
    if label:
        ax.text(xy[0], xy[1], label, ha="center", va="center", fontsize=fs, color=INK, zorder=z + 1)


def edge(ax, p, q, sign, rad=0.0, r=R_GENE, rq=None, color=INK, lw=0.65, scale=1.0, z=2):
    """Regulation p -> q between node boundaries: activation arrow (sign > 0) or repression bar."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    rq = r if rq is None else rq
    d = (q - p) / np.linalg.norm(q - p)
    th = np.arctan(2.0 * rad)
    a = p + r * rot(d, -th)
    b = q - (rq + 0.22 * scale) * rot(d, th)
    ax.add_patch(FancyArrowPatch(
        a, b, arrowstyle=head(sign, scale=scale), mutation_scale=10, lw=lw, color=color,
        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z,
    ))


def box(ax, x, y, w, h, face="white", edge_color=BORDER, lw=0.55, r=1.4, z=1, ls="-"):
    """Rounded rectangle centred at (x, y)."""
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=face, edgecolor=edge_color, lw=lw, linestyle=ls, zorder=z,
    ))


def card(ax, xy, w, h, text, face="white", edge_color=BORDER, fs=5.5, color=INK, lw=0.55, r=1.3, z=2, ls="-"):
    x, y = xy
    box(ax, x, y, w, h, face=face, edge_color=edge_color, lw=lw, r=r, z=z, ls=ls)
    if text:
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=color, zorder=z + 1, linespacing=1.22)


def arrow(ax, p, q, color=INK2, lw=0.7, rad=0.0, ls="-", z=2):
    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle=head(1), mutation_scale=10, lw=lw, color=color, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z,
    ))


def fp_dot(ax, xy, kind, r=1.3, color=INK, z=4):
    """Fixed-point glyph: stable filled, saddle half-filled."""
    if kind == "saddle":
        ax.add_patch(Wedge(xy, r, 90, 270, facecolor=color, edgecolor="none", zorder=z))
        ax.add_patch(Circle(xy, r, facecolor="white", edgecolor="none", zorder=z - 0.5))
        ax.add_patch(Circle(xy, r, facecolor="none", edgecolor=color, lw=0.6, zorder=z + 1))
    else:
        ax.add_patch(Circle(xy, r, facecolor=color, edgecolor=color, lw=0.6, zorder=z))


def mini_scc_graph(ax, cx, cy, edge_col=ROOT_EDGE, r=1.35, dx=4.0, dy=2.6):
    """A 3-gene strongly connected glyph centred at (cx, cy)."""
    pts = [(cx, cy + dy), (cx - dx, cy - dy * 0.75), (cx + dx, cy - dy * 0.75)]
    for p in pts:
        node(ax, p, "", r=r, face="white", edge=edge_col, lw=0.65, z=4)
    edge(ax, pts[0], pts[1], +1, rad=0.18, r=r, color=INK2, lw=0.55, scale=0.7, z=3)
    edge(ax, pts[1], pts[2], -1, rad=0.18, r=r, color=INK2, lw=0.55, scale=0.7, z=3)
    edge(ax, pts[2], pts[0], -1, rad=0.18, r=r, color=INK2, lw=0.55, scale=0.7, z=3)
    return pts


def mini_matrix(ax, cx, cy, size=7.0, col=ROOT_EDGE):
    """Attention weights between four genes."""
    shades = ("#EBF3FA", "#BDD7EE", "#5496C8", col)
    weights = np.array([[3, 1, 2, 0], [1, 3, 1, 2], [2, 0, 3, 1], [0, 2, 1, 3]])
    n = weights.shape[0]
    cell = size / n
    x0, y0 = cx - size / 2, cy - size / 2
    for i in range(n):
        for j in range(n):
            ax.add_patch(Rectangle((x0 + j * cell, y0 + (n - 1 - i) * cell), cell, cell,
                                   facecolor=shades[weights[i, j]], edgecolor="white", lw=0.35, zorder=3))
    ax.add_patch(Rectangle((x0, y0), size, size, facecolor="none", edgecolor=col, lw=0.5, zorder=4))


def mini_slots(ax, cx, cy, w=12.0, h=6.6, col=ROOT_EDGE):
    """Stacked slot queries; the filled ones are the slots kept."""
    n, bh = 4, 1.2
    gap = (h - n * bh) / (n - 1)
    y0 = cy - h / 2
    for i in range(n):
        ax.add_patch(FancyBboxPatch((cx - w / 2, y0 + i * (bh + gap)), w, bh, boxstyle="round,pad=0,rounding_size=0.35",
                                    facecolor=col if i in (1, 3) else "white", edgecolor=col, lw=0.45, zorder=3))


def mini_hist(ax, cx, cy, w=10.5, h=7.0, col=ROOT_EDGE, heights=(0.25, 0.92, 0.45, 0.12)):
    """Probabilities of the odd counts 1, 3, 5, 7."""
    n = len(heights)
    bw = w / (n * 1.45)
    gap = (w - n * bw) / max(n - 1, 1)
    x0 = cx - w / 2
    y0 = cy - h / 2 + 1.6
    ax.plot([x0 - 0.6, x0 + w + 0.6], [y0, y0], color=INK2, lw=0.45, zorder=3)
    for i, (ht, lb) in enumerate(zip(heights, ("1", "3", "5", "7"))):
        xi = x0 + i * (bw + gap)
        ax.add_patch(Rectangle((xi, y0), bw, ht * (h - 2.2), facecolor=col, edgecolor="none", zorder=3))
        ax.text(xi + bw / 2, y0 - 0.4, lb, fontsize=5.0, color=INK2, ha="center", va="top", zorder=4)


def layout(widths, total=ROW_TOTAL):
    """Left edges of equally spaced boxes filling a row."""
    gap = (total - sum(widths)) / (len(widths) - 1)
    return [float(x) for x in np.concatenate([[0.0], np.cumsum(np.asarray(widths[:-1]) + gap)])]


def block(ax, x0, w, head_text, captions=(), face="white", edge_color=BORDER, ls="-", head_color=None):
    """Stage of an architecture row (y 3 to 27): bold head at the top, captions at the bottom, content
    around CY in between. Returns the centre x."""
    cx = x0 + w / 2
    box(ax, cx, 15.0, w, 24.0, face=face, edge_color=edge_color, lw=0.6, ls=ls)
    ax.text(cx, 25.6, head_text, fontsize=5.4, fontweight="bold", color=head_color or edge_color,
            ha="center", va="top", zorder=4)
    for i, c in enumerate(captions):
        ax.text(cx, 4.6 + 2.3 * (len(captions) - 1 - i), c, fontsize=5.0, color=INK2, ha="center",
                va="bottom", zorder=4)
    return cx


def row_box(ax, cx, y, w, text, edge_color, fs=5.0):
    box(ax, cx, y, w, 2.3, face="white", edge_color=edge_color, lw=0.45, r=0.6, z=3)
    ax.text(cx, y, text, fontsize=fs, color=INK, ha="center", va="center", zorder=4)


def chain(ax, xs, widths, color):
    for i in range(len(xs) - 1):
        arrow(ax, (xs[i] + widths[i] + 0.5, CY), (xs[i + 1] - 0.5, CY), color=color, lw=0.75)


# ---------------------------------------------------------------------------
# 2. Configuration of the release and corpus sizes
# ---------------------------------------------------------------------------
def release_config():
    """(root cfg, forced cfg) of release seed 0 over train.py's release defaults."""
    import torch
    from train import ForcedConfig, RootConfig
    out = []
    for cfg, name in ((asdict(RootConfig()), "root_seed0.pt"), (asdict(ForcedConfig()), "forced_seed0.pt")):
        path = REPO / "release" / name
        if path.exists():
            cfg.update(torch.load(path, map_location="cpu", weights_only=False)["cfg"])
        out.append(cfg)
    return out


def corpus_size(name, group):
    path = REPO / "work" / "full" / name / "cache" / "meta.json"
    if not path.exists():
        return None
    with open(path) as fh:
        return int(json.load(fh)[group])


def millions(n):
    return f"{n / 1e6:.1f} M"


# ---------------------------------------------------------------------------
# 3. Toggle switch (P = K = 1, mutual repression): exact fixed points and the released ensemble's slots
# ---------------------------------------------------------------------------
T_HILL, N_HILL, F_HILL = 0.3, 3.0, 0.01
R_STEPS = 15


def hill(x, T=T_HILL, n=N_HILL, F=F_HILL):
    r = (np.asarray(x, float) / T) ** n
    return (F * r + 1.0) / (r + 1.0)


def hill_slope(x, h=1e-6):
    return (hill(x * (1 + h)) - hill(x * (1 - h))) / (2 * h * x)


def toggle_fixed_points():
    """(x1, x2, kind) of every fixed point: roots of x - h(h(x)) by bisection in log x; eigenvalues
    -1 +- sqrt(h'(x1) h'(x2))."""
    g = lambda x: x - hill(hill(x))
    xs = np.logspace(-4, 0.3, 4000)
    v = g(xs)
    out = []
    for i in np.nonzero(np.sign(v[:-1]) != np.sign(v[1:]))[0]:
        a, b = xs[i], xs[i + 1]
        for _ in range(80):
            m = np.sqrt(a * b)
            if np.sign(g(m)) == np.sign(g(a)):
                a = m
            else:
                b = m
        x = np.sqrt(a * b)
        y = float(hill(x))
        lam = -1.0 + np.sqrt(hill_slope(x) * hill_slope(y))
        out.append((x, y, "saddle" if lam > 0 else "stable"))
    return out


def toggle_prediction(steps=R_STEPS):
    """Slots kept by assemble.infer_scc for the released ensemble on the toggle switch, with every Newton
    iterate: (paths [k, steps + 1, 2], predicted stability classes [k], k, xmax [2]); None without the
    release files."""
    import torch
    from assemble import DEDUP_TOL, decompose_grn, load_ensemble, scc_batch
    from model import decode_position, decode_slots, newton_refine

    roots = [REPO / "release" / f"root_seed{s}.pt" for s in range(N_SEEDS)]
    forced = [REPO / "release" / f"forced_seed{s}.pt" for s in range(N_SEEDS)]
    if not all(p.exists() for p in roots + forced):
        return None
    device = torch.device("cpu")
    root, _, _ = load_ensemble([str(p) for p in roots], [str(p) for p in forced], device)
    adj = np.array([[0, -1], [-1, 0]], dtype=np.int8)
    on = adj != 0
    P, K = np.ones(2, np.float32), np.ones(2, np.float32)
    T = np.where(on, T_HILL, 1.0).astype(np.float32)
    nh = np.where(on, N_HILL, 1.0).astype(np.float32)
    F = np.where(on, F_HILL, 1.0).astype(np.float32)
    scc = decompose_grn(adj, P, K, T, nh, F).sccs[0]
    batch = scc_batch(scc, np.ones(2, np.float32), device)
    with torch.no_grad():
        out = root(batch)
        k = int(decode_slots(out)[0].sum().item())
        Pd, Kd, xmax = batch["P"].double(), batch["K"].double(), batch["xmax"].double()
        Td, nhd, Fd = batch["T"].double(), batch["nh"].double(), batch["F"].double()
        x = decode_position(out["pos"].double(), xmax.unsqueeze(1))
        path = [x[0].cpu().numpy()]
        for _ in range(steps):
            x = newton_refine(x, Pd, Kd, xmax, batch["adj"], Td, nhd, Fd, batch["node_mask"], 1)
            path.append(x[0].cpu().numpy())
        order = out["exist_logit"].float()[0].argsort(descending=True).tolist()
        stab = out["stab_logit"].float().argmax(-1)[0].cpu().numpy()
    path = np.stack(path, axis=1)                                           # [K, steps + 1, 2]
    xmax_np = batch["xmax"][0].cpu().numpy().astype(np.float64)
    final = np.where(np.isfinite(path[:, -1]), path[:, -1], 0.5 * xmax_np[None])
    picked, dups = [], []
    for s in order:
        if len(picked) == k:
            break
        lx = np.log10(np.clip(final[s], 1e-30, None))
        if any(np.max(np.abs(lx - ly)) < DEDUP_TOL for _, ly in picked):
            dups.append((s, lx))
        else:
            picked.append((s, lx))
    picked += dups[:k - len(picked)]
    idx = [s for s, _ in picked]
    return path[idx], stab[idx], k, xmax_np


# ---------------------------------------------------------------------------
# 4. fig1: overview (183 mm x 58 mm)
# ---------------------------------------------------------------------------
def overview():
    FH = 58.0
    fig = plt.figure(figsize=(FW * MM, FH * MM))

    # a: network, SCCs, condensation DAG
    letter_mm(fig, FH, 0.0, FH, "a")
    ax = mm_axes(fig, FH, 3.0, 1.0, 56.0, 54.0)
    title(ax, 0, 54.0, "Decompose into SCCs", fs=7.0)
    box(ax, 27.5, 47.0, 53.0, 5.2, face=PANEL, edge_color="none", r=1.2, z=0)
    ax.text(27.5, 47.0, r"$\dot x_i = P_i \prod_{j \to i} H_{ji}(x_j) - K_i\, x_i$",
            fontsize=5.8, color=INK, ha="center", va="center")
    for cx, face, txt, col in ((13.5, TINT_ROOT, "SCC A (root)", ROOT_EDGE),
                               (41.5, TINT_FORCED, "SCC B (forced)", FORCED_EDGE)):
        ax.add_patch(FancyBboxPatch((cx - 12.0, 18.0), 24.0, 21.0, boxstyle="round,pad=0,rounding_size=5.0",
                                    facecolor=face, edgecolor=col, lw=0.45, ls=(0, (2, 1.5)), zorder=0))
        ax.text(cx, 40.2, txt, fontsize=5.8, fontweight="bold", color=col, ha="center", va="bottom")
    pos = {1: (13.5, 34.2), 2: (7.2, 23.2), 3: (19.8, 23.2), 4: (41.5, 34.2), 5: (35.2, 23.2), 6: (47.8, 23.2)}
    for k, p in pos.items():
        node(ax, p, str(k), edge=ROOT_EDGE if k <= 3 else FORCED_EDGE, lw=0.75)
    for s, t, sg, rd in ((1, 2, +1, 0.16), (2, 3, -1, 0.16), (3, 1, -1, 0.16),
                         (4, 5, -1, 0.30), (5, 4, -1, 0.30), (5, 6, +1, -0.16), (6, 4, +1, 0.16)):
        edge(ax, pos[s], pos[t], sg, rad=rd)
    edge(ax, pos[1], pos[4], +1, color=INK, lw=0.8)
    edge(ax, pos[3], pos[5], -1, color=INK, lw=0.8)
    for cx in (13.5, 41.5):
        ax.plot([cx, cx], [17.5, 11.8], color=LIGHT, lw=0.75, ls=(0, (1.5, 1.5)), zorder=0)
    node(ax, (13.5, 7.6), "A", r=3.5, face=TINT_ROOT, edge=ROOT_EDGE, fs=6.5, lw=0.8)
    node(ax, (41.5, 7.6), "B", r=3.5, face=TINT_FORCED, edge=FORCED_EDGE, fs=6.5, lw=0.8)
    edge(ax, (13.5, 7.6), (41.5, 7.6), +1, r=3.5, color=INK, lw=0.8)
    ax.text(27.5, 1.0, "condensation DAG", fontsize=5.5, color=INK2, ha="center", va="bottom")

    # b: inference along the DAG
    letter_mm(fig, FH, 61.5, FH, "b")
    ax = mm_axes(fig, FH, 64.0, 1.0, 63.0, 54.0)
    title(ax, 0, 54.0, "Infer along the DAG", fs=7.0)
    card(ax, (31.5, 45.2), 34.0, 6.4, "RootNet on root SCC A", face=TINT_ROOT, edge_color=ROOT_EDGE, fs=6.0,
         color=ROOT_EDGE, lw=0.7)
    xs = (10.5, 31.5, 52.5)
    for i, (xc, kind) in enumerate(zip(xs, ("stable", "saddle", "stable"))):
        ax.plot([31.5, xc], [42.0, 36.8], color=LIGHT, lw=0.7, zorder=1)
        fp_dot(ax, (xc, 35.2), kind, r=1.45, color=ROOT_EDGE)
        ax.text(xc + 2.2, 35.2, f"$a_{i + 1}$", fontsize=6.0, color=INK, va="center")
        arrow(ax, (xc, 33.4), (xc, 27.4), color=INK2, lw=0.7)
    box(ax, 42.0, 30.4, 17.5, 3.6, face="white", edge_color="none", r=0.5, z=2)
    ax.text(33.2, 30.4, "forcing $u(a_i)$", fontsize=5.5, color=INK2, ha="left", va="center", zorder=3)
    for xc, kinds in zip(xs, (("stable",), ("stable", "saddle", "stable"), ("stable",))):
        card(ax, (xc, 21.8), 19.0, 10.2, "", face=TINT_FORCED, edge_color=FORCED_EDGE, lw=0.65)
        ax.text(xc, 24.6, "ForcedNet on B", fontsize=5.5, fontweight="bold", color=FORCED_EDGE, ha="center",
                va="center")
        for j, kind in enumerate(kinds):
            fp_dot(ax, (xc + 3.4 * (j - (len(kinds) - 1) / 2), 20.0), kind, r=1.1, color=FORCED_EDGE)
        ax.text(xc, 15.6, f"$k_B = {len(kinds)}$", fontsize=5.8, color=INK, ha="center", va="top")
    box(ax, 31.5, 8.2, 54.0, 5.6, face=PANEL, edge_color=BORDER, r=1.2, lw=0.5)
    ax.text(31.5, 8.2, r"$N = \sum_i\, k_B(u(a_i)) = 1 + 3 + 1 = 5$", fontsize=6.3, color=INK,
            ha="center", va="center")
    ax.text(31.5, 2.2, "global stability: union of the SCC-block eigenvalues", fontsize=5.3, color=INK2,
            ha="center", va="center")

    # c: exact count against network size
    letter_mm(fig, FH, 130.0, FH, "c")
    ax = fig.add_axes([140.0 / FW, 9.5 / FH, 28.0 / FW, 39.0 / FH])
    rows = read("main.csv")
    if rows is None:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "run paper/results.py", ha="center", va="center", fontsize=6, color=INK2,
                transform=ax.transAxes)
    else:
        tab = {(r["method"], int(r["R"]), r["set"], r["metric"]): (fl(r["value"]), fl(r["lo"]), fl(r["hi"]))
               for r in rows}
        nan3 = (float("nan"),) * 3
        ax.axvspan(5.6, 6.4, color=SHADE, lw=0, zorder=0)
        ax.text(6.0, 0.03, "train", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=5.5, color=INK2)
        for m, color, ls, mk, label in (
            ("majority", NEUTRAL, (0, (3, 2)), None, "Always 1"),
            ("whole", COLOR["whole"], "-", "^", "Whole GNN"),
            ("v2", COLOR["v2"], "-", "o", "Ours"),
        ):
            v, lo, hi = (np.array(c, dtype=float) for c in zip(*[tab.get((m, 0, f"g{g}", "count"), nan3)
                                                                  for g in GENES]))
            if m != "majority":
                ax.fill_between(GENES, lo, hi, color=color, alpha=0.16, lw=0, zorder=1)
            ax.plot(GENES, v, color=color, ls=ls, lw=1.1, marker=mk, ms=2.9, mec="white", mew=0.4, zorder=3)
            ax.text(12.4, v[-1], label, color=INK2 if m == "majority" else color, fontsize=5.8, va="center",
                    ha="left", clip_on=False)
        ax.set_xticks(GENES)
        ax.set_xlim(5.6, 12.3)
        ax.set_ylim(-0.02, 1.02)
        ax.set_yticks([0, 0.5, 1.0])
        ax.yaxis.grid(True, color=GRID, lw=0.45)
        ax.set_axisbelow(True)
        ax.set_xlabel("Genes in the network")
        ax.set_ylabel("Exact count ($R = 0$)")
        ax.set_title("Unseen network sizes", loc="left", fontsize=7.0, fontweight="bold")
    save(fig, "fig1_overview")


# ---------------------------------------------------------------------------
# 5. fig2: architecture, training, deferral, Newton polish (183 mm x 117 mm)
# ---------------------------------------------------------------------------
def root_row(ax, rc):
    title(ax, 0, 34.6, "RootNet: the fixed-point set of a root SCC", color=ROOT_EDGE)
    for x0, face, ec, ls, txt in ((104.0, TINT_ROOT, ROOT_EDGE, "-", "RootNet weights"),
                                  (124.0, TINT_FORCED, FORCED_EDGE, "-", "ForcedNet weights"),
                                  (147.0, TINT_ROOT, ROOT_EDGE, FROZEN, "frozen in ForcedNet")):
        box(ax, x0 + 1.5, 33.4, 3.0, 2.2, face=face, edge_color=ec, lw=0.55, r=0.4, ls=ls)
        ax.text(x0 + 3.8, 33.4, txt, fontsize=5.0, color=INK2, va="center")

    widths = (25.0, 28.0, 22.0, 28.0, 29.0, 29.0)
    xs = layout(widths)
    kw = dict(face=TINT_ROOT, edge_color=ROOT_EDGE)

    c = block(ax, xs[0], widths[0], "Input SCC", ("genes: $P, K, x_{\\max}$", "edges: sign, $T, n, F$"),
              edge_color=BORDER, head_color=INK)
    mini_scc_graph(ax, c, CY + 0.3, edge_col=ROOT_EDGE, r=1.5, dx=4.6, dy=2.8)

    c = block(ax, xs[1], widths[1], "Edge-conditioned MPNN",
              ("node and pair encoders", f"{rc['n_gnn_layers']} layers, both directions"), **kw)
    pts = [(c - 6.0, CY + 1.6), (c, CY - 2.4), (c + 6.0, CY + 1.6)]
    for p in pts:
        node(ax, p, "", r=1.4, face="white", edge=ROOT_EDGE, lw=0.65, z=4)
    edge(ax, pts[0], pts[1], +1, rad=0.25, r=1.4, color=ROOT_EDGE, lw=0.6, scale=0.7, z=3)
    edge(ax, pts[2], pts[1], +1, rad=-0.25, r=1.4, color=ROOT_EDGE, lw=0.6, scale=0.7, z=3)
    edge(ax, pts[0], pts[2], +1, rad=0.15, r=1.4, color=INK2, lw=0.5, scale=0.65, z=3)

    c = block(ax, xs[2], widths[2], "Self-attention",
              (f"{rc['n_attn_layers']} layer: gene states $h$", "graph readout $z$"), **kw)
    mini_matrix(ax, c, CY + 0.2, size=7.0)

    c = block(ax, xs[3], widths[3], "Slot decoder",
              (f"{rc['max_fp']} queries + $z$, {rc['n_dec_layers']} layers", "attend to $[z;\\, h]$"), **kw)
    mini_slots(ax, c, CY + 0.2, w=14.0, h=6.6)

    c = block(ax, xs[4], widths[4], "Slot heads", (), **kw)
    for y, txt in ((20.3, "existence $p_{\\mathrm{ex}}$"), (17.4, f"stability ({NUM_STABILITY} classes)"),
                   (14.5, "position $\\hat x$ per gene"), (11.6, "char. polynomial (loss)")):
        row_box(ax, c, y, 25.0, txt, MID_ROOT)

    c = block(ax, xs[5], widths[5], "Odd-count head",
              ("$k$ = argmax over odd counts", "keep the $k$ most likely slots"), face="white",
              edge_color=ROOT_EDGE)
    mini_hist(ax, c - 5.5, CY - 0.2, w=10.5, h=7.0, col=ROOT_EDGE)
    for y, kind in ((CY + 2.6, "stable"), (CY + 0.1, "saddle"), (CY - 2.4, "stable")):
        fp_dot(ax, (c + 8.5, y), kind, r=0.95, color=ROOT_EDGE, z=4)
    chain(ax, xs, widths, ROOT_EDGE)


def forced_row(ax, fc):
    title(ax, 0, 34.6, "ForcedNet: an SCC under constant forcing $u$ from its parents' fixed points",
          color=FORCED_EDGE)
    widths = (26.0, 25.0, 26.0, 29.0, 27.0, 27.0)
    xs = layout(widths)
    frozen = dict(face=TINT_ROOT, edge_color=ROOT_EDGE, ls=FROZEN)
    plum = dict(face=TINT_FORCED, edge_color=FORCED_EDGE)

    c0 = block(ax, xs[0], widths[0], "Parent forcing",
               ("SCC sees $P\\cdot u$ (forced frame)", f"$\\leq${fc['max_ports']} ports, largest $|\\log u|$"),
               edge_color=BORDER, head_color=INK)
    node(ax, (c0 - 8.0, CY + 0.4), "$x^*$", r=2.3, face=TINT_ROOT, edge=ROOT_EDGE, fs=5.2, lw=0.7, z=4)
    node(ax, (c0 - 0.5, CY + 2.6), "", r=1.4, face=TINT_FORCED, edge=FORCED_EDGE, lw=0.7, z=4)
    node(ax, (c0 - 0.5, CY - 1.8), "", r=1.4, face=TINT_FORCED, edge=FORCED_EDGE, lw=0.7, z=4)
    edge(ax, (c0 - 8.0, CY + 0.4), (c0 - 0.5, CY + 2.6), +1, rad=0.12, r=2.3, rq=1.4, color=INK, lw=0.65,
         scale=0.75)
    edge(ax, (c0 - 8.0, CY + 0.4), (c0 - 0.5, CY - 1.8), -1, rad=-0.12, r=2.3, rq=1.4, color=INK, lw=0.65,
         scale=0.75)
    ax.text(c0 + 7.2, CY + 0.4, "$u = \\prod H(x^*)$", fontsize=5.0, color=FORCED_EDGE, ha="center",
            va="center")

    c = block(ax, xs[1], widths[1], "Frozen RootNet", ("weights not trained",), head_color=ROOT_EDGE, **frozen)
    row_box(ax, c, CY + 2.2, 22.0, "encoder: $h^0, e^0, z^0$", MID_ROOT)
    row_box(ax, c, CY - 1.4, 22.0, "slots: portrait of the SCC", MID_ROOT)

    c2 = block(ax, xs[2], widths[2], "Ports $\\Phi_\\psi$, pooling $A_\\eta$",
               ("$m_k = \\Phi_\\psi(u_k, z^0, h^0_{g_k})$", "$M$ = DeepSets mean of $m_k$"), **plum)
    for dy in (2.6, 0.0, -2.6):
        arrow(ax, (c2 - 9.5, CY + 0.2 + dy), (c2 - 0.6, CY + 0.2), color=FORCED_EDGE, lw=0.55)
    node(ax, (c2 + 2.0, CY + 0.2), "$A_\\eta$", r=2.4, face="white", edge=FORCED_EDGE, fs=5.2, lw=0.7, z=4)
    ax.text(c2 + 5.0, CY + 0.2, "$\\rightarrow M$", fontsize=5.2, color=INK, ha="left", va="center")

    c = block(ax, xs[3], widths[3], "Conditioner $U_\\omega$",
              (f"then {fc['n_u_layers']} MPNN layers on $e^0$", "$z = \\mathrm{LN}(z^0 + \\mathrm{MLP}[z^0, \\bar h])$"),
              **plum)
    row_box(ax, c, CY + 2.2, 26.0, "$h^0 + W[M;\\, \\mathrm{portrait}]$", MID_FORCED)
    row_box(ax, c, CY - 1.4, 26.0, "ports: $\\gamma(M) \\odot h + \\beta(M)$", MID_FORCED)

    c = block(ax, xs[4], widths[4], "Frozen decoder, heads",
              ("slots from $(z, h)$", "$p_{\\mathrm{ex}}$, stability, $\\hat x$"), head_color=ROOT_EDGE, **frozen)
    mini_slots(ax, c, CY + 0.2, w=13.0, h=6.6)

    c = block(ax, xs[5], widths[5], "Forcing count head",
              (f"counts 0 to {MAX_COUNT_FORCED}, odd argmax", "from $p_{\\mathrm{ex}}$, $z$, $u$, Thomas class"),
              face="white",
              edge_color=FORCED_EDGE)
    mini_hist(ax, c - 5.5, CY - 0.2, w=10.5, h=7.0, col=FORCED_EDGE, heights=(0.82, 0.30, 0.14, 0.05))
    fp_dot(ax, (c + 8.5, CY + 0.1), "stable", r=1.05, color=FORCED_EDGE, z=4)
    chain(ax, xs, widths, FORCED_EDGE)

    # the forcing u_k also enters the port messages directly
    span = c2 - c0
    arrow(ax, (c0, 27.3), (c2 - 3.0, 27.3), color=FORCED_EDGE, lw=0.6, rad=-0.09)
    ax.text((c0 + c2 - 3.0) / 2, 27.3 + 0.045 * (span - 3.0) + 0.3, "$u_k$", fontsize=5.2, color=FORCED_EDGE,
            ha="center", va="bottom")


def training_panel(ax, rc, fc):
    title(ax, 0, 38.0, "Training", fs=7.0)
    n_a, n_d = corpus_size("corpusA", "s"), corpus_size("corpusD", "branch")
    root_samples = rc["epochs"] * rc["steps_per_epoch"] * rc["batch_size"]
    forced_samples = fc["epochs"] * fc["steps_per_epoch"] * fc["batch_size"]

    box(ax, 19.0, 28.5, 38.0, 8.6, face=PANEL, edge_color=BORDER, lw=0.5)
    mini_scc_graph(ax, 5.4, 28.3, edge_col=ROOT_EDGE, r=0.9, dx=2.4, dy=1.6)
    ax.text(10.2, 30.0, "Corpus A" + (f": {millions(n_a)} samples" if n_a else ""), fontsize=5.2,
            fontweight="bold", color=INK, ha="left", va="center")
    ax.text(10.2, 26.8, "SCCs of 2-6 genes, solver labels", fontsize=5.0, color=INK2, ha="left", va="center")
    card(ax, (50.5, 28.5), 15.0, 7.4, f"RootNet\n{millions(root_samples)} draws", face=TINT_ROOT,
         edge_color=ROOT_EDGE, fs=5.2, color=ROOT_EDGE, lw=0.7)
    arrow(ax, (38.5, 28.5), (42.6, 28.5), color=ROOT_EDGE)

    box(ax, 19.0, 15.5, 38.0, 8.6, face=PANEL, edge_color=BORDER, lw=0.5)
    node(ax, (3.6, 15.5), "A", r=1.7, face=TINT_ROOT, edge=ROOT_EDGE, fs=5.0, lw=0.6, z=4)
    node(ax, (8.4, 15.5), "B", r=1.7, face=TINT_FORCED, edge=FORCED_EDGE, fs=5.0, lw=0.6, z=4)
    edge(ax, (3.6, 15.5), (8.4, 15.5), +1, r=1.7, color=INK, lw=0.6, scale=0.65)
    ax.text(11.2, 17.0, "Corpus D" + (f": {millions(n_d)} branches" if n_d else ""), fontsize=5.2,
            fontweight="bold", color=INK, ha="left", va="center")
    ax.text(11.2, 13.8, "forced SCCs of 3+3, 2+4, 4+2", fontsize=5.0, color=INK2, ha="left", va="center")
    card(ax, (50.5, 15.5), 15.0, 7.4, f"ForcedNet\n{millions(forced_samples)} draws", face=TINT_FORCED,
         edge_color=FORCED_EDGE, fs=5.2, color=FORCED_EDGE, lw=0.7)
    arrow(ax, (38.5, 15.5), (42.6, 15.5), color=FORCED_EDGE)
    arrow(ax, (50.5, 24.6), (50.5, 19.4), color=ROOT_EDGE, ls=(0, (2, 1.5)))
    ax.text(51.6, 22.0, "frozen", fontsize=5.0, color=ROOT_EDGE, ha="left", va="center")

    for y, txt in ((8.0, "set loss: slots matched to the labels (Hungarian);"),
                   (5.2, "existence, position, stability, count terms"),
                   (2.4, f"{N_SEEDS} seeds: slots matched to seed 0 and averaged")):
        ax.text(0, y, txt, fontsize=5.0, color=INK2, ha="left", va="center")


def deferral_panel(ax):
    title(ax, 0, 38.0, "Risk-controlled deferral", fs=7.0)
    box(ax, 15.0, 21.0, 29.0, 15.0, face="white", edge_color=BORDER, lw=0.55)
    ax.text(15.0, 27.6, "confidence $c = \\prod_i\\, p(\\hat k_i)$", fontsize=5.2, color=INK, ha="center", va="top")
    xs_d = np.linspace(3.0, 27.0, 80)
    ys_d = 15.5 + 7.0 * np.exp(-0.5 * ((xs_d - 20.5) / 4.2) ** 2) + 2.2 * np.exp(-0.5 * ((xs_d - 9.5) / 2.8) ** 2)
    tau_x = 14.8
    ax.fill_between(xs_d[xs_d < tau_x], 15.5, ys_d[xs_d < tau_x], color=PANEL, edgecolor="none", zorder=2)
    ax.fill_between(xs_d[xs_d >= tau_x], 15.5, ys_d[xs_d >= tau_x], color=TINT_ROOT, edgecolor="none", zorder=2)
    ax.plot(xs_d, ys_d, color=INK2, lw=0.65, zorder=3)
    ax.plot([tau_x, tau_x], [15.0, 23.5], color=INK, lw=0.85, ls=(0, (2, 1.2)), zorder=4)
    ax.text(tau_x, 14.6, "$\\hat\\tau$", fontsize=5.5, color=INK, ha="center", va="top")

    card(ax, (49.5, 25.0), 17.0, 6.4, "Answer\n(networks)", face=TINT_ROOT, edge_color=ROOT_EDGE, fs=5.2,
         color=ROOT_EDGE, lw=0.7)
    card(ax, (49.5, 16.0), 17.0, 6.4, "Defer\n(Newton solver)", face=PANEL, edge_color=INK2, fs=5.2, color=INK,
         lw=0.6)
    arrow(ax, (29.8, 23.0), (40.8, 25.0), color=ROOT_EDGE, lw=0.75)
    arrow(ax, (29.8, 19.0), (40.8, 16.0), color=INK2, lw=0.75)
    ax.text(35.3, 24.7, "$c \\geq \\hat\\tau$", fontsize=5.0, color=ROOT_EDGE, ha="center", va="bottom")
    ax.text(35.3, 16.6, "$c < \\hat\\tau$", fontsize=5.0, color=INK2, ha="center", va="top")

    ax.text(0, 9.0, "product over SCC calls $i$ of the probability", fontsize=5.0, color=INK2, va="center")
    ax.text(0, 6.2, "of the decoded count; $\\hat\\tau$ per network size by", fontsize=5.0, color=INK2, va="center")
    ax.text(0, 2.6, "Learn then Test: $P(\\mathrm{error\\ among\\ answered} > \\alpha) \\leq \\delta$", fontsize=5.0,
            color=INK, va="center")


def newton_panel(fig, fh):
    ax = fig.add_axes([139.5 / FW, 7.5 / fh, 40.5 / FW, 26.5 / fh])
    pred = toggle_prediction()
    fps = toggle_fixed_points()
    pts = [np.array([[x, y] for x, y, _ in fps])]
    if pred is not None:
        paths, stab, k, xmax = pred
        pts.append(paths.reshape(-1, 2))
        print(f"fig2e: count head k = {k}; predicted classes {stab.tolist()}; end points "
              f"{np.round(paths[:, -1], 4).tolist()}; exact {[(round(x, 4), round(y, 4), s) for x, y, s in fps]}")
    else:
        xmax = np.array([1.05, 1.05])
        print("fig2e: release files missing; only the exact fixed points are drawn")
    allp = np.concatenate(pts)
    lo = max(1e-4, 10.0 ** (np.floor(2.0 * np.log10(0.7 * allp[allp > 0].min())) / 2.0))
    hi = 1.6

    s = np.logspace(np.log10(lo) - 0.5, np.log10(hi) + 0.2, 600)
    ax.plot(hill(s), s, color=NEUTRAL, lw=0.7, zorder=1)
    ax.plot(s, hill(s), color=NEUTRAL, lw=0.7, ls=(0, (3, 1.5)), zorder=1)
    ax.axvline(xmax[0], color=LIGHT, lw=0.6, ls=(0, (1.5, 1.5)), zorder=0)
    ax.axhline(xmax[1], color=LIGHT, lw=0.6, ls=(0, (1.5, 1.5)), zorder=0)
    ax.text(xmax[0] * 1.04, hi * 0.92, "$x_{\\max}$", fontsize=5.0, color=INK2, ha="left", va="top")
    if pred is not None:
        for p in paths:
            ax.plot(p[:, 0], p[:, 1], color=COLOR["v2"], lw=0.6, marker=".", ms=1.8, zorder=3)
            ax.plot(p[0, 0], p[0, 1], marker="o", ms=3.3, mfc="white", mec=COLOR["v2"], mew=0.7, zorder=4)
    for x, y, kind in fps:
        if kind == "saddle":
            ax.plot(x, y, marker="o", ms=4.0, fillstyle="left", mfc=INK, mfcalt="white", mec=INK, mew=0.6, zorder=5)
        else:
            ax.plot(x, y, marker="o", ms=4.0, mfc=INK, mec=INK, zorder=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ticks = [10.0 ** e for e in range(int(np.ceil(np.log10(lo))), 1)]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Gene 1")
    ax.set_ylabel("Gene 2")
    ax.set_title(f"Newton polish, $R = {R_STEPS}$", loc="left", fontsize=7.0, fontweight="bold")
    handles = [
        Line2D([], [], ls="none", marker="o", ms=3.5, mfc=INK, mec=INK),
        Line2D([], [], ls="none", marker="o", ms=3.5, fillstyle="left", mfc=INK, mfcalt="white", mec=INK),
        Line2D([], [], ls="none", marker="o", ms=3.3, mfc="white", mec=COLOR["v2"]),
        Line2D([], [], color=COLOR["v2"], lw=0.6, marker=".", ms=1.8),
        Line2D([], [], color=NEUTRAL, lw=0.7),
    ]
    ax.legend(handles, ["stable", "saddle", "ensemble slot ($R = 0$)", "Newton iterates", "nullclines"],
              loc="lower left", fontsize=5.0, handlelength=1.2, handletextpad=0.3, borderaxespad=0.3,
              labelspacing=0.2)


def architecture():
    FH = 117.0
    fig = plt.figure(figsize=(FW * MM, FH * MM))
    rc, fc = release_config()

    letter_mm(fig, FH, 0.0, 116.3, "a")
    root_row(mm_axes(fig, FH, 3.0, 81.0, ROW_TOTAL, 35.0), rc)
    letter_mm(fig, FH, 0.0, 77.3, "b")
    forced_row(mm_axes(fig, FH, 3.0, 42.0, ROW_TOTAL, 35.0), fc)

    letter_mm(fig, FH, 0.0, 39.3, "c")
    training_panel(mm_axes(fig, FH, 3.0, 1.0, 58.0, 38.0), rc, fc)
    letter_mm(fig, FH, 64.0, 39.3, "d")
    deferral_panel(mm_axes(fig, FH, 67.0, 1.0, 58.0, 38.0))
    letter_mm(fig, FH, 128.0, 39.3, "e")
    newton_panel(fig, FH)
    save(fig, "fig2_architecture")


def main():
    style()
    overview()
    architecture()


if __name__ == "__main__":
    main()