"""Method figures of the paper drawn in millimetre coordinates (183 mm double-column width, sans-serif
4.8-7 pt, lowercase bold 8 pt panel letters), into paper/figures/fig1_overview.{pdf,png} and
paper/figures/fig2_architecture.{pdf,png}.

    PYTHONPATH=$REPO python paper/schematics.py

Visual language shared by both figures: fixed points are balls on a landscape (filled ball in a valley:
stable; open ball on a ridge: saddle); RootNet is blue, ForcedNet green, frozen RootNet weights a dashed
blue outline with a lock.

fig1  a  a GRN split into feedback modules (SCCs); the condensation is a DAG
      b  RootNet predicts the fixed points of the root module
      c  ForcedNet predicts the downstream module's fixed points once per upstream state; the count
         of the whole network is the sum over branches
      d  exact count against network size (paper/results/main.csv)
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

from figures import ALWAYS, FULL, GENES, GRID, INK, INK2, MM, OURS, RULE, SHADE, WHOLE, fl, read, save, style
from data import NUM_STABILITY
from model import MAX_COUNT_FORCED

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, ArrowStyle, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

FW = FULL / MM                                       # 183.0 mm
ROOT, ROOT_MID, ROOT_TINT = OURS, "#92C5DE", "#EAF2FA"
FORCED, FORCED_MID, FORCED_TINT = "#1B7837", "#A6DBA0", "#EAF5E8"
PAPER = "#F4F4F4"
DEFER = "#E0E0E0"
NULLCLINE = "#9E9E9E"
FROZEN = (0, (2.5, 1.5))
R_GENE = 2.3
ROW_W = 179.0
STAGE_X = (14.0, 44.0, 72.5, 100.0, 130.5, 162.0)     # stage centres of an architecture row
STAGE_EDGES = (29.0, 58.5, 86.0, 115.0, 146.5)        # chevrons between stages
CY = 20.0                                             # illustration height of an architecture row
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


def title(ax, x, y, s, fs=6.8, color=INK):
    ax.text(x, y, s, fontsize=fs, fontweight="bold", color=color, ha="left", va="top")


def rot(v, ang):
    c, s = np.cos(ang), np.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def head(sign, scale=1.0):
    if sign > 0:
        return ArrowStyle("-|>", head_length=0.28 * scale, head_width=0.16 * scale)
    return ArrowStyle("-[", widthB=0.34 * scale, lengthB=0.0)


def node(ax, xy, label="", r=R_GENE, face="white", edge=INK, fs=5.5, lw=0.7, z=3, color=INK):
    ax.add_patch(Circle(xy, r, facecolor=face, edgecolor=edge, lw=lw, zorder=z))
    if label:
        ax.text(xy[0], xy[1], label, ha="center", va="center", fontsize=fs, color=color, zorder=z + 1)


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


def arrow(ax, p, q, color=INK2, lw=0.7, rad=0.0, ls="-", z=2, scale=1.0):
    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle=head(1, scale=scale), mutation_scale=10, lw=lw, color=color, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z,
    ))


def box(ax, x, y, w, h, face="white", edge_color="none", lw=0.55, r=1.4, z=1, ls="-"):
    """Rounded rectangle centred at (x, y)."""
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=face, edgecolor=edge_color, lw=lw, linestyle=ls, zorder=z,
    ))


def chip(ax, xy, w, h, text, face, color="white", edge_color="none", fs=5.5, bold=True, lw=0.6, r=1.2, z=3,
         ls="-", rotation=0):
    """Filled rounded label: a network, a data set or an outcome."""
    box(ax, xy[0], xy[1], w, h, face=face, edge_color=edge_color, lw=lw, r=r, z=z, ls=ls)
    if text:
        ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=fs, color=color, zorder=z + 1,
                fontweight="bold" if bold else "normal", linespacing=1.2, rotation=rotation)


def ball(ax, xy, kind, r=1.0, color=INK, z=5):
    """Fixed point: filled ball for stable, open ball for a saddle."""
    if kind == "stable":
        ax.add_patch(Circle(xy, r, facecolor=color, edgecolor="white", lw=0.35, zorder=z))
    else:
        ax.add_patch(Circle(xy, r, facecolor="white", edgecolor=color, lw=0.7, zorder=z))


def landscape(ax, x0, w, y0, h, kinds, color, tint, r=1.0, labels=None, fs=5.5, lw=0.8):
    """Illustrative landscape with one valley per stable point and one ridge per saddle, in the order
    given; each fixed point is a ball resting on its extremum."""
    n = len(kinds)
    ks = np.linspace(0.0, 1.0, n + 2)
    kv = np.array([1.0] + [0.0 if k == "stable" else 0.6 for k in kinds] + [1.0])
    s = np.linspace(0.0, 1.0, 300)
    i = np.clip(np.searchsorted(ks, s, side="right") - 1, 0, n)
    t = (s - ks[i]) / (ks[i + 1] - ks[i])
    v = kv[i] + (kv[i + 1] - kv[i]) * (1.0 - np.cos(np.pi * t)) / 2.0
    X, Y = x0 + w * s, y0 + h * v
    ax.fill_between(X, y0 - 0.6, Y, color=tint, lw=0, zorder=1)
    ax.plot(X, Y, color=color, lw=lw, zorder=2)
    for j, kind in enumerate(kinds):
        xb, yb = x0 + w * ks[j + 1], y0 + h * kv[j + 1] + r
        ball(ax, (xb, yb), kind, r=r, color=color)
        if labels:
            ax.text(xb, y0 - 1.0, labels[j], fontsize=fs, color=INK, ha="center", va="top")


def tri_graph(ax, cx, cy, dx, dy, r, color, face="white", lw=0.6, ecolor=INK2, scale=0.7, signs=(1, -1, -1), z=4):
    """Three-gene feedback loop centred at (cx, cy)."""
    pts = [(cx, cy + dy), (cx - dx, cy - 0.75 * dy), (cx + dx, cy - 0.75 * dy)]
    for p in pts:
        node(ax, p, "", r=r, face=face, edge=color, lw=lw, z=z)
    for (a, b), sg in zip(((0, 1), (1, 2), (2, 0)), signs):
        edge(ax, pts[a], pts[b], sg, rad=0.18, r=r, color=ecolor, lw=0.5, scale=scale, z=z - 1)
    return pts


def lock(ax, x, y, s=1.0, color=ROOT, z=7):
    """Padlock: frozen weights."""
    ax.add_patch(Arc((x, y + 0.9 * s), 1.6 * s, 2.2 * s, theta1=0, theta2=180, color=color, lw=0.7, zorder=z))
    ax.add_patch(FancyBboxPatch((x - 1.2 * s, y - 1.0 * s), 2.4 * s, 1.9 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.3 * s}", facecolor=color, edgecolor=color,
                                lw=0.4, zorder=z))


def attention(ax, cx, cy, size, color):
    """Attention weights between four genes."""
    shades = (ROOT_TINT, "#C6DBEF", "#6BAED6", color)
    weights = np.array([[3, 1, 2, 0], [1, 3, 1, 2], [2, 0, 3, 1], [0, 2, 1, 3]])
    n = weights.shape[0]
    cell = size / n
    x0, y0 = cx - size / 2, cy - size / 2
    for i in range(n):
        for j in range(n):
            ax.add_patch(Rectangle((x0 + j * cell, y0 + (n - 1 - i) * cell), cell, cell,
                                   facecolor=shades[weights[i, j]], edgecolor="white", lw=0.4, zorder=3))


def slots(ax, cx, cy, w, n, kept, color, mid, h=1.7, gap=0.7):
    """Stack of n slot queries; the kept ones filled."""
    y0 = cy - (n * h + (n - 1) * gap) / 2
    for i in range(n):
        ax.add_patch(FancyBboxPatch((cx - w / 2, y0 + i * (h + gap)), w, h, boxstyle="round,pad=0,rounding_size=0.5",
                                    facecolor=color if i in kept else "white", edgecolor=color if i in kept else mid,
                                    lw=0.5, zorder=4))


def count_bars(ax, cx, cy, w, h, heights, labels, color, mid):
    """Probability over counts with the argmax highlighted."""
    n = len(heights)
    step = w / n
    bw = 0.62 * step
    x0 = cx - w / 2
    yb = cy - h / 2 + 1.6
    ax.plot([x0, x0 + w], [yb, yb], color=INK2, lw=0.45, zorder=3)
    top = int(np.argmax(heights))
    for i, (ht, lb) in enumerate(zip(heights, labels)):
        xi = x0 + step * (i + 0.5)
        ax.add_patch(Rectangle((xi - bw / 2, yb), bw, ht * (h - 2.2), facecolor=color if i == top else mid,
                               edgecolor="none", zorder=3))
        ax.text(xi, yb - 0.4, lb, fontsize=4.8, color=INK2, ha="center", va="top", zorder=4)


def stack(ax, cx, cy, w=7.0, h=5.5, z=2):
    """Three offset cards: a training corpus."""
    for k in (2, 1, 0):
        box(ax, cx + 0.8 * k, cy + 0.8 * k, w, h, face="white", edge_color=INK2, lw=0.45, r=0.7, z=z + 2 - k)


def stage_text(ax, cx, label, captions, color):
    ax.text(cx, 9.2, label, fontsize=5.5, fontweight="bold", color=color, ha="center", va="top", zorder=6)
    for i, c in enumerate(captions):
        ax.text(cx, 5.7 - 2.5 * i, c, fontsize=4.8, color=INK2, ha="center", va="top", zorder=6)


def row_frame(ax, tint, color, heading):
    box(ax, ROW_W / 2, 17.0, ROW_W, 33.0, face=tint, r=3.0, z=0)
    title(ax, 0, 37.6, heading, color=color)
    for x in STAGE_EDGES:
        arrow(ax, (x - 1.4, CY), (x + 1.4, CY), color=color, lw=0.8, z=6)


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
# 3. Toggle switch (P = (1, 0.75), K = 1, mutual repression): exact fixed points and the released ensemble's
#    slots. Unequal P breaks the gene-swap symmetry: on a symmetric toggle an equivariant network gives both
#    genes the same state, so every slot lies on the diagonal and Newton converges to the saddle.
# ---------------------------------------------------------------------------
T_HILL, N_HILL, F_HILL = 0.3, 3.0, 0.01
P_TOGGLE = (1.0, 0.75)
R_STEPS = 15


def hill(x, T=T_HILL, n=N_HILL, F=F_HILL):
    r = (np.asarray(x, float) / T) ** n
    return (F * r + 1.0) / (r + 1.0)


def hill_slope(x, h=1e-6):
    return (hill(x * (1 + h)) - hill(x * (1 - h))) / (2 * h * x)


def toggle_fixed_points():
    """(x1, x2, kind) of every fixed point of x1 = P1 h(x2), x2 = P2 h(x1): roots of x - P1 h(P2 h(x)) by
    bisection in log x; eigenvalues -1 +- sqrt(P1 P2 h'(x1) h'(x2))."""
    p1, p2 = P_TOGGLE
    g = lambda x: x - p1 * hill(p2 * hill(x))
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
        y = float(p2 * hill(x))
        lam = -1.0 + np.sqrt(p1 * p2 * hill_slope(x) * hill_slope(y))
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
    P, K = np.array(P_TOGGLE, np.float32), np.ones(2, np.float32)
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
# 4. fig1: overview (183 mm x 64 mm)
# ---------------------------------------------------------------------------
def network_panel(ax):
    title(ax, 0, 53.0, "Split into feedback modules")
    box(ax, 13.0, 37.0, 22.0, 17.0, face=ROOT_TINT, edge_color=ROOT, lw=0.5, r=5.0, z=0)
    box(ax, 27.0, 16.0, 22.0, 17.0, face=FORCED_TINT, edge_color=FORCED, lw=0.5, r=5.0, z=0)
    ax.text(2.0, 46.6, "Module A (root)", fontsize=5.5, fontweight="bold", color=ROOT, ha="left", va="bottom")
    ax.text(38.0, 6.6, "Module B (forced)", fontsize=5.5, fontweight="bold", color=FORCED, ha="right", va="top")
    pos = {1: (13.0, 41.5), 2: (7.5, 32.5), 3: (18.5, 32.5), 4: (27.0, 20.5), 5: (21.5, 11.5), 6: (32.5, 11.5)}
    for k, p in pos.items():
        node(ax, p, str(k), face="white", edge=ROOT if k <= 3 else FORCED, lw=0.75)
    for s, t, sg, rd in ((1, 2, +1, 0.16), (2, 3, -1, 0.16), (3, 1, -1, 0.16),
                         (4, 5, -1, 0.30), (5, 4, -1, 0.30), (5, 6, +1, -0.16), (6, 4, +1, 0.16)):
        edge(ax, pos[s], pos[t], sg, rad=rd)
    edge(ax, pos[3], pos[4], +1, color=INK, lw=0.85)
    edge(ax, pos[2], pos[5], -1, color=INK, lw=0.85)
    edge(ax, (27.5, 45.0), (31.5, 45.0), +1, r=0.0, rq=0.0, lw=0.65)
    ax.text(32.5, 45.0, "activates", fontsize=5.0, color=INK2, ha="left", va="center")
    edge(ax, (27.5, 41.0), (31.5, 41.0), -1, r=0.0, rq=0.0, lw=0.65)
    ax.text(32.5, 41.0, "represses", fontsize=5.0, color=INK2, ha="left", va="center")
    ax.text(0.0, 0.5, "A drives B; no path leads back", fontsize=5.0, color=INK2, ha="left", va="bottom")


def root_panel(ax):
    title(ax, 0, 53.0, "RootNet: states of the root")
    box(ax, 7.5, 41.5, 13.0, 11.0, face=ROOT_TINT, edge_color=ROOT, lw=0.5, r=3.0, z=0)
    tri_graph(ax, 7.5, 41.2, 3.6, 2.4, 1.1, ROOT)
    arrow(ax, (14.6, 41.5), (17.6, 41.5), color=ROOT)
    chip(ax, (25.0, 41.5), 14.0, 6.6, "RootNet", ROOT, fs=6.0)
    ax.text(33.2, 41.5, "$k_A = 3$", fontsize=6.0, color=INK, ha="left", va="center")
    arrow(ax, (25.0, 37.8), (25.0, 31.0), color=ROOT)
    landscape(ax, 3.0, 40.0, 13.0, 14.0, ("stable", "saddle", "stable"), ROOT, ROOT_TINT, r=1.3,
              labels=("$a_1$", "$a_2$", "$a_3$"), fs=6.0)
    ax.text(23.0, 4.0, "2 stable states, 1 saddle", fontsize=5.0, color=INK2, ha="center", va="center")


def forced_panel(ax):
    title(ax, 0, 53.0, "ForcedNet: B under each state of A")
    rows = ((41.0, "stable", ("stable",)), (28.5, "saddle", ("stable", "saddle", "stable")), (16.0, "stable", ("stable",)))
    chip(ax, (19.0, 28.5), 10.0, 38.0, "ForcedNet", FORCED, fs=6.0, rotation=90)
    for i, (yc, kind, out) in enumerate(rows):
        ball(ax, (3.0, yc), kind, r=1.3, color=ROOT)
        ax.text(5.0, yc, f"$a_{i + 1}$", fontsize=5.5, color=INK, ha="left", va="center")
        arrow(ax, (9.0, yc), (13.8, yc), color=INK2)
        arrow(ax, (24.2, yc), (28.0, yc), color=FORCED)
        landscape(ax, 29.0, 14.0, yc - 3.5, 7.0, out, FORCED, FORCED_TINT, r=0.85)
        ax.text(45.0, yc - 0.5, f"$k_B = {len(out)}$", fontsize=5.5, color=INK, ha="left", va="center")
    ax.text(11.4, 42.4, "$u(a_i)$", fontsize=5.0, color=INK2, ha="center", va="bottom")


def sum_band(ax, w):
    box(ax, w / 2, 3.75, w, 7.0, face=PAPER, r=1.5, z=0)
    ax.text(34.0, 3.75, "$N = \\sum_i\\, k_B(u(a_i)) = 1 + 3 + 1 = 5$ fixed points",
            fontsize=6.0, color=INK, ha="center", va="center")
    for x, kind, txt in ((73.0, "stable", "stable"), (86.0, "saddle", "saddle")):
        ball(ax, (x, 3.75), kind, r=1.1, color=INK)
        ax.text(x + 2.0, 3.75, txt, fontsize=5.3, color=INK2, ha="left", va="center")


def count_panel(fig, fh):
    ax = fig.add_axes([157.0 / FW, 14.0 / fh, 24.0 / FW, 44.0 / fh])
    rows = read("main.csv")
    if rows is None:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "run paper/results.py", ha="center", va="center", fontsize=6, color=INK2,
                transform=ax.transAxes)
        return
    tab = {(r["method"], int(r["R"]), r["set"], r["metric"]): (fl(r["value"]), fl(r["lo"]), fl(r["hi"]))
           for r in rows}
    nan3 = (float("nan"),) * 3
    ax.axvspan(5.6, 6.4, color=SHADE, lw=0, zorder=0)
    ax.text(6.0, 0.97, "train", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.0,
            color=INK2)
    for m, color, ls, mk, label, dy, va in (
        ("majority", ALWAYS, (0, (3, 2)), None, "Always 1", -0.06, "top"),
        ("whole", WHOLE, "-", "^", "Whole GNN", 0.06, "bottom"),
        ("v2", OURS, "-", "o", "Ours", 0.06, "bottom"),
    ):
        v, lo, hi = (np.array(c, dtype=float) for c in zip(*[tab.get((m, 0, f"g{g}", "count"), nan3)
                                                              for g in GENES]))
        if m != "majority":
            ax.fill_between(GENES, lo, hi, color=color, alpha=0.18, lw=0, zorder=1)
        ax.plot(GENES, v, color=color, ls=ls, lw=1.1, marker=mk, ms=2.9, mec="white", mew=0.4, zorder=3)
        ax.text(12.2, v[-1] + dy, label, color=INK2 if m == "majority" else color, fontsize=5.5, va=va,
                ha="right", fontweight="bold" if m == "v2" else "normal")
    ax.set_xticks(GENES)
    ax.set_xlim(5.6, 12.4)
    ax.set_ylim(-0.02, 1.02)
    ax.set_yticks([0, 0.5, 1.0])
    ax.yaxis.grid(True, color=GRID, lw=0.45)
    ax.set_axisbelow(True)
    ax.set_xlabel("Genes in the network")
    ax.set_ylabel("Exact count ($R$ = 0)")
    ax.set_title("Unseen network sizes", loc="left", fontsize=6.8, fontweight="bold")


def overview():
    FH = 64.0
    fig = plt.figure(figsize=(FW * MM, FH * MM))
    letter_mm(fig, FH, 0.0, FH - 0.5, "a")
    network_panel(mm_axes(fig, FH, 3.0, 9.0, 40.0, 53.0))
    letter_mm(fig, FH, 43.5, FH - 0.5, "b")
    root_panel(mm_axes(fig, FH, 46.5, 9.0, 46.0, 53.0))
    letter_mm(fig, FH, 93.0, FH - 0.5, "c")
    forced_panel(mm_axes(fig, FH, 96.0, 9.0, 52.0, 53.0))
    sum_band(mm_axes(fig, FH, 46.5, 0.8, 101.5, 7.5), 101.5)
    letter_mm(fig, FH, 150.0, FH - 0.5, "d")
    count_panel(fig, FH)
    save(fig, "fig1_overview")


# ---------------------------------------------------------------------------
# 5. fig2: architecture, training, deferral, Newton polish (183 mm x 124 mm)
# ---------------------------------------------------------------------------
def root_row(ax, rc):
    row_frame(ax, ROOT_TINT, ROOT, "RootNet maps a feedback module to its set of fixed points")
    x = STAGE_X

    box(ax, x[0], CY, 22.0, 15.0, face="white", r=2.0, z=1)
    tri_graph(ax, x[0], CY - 0.6, 6.0, 4.0, 1.8, ROOT, lw=0.7, scale=0.85)
    stage_text(ax, x[0], "Input module", ("genes: $P, K, x_{\\max}$", "edges: sign, $T, n, F$"), ROOT)

    for k, (ox, oy) in enumerate(((2.4, 2.0), (0.0, 0.0), (-2.4, -2.0))):
        box(ax, x[1] + ox, CY + oy, 17.0, 12.0, face="white", edge_color=ROOT if k == 2 else ROOT_MID, lw=0.5,
            r=1.0, z=2 + 3 * k)
    tri_graph(ax, x[1] - 2.4, CY - 2.2, 4.5, 2.8, 1.3, ROOT, z=10)
    ax.text(x[1] + 10.6, CY + 7.6, f"$\\times {rc['n_gnn_layers']}$", fontsize=5.3, color=ROOT, ha="right",
            va="top", zorder=10)
    stage_text(ax, x[1], "Message passing", ("edge-conditioned MPNN", "both edge directions"), ROOT)

    attention(ax, x[2], CY, 11.0, ROOT)
    stage_text(ax, x[2], "Self-attention",
               (f"{rc['n_attn_layers']} layer: gene states $h$", "graph readout $z$"), ROOT)

    slots(ax, x[3], CY, 15.0, 6, (1, 3, 4), ROOT, ROOT_MID)
    stage_text(ax, x[3], "Slot decoder",
               (f"{rc['max_fp']} queries, {rc['n_dec_layers']} layers", "attend to $[z;\\, h]$"), ROOT)

    xs = x[4] - 9.5
    box(ax, xs, CY, 7.0, 2.4, face=ROOT, r=0.6, z=4)
    for y in (CY + 6.0, CY, CY - 6.0):
        ax.plot([xs + 3.6, x[4] - 2.6], [CY, y], color=ROOT_MID, lw=0.55, zorder=3)
    ix = x[4] + 1.0
    ax.add_patch(Rectangle((ix - 3.0, CY + 5.25), 6.0, 1.5, facecolor="white", edgecolor=ROOT, lw=0.45, zorder=4))
    ax.add_patch(Rectangle((ix - 3.0, CY + 5.25), 4.8, 1.5, facecolor=ROOT, edgecolor="none", zorder=5))
    ax.plot([ix - 2.5, ix - 2.5, ix + 2.5], [CY + 2.3, CY - 2.2, CY - 2.2], color=INK2, lw=0.5, zorder=4)
    ax.add_patch(Circle((ix + 0.6, CY + 0.6), 0.6, facecolor=ROOT, edgecolor="none", zorder=5))
    sv = np.linspace(-2.6, 2.6, 40)
    ax.plot(ix + sv, CY - 7.0 + 0.32 * sv ** 2, color=ROOT, lw=0.6, zorder=4)
    ball(ax, (ix, CY - 6.4), "stable", r=0.6, color=ROOT)
    for y, txt in ((CY + 6.0, "exists"), (CY, "position"), (CY - 6.0, "stability")):
        ax.text(ix + 4.0, y, txt, fontsize=4.8, color=INK, ha="left", va="center", zorder=5)
    stage_text(ax, x[4], "Slot heads", (f"$p_{{\\mathrm{{ex}}}}$, $\\hat x$, {NUM_STABILITY} stability classes",
                                        "char. polynomial (loss)"), ROOT)

    count_bars(ax, x[5] - 6.5, CY + 0.5, 11.0, 11.0, (0.22, 0.95, 0.40, 0.12), ("1", "3", "5", "7"), ROOT, ROOT_MID)
    arrow(ax, (x[5] - 0.2, CY), (x[5] + 3.0, CY), color=ROOT, lw=0.65)
    for y, kind in ((CY + 4.0, "stable"), (CY, "saddle"), (CY - 4.0, "stable")):
        ball(ax, (x[5] + 6.0, y), kind, r=1.1, color=ROOT)
    ax.text(x[5] + 8.4, CY, "$k = 3$", fontsize=5.3, color=INK, ha="left", va="center")
    stage_text(ax, x[5], "Odd-count head", ("$k$ = argmax over odd counts", "keep the $k$ likeliest slots"),
               ROOT)


def forced_row(ax, fc):
    row_frame(ax, FORCED_TINT, FORCED, "ForcedNet predicts a module's fixed points under constant input "
                                       "$u$ from upstream")
    x = STAGE_X

    node(ax, (x[0] - 7.5, CY), "$x^*$", r=2.4, face=ROOT_TINT, edge=ROOT, fs=5.3, lw=0.7, z=4)
    for y, sg, rd in ((CY + 4.5, +1, 0.12), (CY - 4.5, -1, -0.12)):
        node(ax, (x[0] + 7.0, y), "", r=1.6, face="white", edge=FORCED, lw=0.7, z=4)
        edge(ax, (x[0] - 7.5, CY), (x[0] + 7.0, y), sg, rad=rd, r=2.4, rq=1.6, color=INK, lw=0.65, scale=0.75)
    stage_text(ax, x[0], "Upstream state", ("$u = \\prod H(x^*)$ enters as $P \\cdot u$",
                                            f"$\\leq${fc['max_ports']} ports, largest $|\\log u|$"), FORCED)

    box(ax, x[1], CY, 22.0, 15.0, face=ROOT_TINT, edge_color=ROOT, lw=0.6, r=1.5, z=2, ls=FROZEN)
    tri_graph(ax, x[1] - 1.5, CY - 0.8, 4.2, 2.8, 1.2, ROOT, z=5)
    lock(ax, x[1] + 8.3, CY + 4.6, s=0.8)
    stage_text(ax, x[1], "Frozen RootNet", ("encoder: $h^0, e^0, z^0$", "and its portrait of the SCC"), ROOT)

    px = x[2] - 10.0
    for k, dy in enumerate((5.0, 0.0, -5.0)):
        node(ax, (px, CY + dy), f"$u_{k + 1}$", r=1.5, face="white", edge=FORCED, fs=4.3, lw=0.6, z=4)
        arrow(ax, (px + 1.7, CY + dy), (px + 4.6, CY + dy), color=FORCED, lw=0.55, scale=0.8)
        arrow(ax, (px + 10.5, CY + dy), (x[2] + 5.2, CY + 0.35 * dy), color=FORCED, lw=0.55, scale=0.8)
    chip(ax, (px + 7.6, CY), 5.6, 14.0, "$\\Phi_\\psi$", FORCED_TINT, color=FORCED, edge_color=FORCED, fs=5.5,
         bold=False, lw=0.5, r=0.8)
    node(ax, (x[2] + 7.8, CY), "$A_\\eta$", r=2.5, face="white", edge=FORCED, fs=5.0, lw=0.7, z=4, color=FORCED)
    stage_text(ax, x[2], "Ports, pooling", ("$m_k = \\Phi_\\psi(u_k, z^0, h^0_{g_k})$",
                                            "$M$ = DeepSets mean of $m_k$"), FORCED)

    chip(ax, (x[3], CY + 6.5), 18.0, 4.2, "$W[M;\\,$portrait$]$", FORCED_TINT, color=INK, edge_color=FORCED,
         fs=5.0, bold=False, lw=0.5, r=0.8)
    chip(ax, (x[3] - 9.0, CY - 2.5), 6.5, 4.2, "$h^0$", ROOT_TINT, color=INK, edge_color=ROOT, fs=5.3, bold=False,
         lw=0.5, r=0.8)
    node(ax, (x[3], CY - 2.5), "+", r=1.8, face="white", edge=FORCED, fs=6.0, lw=0.6, z=4, color=FORCED)
    chip(ax, (x[3] + 9.0, CY - 2.5), 6.5, 4.2, "$h$", FORCED, color="white", fs=5.3, lw=0.5, r=0.8)
    arrow(ax, (x[3], CY + 4.3), (x[3], CY - 0.5), color=FORCED, lw=0.55, scale=0.8)
    arrow(ax, (x[3] - 5.6, CY - 2.5), (x[3] - 2.0, CY - 2.5), color=INK2, lw=0.55, scale=0.8)
    arrow(ax, (x[3] + 2.0, CY - 2.5), (x[3] + 5.6, CY - 2.5), color=FORCED, lw=0.55, scale=0.8)
    stage_text(ax, x[3], "Conditioner $U_\\omega$", ("ports: $\\gamma(M) \\odot h + \\beta(M)$",
                                                    f"then {fc['n_u_layers']} MPNN layers; $z$ updated"), FORCED)

    box(ax, x[4], CY, 24.0, 15.0, face=ROOT_TINT, edge_color=ROOT, lw=0.6, r=1.5, z=2, ls=FROZEN)
    slots(ax, x[4] - 1.5, CY - 0.5, 13.0, 5, (1,), ROOT, ROOT_MID, h=1.5, gap=0.6)
    lock(ax, x[4] + 9.3, CY + 4.6, s=0.8)
    stage_text(ax, x[4], "Frozen decoder, heads", ("slots from the conditioned $(z, h)$",
                                                   "$p_{\\mathrm{ex}}$, stability, $\\hat x$"), ROOT)

    count_bars(ax, x[5] - 6.5, CY + 0.5, 11.0, 11.0, (0.85, 0.30, 0.12, 0.05), ("1", "3", "5", "7"), FORCED,
               FORCED_MID)
    arrow(ax, (x[5] - 0.2, CY), (x[5] + 3.0, CY), color=FORCED, lw=0.65)
    ball(ax, (x[5] + 6.0, CY), "stable", r=1.1, color=FORCED)
    ax.text(x[5] + 8.4, CY, "$k = 1$", fontsize=5.3, color=INK, ha="left", va="center")
    stage_text(ax, x[5], "Forcing count head", (f"counts 0 to {MAX_COUNT_FORCED}, odd argmax",
                                                "from $p_{\\mathrm{ex}}$, $z$, $u$, Thomas class"), FORCED)

    arrow(ax, (x[0] - 7.5, CY + 2.6), (x[2] - 11.0, CY + 7.5), color=FORCED, lw=0.6, rad=-0.20)
    ax.text((x[0] + x[2]) / 2 - 8.0, CY + 11.4, "$u_k$", fontsize=5.3, color=FORCED, ha="center", va="bottom")


def training_panel(ax, rc, fc):
    title(ax, 0, 38.0, "Training")
    n_a, n_d = corpus_size("corpusA", "s"), corpus_size("corpusD", "branch")
    root_samples = rc["epochs"] * rc["steps_per_epoch"] * rc["batch_size"]
    forced_samples = fc["epochs"] * fc["steps_per_epoch"] * fc["batch_size"]

    stack(ax, 4.6, 26.2)
    tri_graph(ax, 4.6, 26.0, 1.9, 1.3, 0.65, ROOT, lw=0.5, scale=0.5, z=8)
    ax.text(11.0, 28.4, "Corpus A" + (f": {millions(n_a)} samples" if n_a else ""), fontsize=5.2,
            fontweight="bold", color=INK, ha="left", va="center")
    ax.text(11.0, 25.4, "SCCs of 2–6 genes, solver labels", fontsize=4.8, color=INK2, ha="left", va="center")
    arrow(ax, (38.4, 27.0), (40.8, 27.0), color=ROOT)
    chip(ax, (48.8, 27.0), 15.5, 7.4, f"RootNet\n{millions(root_samples)} draws", ROOT, fs=5.2)

    stack(ax, 4.6, 13.2)
    node(ax, (2.9, 14.0), "", r=0.95, face=ROOT_TINT, edge=ROOT, lw=0.5, z=8)
    node(ax, (6.3, 14.0), "", r=0.95, face=FORCED_TINT, edge=FORCED, lw=0.5, z=8)
    edge(ax, (2.9, 14.0), (6.3, 14.0), +1, r=0.95, color=INK, lw=0.5, scale=0.5, z=8)
    ax.text(11.0, 15.4, "Corpus D" + (f": {millions(n_d)} branches" if n_d else ""), fontsize=5.2,
            fontweight="bold", color=INK, ha="left", va="center")
    ax.text(11.0, 12.4, "forced SCCs of 3+3, 2+4, 4+2", fontsize=4.8, color=INK2, ha="left", va="center")
    arrow(ax, (38.4, 14.0), (40.8, 14.0), color=FORCED)
    chip(ax, (48.8, 14.0), 15.5, 7.4, f"ForcedNet\n{millions(forced_samples)} draws", FORCED, fs=5.2)
    arrow(ax, (48.8, 23.1), (48.8, 17.9), color=ROOT, ls=(0, (2, 1.5)))
    lock(ax, 52.0, 20.4, s=0.7)

    for y, txt in ((7.6, "set loss on slots matched to the labels (Hungarian):"),
                   (4.6, "existence, position, stability and count terms"),
                   (1.6, f"{N_SEEDS} seeds; ensemble: slots matched to seed 0, averaged")):
        ax.text(0, y, txt, fontsize=4.8, color=INK2, ha="left", va="center")


def deferral_panel(ax):
    title(ax, 0, 38.0, "Risk-controlled deferral")
    xs_d = np.linspace(2.0, 30.0, 120)
    ys_d = 15.0 + 9.0 * np.exp(-0.5 * ((xs_d - 22.0) / 4.0) ** 2) + 3.0 * np.exp(-0.5 * ((xs_d - 8.0) / 3.0) ** 2)
    tau_x = 14.5
    left, right = xs_d <= tau_x, xs_d >= tau_x
    ax.fill_between(xs_d[left], 15.0, ys_d[left], color=DEFER, lw=0, zorder=2)
    ax.fill_between(xs_d[right], 15.0, ys_d[right], color=ROOT_MID, lw=0, zorder=2)
    ax.plot(xs_d, ys_d, color=INK2, lw=0.65, zorder=3)
    ax.plot([1.5, 30.5], [15.0, 15.0], color=INK2, lw=0.5, zorder=3)
    ax.plot([tau_x, tau_x], [14.4, 26.0], color=INK, lw=0.85, ls=(0, (2, 1.2)), zorder=4)
    ax.text(tau_x, 26.3, "$\\hat\\tau$", fontsize=5.8, color=INK, ha="center", va="bottom")
    ax.text(16.0, 13.8, "confidence $c$", fontsize=5.0, color=INK2, ha="center", va="top")

    chip(ax, (47.0, 26.0), 16.0, 6.0, "Answer", ROOT, fs=5.5)
    chip(ax, (47.0, 15.5), 16.0, 7.0, "Defer to\nNewton solver", DEFER, color=INK, fs=5.2)
    arrow(ax, (30.0, 22.5), (38.6, 25.5), color=ROOT, lw=0.75)
    arrow(ax, (30.0, 17.5), (38.6, 15.5), color=INK2, lw=0.75)
    ax.text(34.0, 25.0, "$c \\geq \\hat\\tau$", fontsize=5.0, color=ROOT, ha="center", va="bottom")
    ax.text(34.0, 15.4, "$c < \\hat\\tau$", fontsize=5.0, color=INK2, ha="center", va="top")

    ax.text(0, 7.6, "$c = \\prod_i\\, p(\\hat k_i)$ over the module calls $i$", fontsize=4.8, color=INK2,
            va="center")
    ax.text(0, 4.6, "$\\hat\\tau$ per network size by Learn then Test:", fontsize=4.8, color=INK2, va="center")
    ax.text(0, 1.6, "$P(\\mathrm{error\\ among\\ answered} > \\alpha) \\leq \\delta$", fontsize=4.8, color=INK,
            va="center")


def newton_panel(fig, fh):
    ax = fig.add_axes([138.0 / FW, 7.5 / fh, 42.0 / FW, 26.5 / fh])
    pred = toggle_prediction()
    fps = toggle_fixed_points()
    pts = [np.array([[x, y] for x, y, _ in fps])]
    if pred is not None:
        paths, stab, k, xmax = pred
        pts.append(paths.reshape(-1, 2))
        print(f"fig2e: count head k = {k}; predicted classes {stab.tolist()}; end points "
              f"{np.round(paths[:, -1], 4).tolist()}; exact {[(round(x, 4), round(y, 4), s) for x, y, s in fps]}")
    else:
        xmax = 1.05 * np.array(P_TOGGLE)
        print("fig2e: release files missing; only the exact fixed points are drawn")
    allp = np.concatenate(pts)
    lo = max(1e-4, 10.0 ** (np.floor(2.0 * np.log10(0.7 * allp[allp > 0].min())) / 2.0))
    hi = 1.6

    s = np.logspace(np.log10(lo) - 0.5, np.log10(hi) + 0.2, 600)
    ax.plot(P_TOGGLE[0] * hill(s), s, color=NULLCLINE, lw=0.7, zorder=1)
    ax.plot(s, P_TOGGLE[1] * hill(s), color=NULLCLINE, lw=0.7, ls=(0, (3, 1.5)), zorder=1)
    ax.axvline(xmax[0], color=RULE, lw=0.6, ls=(0, (1.5, 1.5)), zorder=0)
    ax.axhline(xmax[1], color=RULE, lw=0.6, ls=(0, (1.5, 1.5)), zorder=0)
    ax.text(xmax[0] * 1.04, hi * 0.92, "$x_{\\max}$", fontsize=5.0, color=INK2, ha="left", va="top")
    if pred is not None:
        for p in paths:
            ax.plot(p[:, 0], p[:, 1], color=ROOT, lw=0.6, marker=".", ms=1.8, zorder=3)
            ax.plot(p[0, 0], p[0, 1], marker="o", ms=3.3, mfc=ROOT_TINT, mec=ROOT, mew=0.7, zorder=4)
    for x, y, kind in fps:
        ax.plot(x, y, marker="o", ms=4.2, mfc=INK if kind == "stable" else "white", mec=INK, mew=0.7, zorder=5)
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
    ax.set_title(f"Newton polish of the slots, $R$ = {R_STEPS}", loc="left", fontsize=6.8, fontweight="bold")
    handles = [
        Line2D([], [], ls="none", marker="o", ms=3.6, mfc=INK, mec=INK, mew=0.7),
        Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec=INK, mew=0.7),
        Line2D([], [], ls="none", marker="o", ms=3.3, mfc=ROOT_TINT, mec=ROOT, mew=0.7),
        Line2D([], [], color=ROOT, lw=0.6, marker=".", ms=1.8),
        Line2D([], [], color=NULLCLINE, lw=0.7),
    ]
    ax.legend(handles, ["stable", "saddle", "ensemble slot ($R$ = 0)", "Newton iterates", "nullclines"],
              loc="lower left", fontsize=4.8, handlelength=1.2, handletextpad=0.3, borderaxespad=0.3,
              labelspacing=0.2)


def architecture():
    FH = 124.0
    fig = plt.figure(figsize=(FW * MM, FH * MM))
    rc, fc = release_config()

    letter_mm(fig, FH, 0.0, 123.5, "a")
    root_row(mm_axes(fig, FH, 3.5, 84.0, ROW_W, 38.0), rc)
    letter_mm(fig, FH, 0.0, 82.5, "b")
    forced_row(mm_axes(fig, FH, 3.5, 43.0, ROW_W, 38.0), fc)

    letter_mm(fig, FH, 0.0, 41.0, "c")
    training_panel(mm_axes(fig, FH, 3.5, 1.0, 57.0, 38.0), rc, fc)
    letter_mm(fig, FH, 63.0, 41.0, "d")
    deferral_panel(mm_axes(fig, FH, 66.5, 1.0, 56.0, 38.0))
    letter_mm(fig, FH, 126.0, 41.0, "e")
    newton_panel(fig, FH)
    save(fig, "fig2_architecture")


def main():
    style()
    overview()
    architecture()


if __name__ == "__main__":
    main()