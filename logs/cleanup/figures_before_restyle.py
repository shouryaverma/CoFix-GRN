"""Result figures of the paper from paper/results/*.csv (paper/results.py), styled for Nature:
183 mm double-column width, Arial/Helvetica 5.5-7 pt, 0.5 pt axes, lowercase bold 8 pt panel letters,
PDF with embedded TrueType fonts and a 300 dpi PNG of each, in paper/figures/.

    PYTHONPATH=$REPO python paper/figures.py

Colour follows the entity in every figure (colour-blind safe, ColorBrewer RdBu/Blues and Dark2):
  - ours (the released ensemble): blue #2166AC; its learned ablations and second groups in lighter blues
  - whole-network GNN: orange #D95F02
  - numerical solvers (Newton multistart, homotopy): greys, the reference solver in near-black
  - always one fixed point: mid grey bar marker or dashed line
  - network size and true count: one-hue blue ramp, light to dark
fig8_real (published GRNs), fig9_ablation (baselines.py runs), fig10_speed and figS2_speed (time against
accuracy at 12 and 8 genes) are drawn when their tables exist; fig1 and fig2 by paper/schematics.py.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "paper" / "results"
FIG = REPO / "paper" / "figures"

MM = 1 / 25.4
FULL = 183.0 * MM
NAN = float("nan")

SETS = ("3p3", "2p4", "4p2", "3p4", "4p3", "4p4", "3p5", "5p3", "4p5", "5p5", "6p6")
SET_LABEL = {s: f"{s[0]}+{s[2]}" for s in SETS}
GENES = (6, 7, 8, 9, 10, 12)
HC_SETS = ("3p3", "4p4", "5p5", "6p6")
K_BINS = ("1", "3", "5", "7", "9+")
CORE = ("count", "fp_hd", "fp_prec", "stable_acc")
NOVELTY = (
    ("Training", ("3p3", "2p4", "4p2")),
    ("New pairing", ("3p4", "4p3", "4p4")),
    ("New root size", ("5p3",)),
    ("New forced size", ("3p5", "4p5")),
    ("Both new", ("5p5", "6p6")),
)
DAG_SETS = ("dag_chain333", "dag_chain444", "dag_chain3333", "dag_fanout333", "dag_fanin333", "dag_diamond3333")
DAG_LABEL = {
    "dag_chain333": "3–3–3",
    "dag_chain444": "4–4–4",
    "dag_chain3333": "3–3–3–3",
    "dag_fanout333": "fan-out",
    "dag_fanin333": "fan-in",
    "dag_diamond3333": "diamond",
}
DAG_GENES = {
    "dag_chain333": 9,
    "dag_chain444": 12,
    "dag_chain3333": 12,
    "dag_fanout333": 9,
    "dag_fanin333": 9,
    "dag_diamond3333": 12,
}
DAG_GLYPH = {
    "dag_chain333": ([(0, 0.88), (0, 0.5), (0, 0.12)], [(0, 1), (1, 2)], [3, 3, 3]),
    "dag_chain444": ([(0, 0.88), (0, 0.5), (0, 0.12)], [(0, 1), (1, 2)], [4, 4, 4]),
    "dag_chain3333": ([(0, 0.92), (0, 0.64), (0, 0.36), (0, 0.08)], [(0, 1), (1, 2), (2, 3)], [3, 3, 3, 3]),
    "dag_fanout333": ([(0, 0.85), (-0.22, 0.15), (0.22, 0.15)], [(0, 1), (0, 2)], [3, 3, 3]),
    "dag_fanin333": ([(-0.22, 0.85), (0.22, 0.85), (0, 0.15)], [(0, 2), (1, 2)], [3, 3, 3]),
    "dag_diamond3333": (
        [(0, 0.92), (-0.22, 0.5), (0.22, 0.5), (0, 0.08)],
        [(0, 1), (0, 2), (1, 3), (2, 3)],
        [3, 3, 3, 3],
    ),
}

INK = "#1A1A1A"
INK2 = "#4D4D4D"
ALWAYS = "#808080"
RULE = "#BDBDBD"
GRID = "#EBEBEB"
SHADE = "#F2F2F2"
OUT_SCOPE = "#D9D9D9"
OURS = "#2166AC"
OURS_MID = "#4393C3"
OURS_LIGHT = "#92C5DE"
WHOLE = "#D95F02"
SOLVER = "#737373"
REFERENCE = "#252525"
HOMOTOPY = "#525252"
RAMP = ("#9ECAE1", "#6BAED6", "#4292C6", "#2171B5", "#08519C", "#08306B")
K_COLORS = {"1": "#DEEBF7", "3": "#9ECAE1", "5": "#4292C6", "7": "#08519C", "9+": "#08306B", "even": "#D9D9D9"}
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#FFFFFF", "#DEEBF7", "#C6DBEF", "#9ECAE1", "#6BAED6", "#4292C6", "#2171B5", "#08519C", "#08306B"]
)
COLOR = {"v2": OURS, "whole": WHOLE}
MARKER = {"v2": "o", "whole": "^"}
NAME = {
    "v2": "Compositional (ours)",
    "whole": "Whole-network GNN (same budget)",
    "majority": "Always one fixed point",
}

ABLATION_LEARNED = ("root_only", "mlp", "decode_all", "decode_threshold")
ABLATION_NUMERIC = ("prior", "solver_dag_b8", "solver_dag_b32", "solver_whole_b8", "solver_whole_b32")
ABLATION_NAME = {
    "root_only": "Root network only",
    "mlp": "MLP instead of GNN",
    "decode_all": "Any count (no odd rule)",
    "decode_threshold": "No count head",
    "prior": "Topology prior",
    "solver_dag_b8": "Newton, 8 seeds per SCC",
    "solver_dag_b32": "Newton, 32 seeds per SCC",
    "solver_whole_b8": "Newton, 8 seeds",
    "solver_whole_b32": "Newton, 32 seeds",
}
SPEED_LEARNED = (
    ("ensemble_r0", "Ours (ensemble)", OURS, "o", True),
    ("pipeline_r0", "Ours (one model)", OURS, "o", False),
    ("whole_r0", "Whole-network GNN", WHOLE, "^", True),
)
SPEED_NEWTON = (("solver_r8", 8), ("solver_r32", 32), ("solver_r128", 128))
SPEED_REFERENCE = (
    ("solver_label", "Reference solver", "D", True),
    ("solver_dag", "Reference solver per SCC", "D", False),
)
DEVICES = (("cuda", "GPU"), ("cpu", "1 CPU thread"))
REAL_GROUPS = (("max_scc_2_6", "Largest SCC 2–6", OURS), ("max_scc_7_10", "Largest SCC 7–10", OURS_LIGHT))
WHITE_EDGE = [patheffects.withStroke(linewidth=2.2, foreground="white")]


def style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 6.5,
        "axes.titlesize": 6.8,
        "axes.titleweight": "normal",
        "axes.labelsize": 6.5,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "legend.fontsize": 6.0,
        "axes.linewidth": 0.5,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "xtick.minor.size": 1.2,
        "ytick.minor.size": 1.2,
        "xtick.major.pad": 1.8,
        "ytick.major.pad": 1.8,
        "axes.labelpad": 2.5,
        "axes.titlepad": 4.0,
        "lines.linewidth": 1.0,
        "lines.solid_capstyle": "round",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.2,
        "legend.borderaxespad": 0.2,
        "legend.labelspacing": 0.3,
        "savefig.dpi": 300,
    })


def read(name):
    p = RES / name
    if not p.exists():
        return None
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def fl(x):
    return float(x) if x not in ("", "nan", "inf", None) else NAN


def genes(s):
    return int(s[0]) + int(s[2])


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    print(f"wrote {FIG / name}.pdf and .png")


def letter(ax, s, dx=-15, dy=5):
    ax.annotate(
        s, xy=(0, 1), xycoords="axes fraction", xytext=(dx, dy), textcoords="offset points",
        fontsize=8.0, fontweight="bold", color=INK, ha="left", va="bottom",
    )


def grid_y(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.45)
    ax.set_axisbelow(True)


def grid_x(ax):
    ax.xaxis.grid(True, color=GRID, lw=0.45)
    ax.set_axisbelow(True)


def train_band(ax, label=True):
    ax.axvspan(5.55, 6.45, color=SHADE, lw=0, zorder=0)
    if label:
        ax.text(6.0, 0.03, "train", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=5.5, color=INK2)


def gene_axis(ax, xlabel="Genes in the network"):
    ax.set_xticks(GENES)
    ax.set_xlim(5.45, 12.55)
    ax.set_xlabel(xlabel)
    grid_y(ax)


def log_ms_axis(ax, lo, hi):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 1.0))
    ax.xaxis.set_minor_formatter(NullFormatter())


def main_table():
    rows = read("main.csv") or []
    return {(r["method"], int(r["R"]), r["set"], r["metric"]): (fl(r["value"]), fl(r["lo"]), fl(r["hi"]))
            for r in rows}


def val(t, key):
    return t.get(key, (NAN, NAN, NAN))


def gene_values(t, m, R, metric):
    rows = [val(t, (m, R, f"g{g}", metric)) for g in GENES]
    return tuple(np.array(c, dtype=float) for c in zip(*rows))


def series(ax, x, v, lo, hi, color, marker, label=None, filled=True, ms=3.5, line=True, z=3):
    x, v, lo, hi = (np.asarray(a, dtype=float) for a in (x, v, lo, hi))
    ax.errorbar(
        x, v, yerr=[np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)],
        fmt="none", ecolor=color, elinewidth=0.65, capsize=0, zorder=z,
    )
    ax.plot(
        x, v, color=color, lw=1.0 if line else 0, ls="-" if line else "none",
        marker=marker, ms=ms, mfc=color if filled else "white",
        mec="white" if filled else color, mew=0.45 if filled else 0.75,
        zorder=z + 0.5, label=label,
    )


def bars(ax, x, v, lo, hi, color, width=0.36, label=None):
    v, lo, hi = (np.asarray(a, dtype=float) for a in (v, lo, hi))
    ax.bar(x, v, width=width, color=color, edgecolor="white", linewidth=0.5, label=label, zorder=2)
    ax.errorbar(x, v, yerr=[np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)], fmt="none", ecolor=INK,
                elinewidth=0.6, capsize=0, zorder=3)


def always_mark(ax, x, y, width):
    for xi, yi in zip(np.atleast_1d(x), np.atleast_1d(y)):
        if np.isfinite(yi):
            ax.plot([xi - width / 2, xi + width / 2], [yi, yi], color=ALWAYS, lw=1.2, solid_capstyle="butt",
                    path_effects=WHITE_EDGE, zorder=4)


def always_handle():
    return Line2D([], [], color=ALWAYS, lw=1.2, solid_capstyle="butt", label=NAME["majority"])


def novelty_positions():
    xs, names, spans = [], [], []
    x = 0.0
    for gname, sets in NOVELTY:
        start = x
        for s in sets:
            xs.append(x)
            names.append(s)
            x += 1.0
        spans.append((gname, start, x - 1.0))
        x += 0.75
    return np.array(xs), names, spans


# ---------------------------------------------------------------------------
# fig3: compositional generalisation
# ---------------------------------------------------------------------------
def fig3():
    t = main_table()
    fig = plt.figure(figsize=(FULL, 3.45))
    gs = fig.add_gridspec(
        2, 4, height_ratios=[1.0, 1.05], left=0.06, right=0.99, top=0.885, bottom=0.11,
        wspace=0.35, hspace=0.78,
    )
    titles = ("Exact count", "Recall of fixed points", "Precision of fixed points", "Stability agreement")
    axes = []
    for j, (metric, title) in enumerate(zip(CORE, titles)):
        ax = fig.add_subplot(gs[0, j])
        train_band(ax)
        if metric == "count":
            v, _, _ = gene_values(t, "majority", 0, "count")
            ax.plot(GENES, v, color=ALWAYS, lw=0.85, ls=(0, (3, 2)), marker="_", ms=5, mew=0.85,
                    label=NAME["majority"], zorder=2)
        for m, dx in (("whole", 0.09), ("v2", -0.09)):
            v, lo, hi = gene_values(t, m, 0, metric)
            series(ax, np.array(GENES) + dx, v, lo, hi, COLOR[m], MARKER[m], label=NAME[m])
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        gene_axis(ax)
        ax.set_title(title, loc="left")
        letter(ax, "abcd"[j])
        axes.append(ax)
    axes[0].set_ylabel("Score (pure network, $R$ = 0)")
    h, lab = axes[0].get_legend_handles_labels()
    order = [lab.index(NAME[k]) for k in ("v2", "whole", "majority")]
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=3)

    ax = fig.add_subplot(gs[1, :])
    xs, names, spans = novelty_positions()
    ax.axvspan(spans[0][1] - 0.5, spans[0][2] + 0.5, color=SHADE, lw=0, zorder=0)
    maj = np.array([val(t, ("majority", 0, s, "count"))[0] for s in names])
    ax.plot(xs, maj, ls="none", marker="_", ms=7.5, mew=1.0, color=ALWAYS, label=NAME["majority"], zorder=2)
    for metric, dx, filled, marker, label in (
        ("count", -0.14, True, "o", "Exact count (ours)"),
        ("fp_hd", 0.14, False, "D", "Recall (ours)"),
    ):
        rows = [val(t, ("v2", 0, s, metric)) for s in names]
        v, lo, hi = (np.array(c, dtype=float) for c in zip(*rows))
        series(ax, xs + dx, v, lo, hi, OURS, marker, label=label, filled=filled,
               ms=3.6 if marker == "o" else 3.1, line=False)
    for gname, a, b in spans:
        ax.plot([a - 0.36, b + 0.36], [1.04, 1.04], transform=ax.get_xaxis_transform(), color=INK2, lw=0.55,
                clip_on=False)
        ax.text((a + b) / 2, 1.07, gname, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=6.0, color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels([SET_LABEL[s] for s in names])
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("Score, ours ($R$ = 0)")
    ax.set_xlabel("Test composition (root + forced genes), grouped by SCC sizes the forced network trained on")
    ax.legend(loc="lower left", ncol=3)
    grid_y(ax)
    letter(ax, "e")
    save(fig, "fig3_generalisation")


# ---------------------------------------------------------------------------
# fig4: where the counts go wrong
# ---------------------------------------------------------------------------
def fig4():
    bias, conf, pk = read("count_bias.csv"), read("confusion.csv"), read("per_k.csv")
    b = {(r["method"], int(r["R"]), r["set"]): r for r in bias}
    fig = plt.figure(figsize=(FULL, 2.05))
    gs = fig.add_gridspec(
        1, 5, width_ratios=[1.12, 0.74, 0.74, 0.045, 1.2], left=0.06, right=0.99,
        top=0.80, bottom=0.22, wspace=0.48,
    )
    ax = fig.add_subplot(gs[0])
    train_band(ax)
    ax.plot(GENES, [fl(b[("v2", 0, f"g{g}")]["mean_gt"]) for g in GENES], color=INK, lw=0.9, ls=(0, (3, 2)),
            marker="x", ms=3.2, mew=0.8, label="True mean", zorder=4)
    for m in ("whole", "v2"):
        ax.plot(GENES, [fl(b[(m, 0, f"g{g}")]["mean_pred"]) for g in GENES], color=COLOR[m], marker=MARKER[m],
                ms=3.5, mec="white", mew=0.45, label=NAME[m], zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(1, 30)
    ax.set_yticks([1, 2, 5, 10, 20])
    ax.set_yticklabels(["1", "2", "5", "10", "20"])
    ax.yaxis.set_minor_locator(NullLocator())
    gene_axis(ax)
    ax.set_ylabel("Mean fixed points")
    ax.set_title("Predicted and true count", loc="left")
    letter(ax, "a")
    h, lab = ax.get_legend_handles_labels()

    cells = {(r["method"], r["set"], r["k_true"], r["k_pred"]): int(r["cases"]) for r in conf}
    im = None
    for col, (m, title, lab_) in enumerate((("whole", "Whole GNN (12 genes)", "b"), ("v2", "Ours (12 genes)", "c"))):
        ax = fig.add_subplot(gs[1 + col])
        M = np.array([[cells[(m, "6p6", kt, kp)] for kp in K_BINS] for kt in K_BINS], dtype=float)
        rows_n = M.sum(1, keepdims=True)
        F = np.divide(M, rows_n, out=np.zeros_like(M), where=rows_n > 0)
        im = ax.imshow(F, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        for i in range(len(K_BINS)):
            for j in range(len(K_BINS)):
                if F[i, j] >= 0.05:
                    ax.text(j, i, "1" if F[i, j] >= 0.995 else f"{F[i, j]:.2f}"[1:], ha="center", va="center",
                            fontsize=5.2, color="white" if F[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(K_BINS)))
        ax.set_xticklabels(K_BINS)
        ax.set_yticks(range(len(K_BINS)))
        ax.set_yticklabels(K_BINS if col == 0 else [])
        ax.set_xlabel("Predicted count")
        if col == 0:
            ax.set_ylabel("True count")
        ax.set_title(title, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        letter(ax, lab_, dx=-10 if col else -14)

    cax = fig.add_subplot(gs[3])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1.5, width=0.4, labelsize=5.5)
    cax.set_title("Share", fontsize=5.5, pad=3)

    t = {(r["method"], int(r["R"]), r["pool"], r["k"]): r for r in pk}
    ax = fig.add_subplot(gs[4])
    x0 = np.arange(len(K_BINS))
    for m, dx in (("whole", 0.1), ("v2", -0.1)):
        v = np.array([fl(t[(m, 0, "pool_unseen", k)]["value"]) for k in K_BINS])
        lo = np.array([fl(t[(m, 0, "pool_unseen", k)]["lo"]) for k in K_BINS])
        hi = np.array([fl(t[(m, 0, "pool_unseen", k)]["hi"]) for k in K_BINS])
        series(ax, x0 + dx, v, lo, hi, COLOR[m], MARKER[m])
    n = [int(t[("v2", 0, "pool_unseen", k)]["cases"]) for k in K_BINS]
    ax.set_xticks(x0)
    ax.set_xticklabels([f"{k}\n({c})" for k, c in zip(K_BINS, n)])
    ax.set_xlim(-0.5, len(K_BINS) - 0.5)
    ax.set_xlabel("True count (networks)")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Exact count")
    ax.set_title("Unseen sizes, by true count", loc="left")
    grid_y(ax)
    letter(ax, "d")

    order = [lab.index(NAME["v2"]), lab.index(NAME["whole"]), lab.index("True mean")]
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=3)
    save(fig, "fig4_errors")


# ---------------------------------------------------------------------------
# fig5: risk-controlled deferral
# ---------------------------------------------------------------------------
def fig5():
    sel, rc = read("selective.csv"), read("risk_coverage.csv")
    op = {(r["set"], round(fl(r["alpha"]), 2)): r for r in sel if r["run"] == "v2" and int(r["R"]) == 0}
    fig = plt.figure(figsize=(FULL, 2.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.1], left=0.058, right=0.99, top=0.855, bottom=0.215,
                          wspace=0.35)
    ax = fig.add_subplot(gs[0])
    for g, c in zip(GENES, RAMP):
        pts = [(fl(r["coverage"]), fl(r["risk"])) for r in rc
               if r["run"] == "v2" and int(r["R"]) == 0 and r["set"] == f"g{g}" and fl(r["coverage"]) >= 0.02]
        if pts:
            cv, rk = zip(*pts)
            ax.plot(cv, rk, color=c, lw=1.15, label=str(g))
    for a in (0.05, 0.10):
        ax.axhline(a, color=ALWAYS, lw=0.55, ls=(0, (3, 2)), zorder=1)
        ax.text(0.99, a + 0.004, f"$\\alpha$ = {a:.2f}", transform=ax.get_yaxis_transform(), ha="right",
                va="bottom", fontsize=5.5, color=INK2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.32)
    ax.set_xlabel("Coverage (networks answered)")
    ax.set_ylabel("Error among answered")
    ax.set_title("Risk–coverage curve (ours)", loc="left")
    ax.legend(loc="upper left", ncol=2, title="Genes", title_fontsize=6)
    grid_y(ax)
    letter(ax, "a")

    ax = fig.add_subplot(gs[1])
    x = np.arange(len(GENES))
    ax.axvspan(-0.5, 0.5, color=SHADE, lw=0, zorder=0)
    for a, dx, c in ((0.05, -0.19, OURS_LIGHT), (0.10, 0.19, OURS)):
        v = [fl(op[(f"g{g}", a)]["test_cov"]) if (f"g{g}", a) in op else NAN for g in GENES]
        ax.bar(x + dx, v, width=0.36, color=c, edgecolor="white", linewidth=0.5,
               label=f"$\\alpha$ = {a:.2f}", zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(g) for g in GENES])
    ax.set_xlim(-0.6, len(GENES) - 0.4)
    ax.set_xlabel("Genes in the network")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Networks answered")
    ax.set_title("Answered under guarantee", loc="left")
    ax.legend(loc="upper right")
    grid_y(ax)
    letter(ax, "b")

    ax = fig.add_subplot(gs[2])
    train_band(ax, label=False)
    for a, filled in ((0.05, False), (0.10, True)):
        xs, ys = [], []
        for s in SETS:
            if (s, a) not in op:
                continue
            g = genes(s)
            same = [q for q in SETS if genes(q) == g]
            j = same.index(s)
            xs.append(g + 0.17 * (j - (len(same) - 1) / 2))
            ys.append(fl(op[(s, a)]["test_risk"]))
        ax.plot(xs, ys, ls="none", marker="o", ms=3.5, mfc=OURS if filled else "white",
                mec="white" if filled else OURS, mew=0.45 if filled else 0.75,
                label=f"$\\alpha$ = {a:.2f}", zorder=3)
        ax.axhline(a, color=ALWAYS, lw=0.55, ls=(0, (3, 2)), zorder=1)
    gene_axis(ax)
    ax.set_ylim(0, 0.14)
    ax.set_yticks([0, 0.05, 0.10])
    ax.set_ylabel("Error among answered")
    ax.set_title("Test error across all sets", loc="left")
    ax.legend(loc="upper left", ncol=2)
    letter(ax, "c")
    save(fig, "fig5_deferral")


# ---------------------------------------------------------------------------
# fig6: exact solvers
# ---------------------------------------------------------------------------
def sci(v):
    e = int(np.floor(np.log10(v)))
    return f"{v / 10 ** e:.1f}$\\times$10$^{{{e}}}$"


def fig6():
    cmp_rows, cases, timing = read("homotopy_compare.csv"), read("homotopy_cases.csv"), read("timing.csv")
    if not cmp_rows or not cases or "solved" not in cases[0]:
        print("fig6 skipped: homotopy_compare.csv is missing")
        return
    c = {(r["set"], r["method"]): r for r in cmp_rows}
    fig = plt.figure(figsize=(FULL, 2.15))
    gs = fig.add_gridspec(1, 4, width_ratios=[0.95, 1.35, 0.85, 0.85], left=0.062, right=0.99, top=0.74,
                          bottom=0.20, wspace=0.50)
    g = [genes(s) for s in HC_SETS]

    ax = fig.add_subplot(gs[0])
    rng = np.random.default_rng(0)
    med = []
    for s in HC_SETS:
        mv = np.array([fl(r["mixed_volume"]) for r in cases if r["set"] == s])
        ax.scatter(genes(s) + rng.uniform(-0.38, 0.38, mv.size), mv, s=2.2, color=HOMOTOPY, alpha=0.22,
                   linewidths=0, zorder=2)
        med.append(np.median(mv))
    ax.plot(g, med, color=INK, lw=0.9, marker="o", ms=3.5, mfc="white", mec=INK, mew=0.7, zorder=3)
    for x, m in zip(g, med):
        ax.annotate(sci(m), (x, m), xytext=(-3, 4), textcoords="offset points", fontsize=5.5, color=INK2,
                    ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_xticks(g)
    ax.set_xlim(5, 13)
    ax.set_xlabel("Genes in the network")
    ax.set_ylabel("Paths to track (mixed volume)")
    ax.set_title("Homotopy path count", loc="left")
    grid_y(ax)
    letter(ax, "a")

    handles = [
        Patch(facecolor=OURS, edgecolor="none", label="Ours ($R$ = 0)"),
        Patch(facecolor=HOMOTOPY, edgecolor="none", label="Homotopy continuation"),
        Line2D([], [], ls="none", marker="o", ms=3, mfc=HOMOTOPY, mec=HOMOTOPY, label="Homotopy, measured"),
        Line2D([], [], ls="none", marker="o", ms=3, mfc="white", mec=RULE, label="Homotopy, projected"),
    ]
    ax = fig.add_subplot(gs[1])
    for s in HC_SETS:
        rows = [r for r in cases if r["set"] == s]
        meas = np.array([fl(r["seconds"]) for r in rows if r["solved"] == "1"])
        proj = np.array([fl(r["projected_seconds"]) for r in rows if r["solved"] != "1"])
        ax.scatter(genes(s) + rng.uniform(-0.38, 0.38, meas.size), meas, s=3.5, color=HOMOTOPY, linewidths=0,
                   zorder=3)
        ax.scatter(genes(s) + rng.uniform(-0.38, 0.38, proj.size), proj, s=3.5, facecolors="none",
                   edgecolors=RULE, linewidths=0.45, zorder=2)
    if timing:
        tm = {(r["set"], r["method"], r["device"]): fl(r["median_s"]) for r in timing}
        for method, dev, color, ls, mk, label in (
            ("ensemble_r0", "cuda", OURS, "-", "o", "Ours, GPU"),
            ("ensemble_r0", "cpu", OURS, (0, (3, 2)), "o", "Ours, 1 CPU thread"),
            ("solver_label", "cpu", REFERENCE, "-", "D", "Reference solver"),
            ("solver_dag", "cpu", REFERENCE, (0, (1, 1.2)), "D", "Reference solver per SCC"),
        ):
            if all((s, method, dev) in tm for s in HC_SETS):
                ax.plot(g, [tm[(s, method, dev)] for s in HC_SETS], color=color, ls=ls, marker=mk, ms=3.1,
                        mfc="white", mec=color, mew=0.7, lw=0.95, zorder=4)
                handles.append(Line2D([], [], color=color, ls=ls, marker=mk, ms=3.1, mfc="white", mec=color,
                                      mew=0.7, lw=0.95, label=label))
    for sec, txt in ((1, "1 s"), (60, "1 min"), (3600, "1 h"), (86400, "1 day"), (3.15e7, "1 yr")):
        ax.axhline(sec, color=GRID, lw=0.5, zorder=1)
        ax.text(12.95, sec, txt, fontsize=5.5, color=INK2, va="bottom", ha="right")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 3e9)
    ax.set_xticks(g)
    ax.set_xlim(5, 13)
    ax.set_xlabel("Genes in the network")
    ax.set_ylabel("Seconds per network")
    ax.set_title("Runtime per network", loc="left")
    letter(ax, "b")

    sets = [s for s in HC_SETS if (s, "hc") in c]
    x = np.arange(len(sets))
    for col, (key, title, lab) in enumerate((
        ("fp_hd", "Recall (solved)", "c"),
        ("count", "Exact count (solved)", "d"),
    )):
        ax = fig.add_subplot(gs[2 + col])
        ax.bar(x - 0.19, [fl(c[(s, "hc")][key]) for s in sets], width=0.36, color=HOMOTOPY, edgecolor="white",
               linewidth=0.5, zorder=2)
        ax.bar(x + 0.19, [fl(c[(s, "v2")][key]) for s in sets], width=0.36, color=OURS, edgecolor="white",
               linewidth=0.5, zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{genes(s)}\n({c[(s, 'hc')]['solved_cases']}/100)" for s in sets])
        ax.set_xlim(-0.6, len(sets) - 0.4)
        ax.set_xlabel("Genes (solved)")
        ax.set_ylim(0, 1.02)
        ax.set_title(title, loc="left")
        grid_y(ax)
        letter(ax, lab, dx=-12)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4)
    save(fig, "fig6_exact_solvers")


# ---------------------------------------------------------------------------
# fig7: DAGs of more than two SCCs
# ---------------------------------------------------------------------------
def fig7():
    rows = read("dag.csv")
    if not rows:
        print("fig7 skipped: dag.csv is missing")
        return
    t = {(r["method"], int(r["R"]), r["set"], r["metric"]): (fl(r["value"]), fl(r["lo"]), fl(r["hi"]))
         for r in rows}
    main = main_table()
    shapes = [s for s in DAG_SETS if ("v2", 0, s, "count") in t]
    fig = plt.figure(figsize=(120 * MM, 2.35))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 0.36], left=0.11, right=0.99, top=0.83, bottom=0.03,
                          hspace=0.06)
    ax = fig.add_subplot(gs[0])
    gx = fig.add_subplot(gs[1])
    x = np.arange(len(shapes))
    for metric, dx, color, label in (
        ("count", -0.19, OURS, "Exact count (ours)"),
        ("fp_hd", 0.19, OURS_LIGHT, "Recall (ours)"),
    ):
        rr = [val(t, ("v2", 0, s, metric)) for s in shapes]
        v, lo, hi = (np.array(cc, dtype=float) for cc in zip(*rr))
        bars(ax, x + dx, v, lo, hi, color, label=label)
    always_mark(ax, x - 0.19, [val(t, ("majority", 0, s, "count"))[0] for s in shapes], 0.34)
    ref = [val(main, ("v2", 0, f"g{DAG_GENES[s]}", "count"))[0] for s in shapes]
    ax.plot(x - 0.19, ref, ls="none", marker="o", ms=3.3, mfc="white", mec=INK, mew=0.7,
            label="Ours, two-SCC networks (same size)", zorder=5)
    h, lab = ax.get_legend_handles_labels()
    ax.set_xlim(-0.6, len(shapes) - 0.4)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(x)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.set_ylabel("Score ($R$ = 0)")
    ax.legend(h + [always_handle()], lab + [NAME["majority"]], loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2)
    grid_y(ax)

    gx.set_xlim(-0.6, len(shapes) - 0.4)
    gx.set_ylim(-0.6, 1.08)
    gx.set_axis_off()
    for xi, s in zip(x, shapes):
        pos, edges, sizes = DAG_GLYPH[s]
        P = [(xi + px, py) for px, py in pos]
        for a, b in edges:
            gx.plot([P[a][0], P[b][0]], [P[a][1], P[b][1]], color=INK2, lw=0.7, zorder=1)
        gx.scatter([p[0] for p in P], [p[1] for p in P], s=[7.5 * z for z in sizes], facecolor="white",
                   edgecolor=INK, linewidths=0.6, zorder=2)
        gx.text(xi, -0.22, f"{DAG_LABEL[s]}\n{DAG_GENES[s]} genes", ha="center", va="top", fontsize=5.5,
                color=INK, linespacing=1.15)
    save(fig, "fig7_dag")


# ---------------------------------------------------------------------------
# fig8: published GRNs, zero-shot
# ---------------------------------------------------------------------------
def fig8():
    per, pool, scope = read("real.csv"), read("real_pooled.csv"), read("real_scope.csv")
    if not per or not pool:
        print("fig8 skipped: real.csv is missing")
        return
    per0 = [r for r in per if int(r["R"]) == 0]
    p = {(int(r["R"]), r["set"], r["metric"]): (fl(r["value"]), fl(r["lo"]), fl(r["hi"])) for r in pool}
    member = {"max_scc_2_6": lambda r: int(r["max_scc"]) <= 6, "max_scc_7_10": lambda r: int(r["max_scc"]) >= 7}

    fig = plt.figure(figsize=(FULL, 2.25))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 0.92, 1.3, 0.92], left=0.055, right=0.99, top=0.76,
                          bottom=0.24, wspace=0.42)

    ax = fig.add_subplot(gs[0])
    if scope:
        share = [fl(r["share"]) for r in scope]
        colors = [OURS if int(r["hi"]) <= 6 else (OURS_LIGHT if int(r["hi"]) <= 10 else OUT_SCOPE) for r in scope]
        ax.bar(range(len(scope)), share, color=colors, edgecolor="white", linewidth=0.5, width=0.8, zorder=2)
        ax.set_xticks(range(len(scope)))
        ax.set_xticklabels([f"{r['lo']}–{r['hi']}" for r in scope], rotation=45, ha="right",
                           rotation_mode="anchor")
        covered = sum(fl(r["share"]) for r in scope if int(r["hi"]) <= 10)
        ax.text(0.98, 0.97, f"{sum(int(r['networks']) for r in scope)} models\n{100 * covered:.0f}% in scope",
                transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color=INK2, linespacing=1.2)
    ax.set_xlabel("Largest SCC (genes)")
    ax.set_ylabel("Share of published models")
    ax.set_title("Scope", loc="left")
    grid_y(ax)
    letter(ax, "a")

    ax = fig.add_subplot(gs[1])
    ax.plot([0, 1], [0, 1], color=RULE, lw=0.6, zorder=1)
    for gname, _, color in REAL_GROUPS:
        rr = [r for r in per0 if member[gname](r)]
        ax.scatter([fl(r["always1"]) for r in rr], [fl(r["count"]) for r in rr], s=10, color=color,
                   edgecolors="white", linewidths=0.35, zorder=3, clip_on=False)
    ax.text(0.97, 0.05, "above the line:\nours better", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=5.5, color=INK2, linespacing=1.2)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("Always one fixed point")
    ax.set_ylabel("Ours ($R$ = 0)")
    ax.set_title("Exact count per network", loc="left")
    grid_y(ax)
    letter(ax, "b")

    ax = fig.add_subplot(gs[2])
    metrics = (("count", "Count"), ("count_multistable", "Count,\n≥3 points"), ("fp_hd", "Recall"),
               ("stable_acc", "Stability"))
    x = np.arange(len(metrics))
    for k, (gname, _, color) in enumerate(REAL_GROUPS):
        dx = -0.19 if k == 0 else 0.19
        v, lo, up = (np.array(c, dtype=float) for c in zip(*[val(p, (0, gname, m)) for m, _ in metrics]))
        bars(ax, x + dx, v, lo, up, color)
        always_mark(ax, [dx], [val(p, (0, gname, "always1"))[0]], 0.34)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in metrics])
    ax.set_xlim(-0.55, len(metrics) - 0.45)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Score ($R$ = 0)")
    ax.set_title("Pooled over networks", loc="left")
    grid_y(ax)
    letter(ax, "c")

    ax = fig.add_subplot(gs[3])
    ax.plot([0, 1], [0, 1], color=RULE, lw=0.6, zorder=1)
    for gname, _, color in REAL_GROUPS:
        rr = [r for r in per0 if member[gname](r) and r["bool_recall_gt"] not in ("", None)]
        ax.scatter([fl(r["bool_recall_gt"]) for r in rr], [fl(r["bool_recall_pred"]) for r in rr], s=10,
                   color=color, edgecolors="white", linewidths=0.35, zorder=3, clip_on=False)
    gt, pr = val(p, (0, "all", "bool_recall_gt"))[0], val(p, (0, "all", "bool_recall_pred"))[0]
    if np.isfinite(gt) and np.isfinite(pr):
        ax.text(0.97, 0.05, f"mean: exact {gt:.2f}\nours {pr:.2f}", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=5.5, color=INK2, linespacing=1.2)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("Exact ODE solution")
    ax.set_ylabel("Ours ($R$ = 0)")
    ax.set_title("Boolean states recovered", loc="left")
    grid_y(ax)
    letter(ax, "d")

    handles = [Patch(facecolor=c, edgecolor="none", label=lab) for _, lab, c in REAL_GROUPS]
    handles += [Patch(facecolor=OUT_SCOPE, edgecolor="none", label="Larger (not evaluated)"), always_handle()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    save(fig, "fig8_real")


# ---------------------------------------------------------------------------
# fig9: ablations and baselines
# ---------------------------------------------------------------------------
def fig9():
    rows = read("ablation.csv")
    if not rows:
        print("fig9 skipped: ablation.csv is missing")
        return
    t = {(r["run"], int(r["R"]), r["set"], r["metric"]): r for r in rows}
    learned = [a for a in ABLATION_LEARNED if (a, 0, "pool_unseen", "count") in t]
    numeric = [a for a in ABLATION_NUMERIC if (a, 0, "pool_unseen", "count") in t]
    if not learned and not numeric:
        print("fig9 skipped: no run on the unseen sizes")
        return
    W, H = FULL, 0.95 + 0.2 * (len(learned) + len(numeric) + 2)
    bottom, top = 0.40, 0.48
    fig = plt.figure(figsize=(W, H))

    def panel(x0, w, **kw):
        return fig.add_axes([x0 / W, bottom / H, w / W, (H - bottom - top) / H], **kw)

    if learned:
        y = np.arange(len(learned))
        ax_a = panel(1.10, 1.45)
        ax_b = panel(2.65, 1.45, sharey=ax_a)
        for j, (ax, group, title) in enumerate(((ax_a, "pool_unseen", "Unseen sizes"),
                                                (ax_b, "dag_all", "DAGs of 3–4 SCCs"))):
            ax.axvline(0, color=ALWAYS, lw=0.6, ls=(0, (3, 2)), zorder=1)
            for metric, dy, filled in (("count", -0.14, True), ("fp_hd", 0.14, False)):
                for yi, a in zip(y, learned):
                    r = t.get((a, 0, group, metric))
                    if r is None:
                        continue
                    ax.plot([fl(r["lo"]), fl(r["hi"])], [yi + dy] * 2, color=OURS, lw=0.75, zorder=2)
                    ax.plot(fl(r["diff"]), yi + dy, ls="none", marker="o", ms=3.4,
                            mfc=OURS if filled else "white", mec=OURS, mew=0.75, zorder=3)
            ax.set_yticks(y)
            ax.set_yticklabels([ABLATION_NAME[a] for a in learned])
            ax.set_ylim(len(learned) - 0.45, -0.55)
            ax.margins(x=0.12)
            ax.set_xlabel("Ours minus ablation ($R$ = 0)")
            ax.set_title(title, loc="left")
            ax.tick_params(axis="y", length=0)
            grid_x(ax)
            letter(ax, "ab"[j], dx=-80 if j == 0 else -12)
        ax_b.tick_params(labelleft=False)
        fig.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3.4, mfc=OURS, mec=OURS, label="Exact count"),
                            Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=OURS, mew=0.75,
                                   label="Recall")],
                   loc="upper left", bbox_to_anchor=(1.10 / W, 1.0), ncol=2)

    ax = panel(5.35, 1.80)
    t_main = main_table()
    names, vals, colors, ys = ["Ours (ensemble)"], [], [OURS], [0.0]
    ref = learned[0] if learned else numeric[0]
    vals.append(fl(t[(ref, 0, "pool_unseen", "count")]["v2"]))
    y = 1.0
    for group, color in ((learned, OURS_LIGHT), (numeric, SOLVER)):
        for a in group:
            names.append(ABLATION_NAME[a])
            vals.append(fl(t[(a, 0, "pool_unseen", "count")]["value"]))
            colors.append(color)
            ys.append(y)
            y += 1.0
        y += 0.5
    ys = np.array(ys)
    ax.barh(ys, vals, color=colors, edgecolor="white", linewidth=0.5, height=0.72, zorder=2)
    for yi, v in zip(ys, vals):
        ax.text(v + 0.012, yi, f"{v:.2f}", ha="left", va="center", fontsize=5.5, color=INK,
                path_effects=WHITE_EDGE, zorder=5)
    maj = val(t_main, ("majority", 0, "pool_unseen", "count"))[0]
    ymax = ys.max() + 1.35
    if np.isfinite(maj):
        ax.axvline(maj, color=ALWAYS, lw=0.7, ls=(0, (3, 2)), zorder=3)
        ax.text(maj + 0.015, ys.max() + 0.95, NAME["majority"], ha="left", va="center", fontsize=5.5,
                color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels(names)
    ax.set_ylim(ymax, -0.6)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Exact count, unseen sizes ($R$ = 0)")
    ax.set_title("Every method", loc="left")
    ax.tick_params(axis="y", length=0)
    grid_x(ax)
    letter(ax, "c" if learned else "a", dx=-80)
    fig.legend(handles=[Patch(facecolor=OURS, edgecolor="none", label="Ours"),
                        Patch(facecolor=OURS_LIGHT, edgecolor="none", label="Learned ablation"),
                        Patch(facecolor=SOLVER, edgecolor="none", label="Non-learned baseline")],
               loc="upper left", bbox_to_anchor=(5.35 / W, 1.0), ncol=3, handlelength=1.0, columnspacing=0.9)
    save(fig, "fig9_ablation")


# ---------------------------------------------------------------------------
# fig10 and figS2: time against accuracy
# ---------------------------------------------------------------------------
def speed(s, name):
    rows = read("timing.csv")
    if not rows:
        print(f"{name} skipped: timing.csv is missing")
        return
    t = {(r["set"], r["method"], r["device"]): r for r in rows if r["set"] == s}
    if not t:
        print(f"{name} skipped: no timing on {s}")
        return
    ms = np.array([1e3 * fl(r["median_s"]) for r in t.values()])
    lo, hi = np.nanmin(ms) / 1.7, np.nanmax(ms) * 1.7
    fig = plt.figure(figsize=(FULL, 2.05))
    gs = fig.add_gridspec(1, 4, left=0.06, right=0.99, top=0.70, bottom=0.20, wspace=0.30)
    panels = (("count", "Exact count", "cuda"), ("count", "Exact count", "cpu"),
              ("fp_hd", "Recall", "cuda"), ("fp_hd", "Recall", "cpu"))
    for j, (metric, ylabel, dev) in enumerate(panels):
        ax = fig.add_subplot(gs[j])
        pts = [(1e3 * fl(t[(s, m, dev)]["median_s"]), fl(t[(s, m, dev)][metric]), n)
               for m, n in SPEED_NEWTON if (s, m, dev) in t]
        if pts:
            ax.plot([q[0] for q in pts], [q[1] for q in pts], color=SOLVER, lw=0.9, marker="o", ms=3.2, mfc=SOLVER,
                    mec="white", mew=0.4, zorder=3, clip_on=False)
            for xq, yq, n in pts:
                ax.annotate(str(n), (xq, yq), xytext=(0, -4.5), textcoords="offset points", ha="center",
                            va="top", fontsize=5.0, color=SOLVER)
        for m, _, marker, filled in SPEED_REFERENCE:
            r = t.get((s, m, dev))
            if r is not None:
                ax.plot(1e3 * fl(r["median_s"]), fl(r[metric]), ls="none", marker=marker, ms=3.6,
                        mfc=REFERENCE if filled else "white", mec=REFERENCE, mew=0.75, zorder=4, clip_on=False)
        for m, _, color, marker, filled in SPEED_LEARNED:
            r = t.get((s, m, dev))
            if r is not None:
                ax.plot(1e3 * fl(r["median_s"]), fl(r[metric]), ls="none", marker=marker, ms=4.2,
                        mfc=color if filled else "white", mec="white" if filled else color,
                        mew=0.45 if filled else 0.9, zorder=5, clip_on=False)
        log_ms_axis(ax, lo, hi)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        if j in (0, 2):
            ax.set_ylabel(ylabel)
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("Median time per network (ms)")
        ax.set_title(f"{ylabel}, {dict(DEVICES)[dev]}", loc="left")
        grid_y(ax)
        letter(ax, "abcd"[j], dx=-15 if j in (0, 2) else -10)
    handles = [Line2D([], [], ls="none", marker=mk, ms=4.2, mfc=c if f else "white", mec="white" if f else c,
                      mew=0.45 if f else 0.9, label=lab) for _, lab, c, mk, f in SPEED_LEARNED]
    handles.append(Line2D([], [], color=SOLVER, lw=0.9, marker="o", ms=3.2, mfc=SOLVER, mec="white", mew=0.4,
                          label="Newton multistart (8, 32, 128 seeds)"))
    handles += [Line2D([], [], ls="none", marker=mk, ms=3.6, mfc=REFERENCE if f else "white", mec=REFERENCE,
                       mew=0.75, label=lab) for _, lab, mk, f in SPEED_REFERENCE]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.text(0.99, 0.995, f"{genes(s)} genes", ha="right", va="top", fontsize=6.5, color=INK2)
    save(fig, name)


def fig10():
    speed("6p6", "fig10_speed")


def figS2():
    speed("4p4", "figS2_speed")


# ---------------------------------------------------------------------------
# figS1: true-count distribution
# ---------------------------------------------------------------------------
def figS1():
    dist = read("count_distribution.csv")
    share = {(r["set"], r["k"]): fl(r["share"]) for r in dist}
    fig, ax = plt.subplots(figsize=(120 * MM, 1.9))
    fig.subplots_adjust(left=0.10, right=0.99, top=0.74, bottom=0.20)
    ax.axvspan(-0.5, 2.5, color=SHADE, lw=0, zorder=0)
    bottom = np.zeros(len(SETS))
    for b in K_BINS + ("even",):
        v = np.array([share.get((s, b), 0.0) for s in SETS])
        ax.bar(range(len(SETS)), v, bottom=bottom, width=0.74, color=K_COLORS[b], edgecolor="white",
               linewidth=0.5, label="even (uncertified)" if b == "even" else b, zorder=2)
        bottom += v
    ax.set_xticks(range(len(SETS)))
    ax.set_xticklabels([SET_LABEL[s] for s in SETS])
    ax.set_xlim(-0.6, len(SETS) - 0.4)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Share of networks")
    ax.set_xlabel("Test composition (root + forced genes)")
    ax.legend(ncol=6, loc="lower left", bbox_to_anchor=(0, 1.02), title="True number of fixed points",
              title_fontsize=6, handlelength=1.0, columnspacing=0.8)
    save(fig, "figS1_counts")


def main():
    style()
    for f in (fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10, figS1, figS2):
        f()


if __name__ == "__main__":
    main()