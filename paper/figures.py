"""Unified PNAS figure and LaTeX table generator.

Reads strictly from verified evaluation logs under logs/eval/, logs/eval_final/,
logs/real/, logs/validation/, logs/timing/, and logs/homotopy/ (plus exact sample counts
from work/full/corpus{A,D}/cache), computing 10,000-resample paired bootstrap 95% CIs
(seed=0) directly from per-case CSVs.

Generates:
  Main figures (paper/figures/):
    - fig2_compositional_generalization.{pdf,png}
    - fig3_unseen_scc_scaling.{pdf,png}
    - fig4_method_ablations.{pdf,png}
    - fig5_biological_transfer.{pdf,png}
  SI Appendix figures (paper/figures/):
    - figS1_from_scratch_efficiency.{pdf,png}
    - figS2_method_ladder_full.{pdf,png}
    - figS3_operational_latency_deferral.{pdf,png}
    - figS4_error_diagnosis_boundaries.{pdf,png}
  Tables (paper/results/):
    - table1_main_benchmarks.{csv,tex}
    - table2_biological_transfer.{csv,tex}
    - tableS1_isolated_ablations.{csv,tex}
    - tableS2_from_scratch_efficiency.{csv,tex}
    - tableS3_latency_deferral.{csv,tex}

Usage:
    PYTHONPATH=$REPO python paper/figures.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import analysis
from data import ForcedDataset

FIG_DIR = REPO / "paper" / "figures"
RES_DIR = REPO / "paper" / "results"
EVAL_BASE = REPO / "logs" / "eval"
EVAL_FINAL = REPO / "logs" / "eval_final"

MM = 1.0 / 25.4
FULL = 183.0 * MM

# Colorblind-safe Okabe-Ito / Tol palette (shared with paper/schematics.py)
INK = "#1A1A1A"
INK2 = "#4D4D4D"
GRID = "#EBEBEB"
SHADE = "#EFF3F8"
RULE = "#BDBDBD"

C_BASE = "#7A7A7A"       # Baseline (Root+Forced, n<=6)
C_ROOT = "#56B4E9"       # Drop ForcedNet (Root-Only, n<=6)
C_FT6 = "#0072B2"        # + Active Forced-Frame FT (n<=6)
C_ACT8 = "#7570B3"       # + Active Scaling (n<=8) & Calib
C_OURS = "#009E73"       # Unified Method (Ours)
C_WHOLE = "#D55E00"      # Whole-Network GNN / Solver reference
C_RAND = "#E69F00"       # Uniform Random / Matched Control
C_FORCED = "#CC79A7"     # ForcedNet adapter arms

N_BOOT = 10000
BOOT_SEED = 0

METRICS = [
    ("count", "Count Exact"),
    ("fp_hd", "Position Recall (FP ≤ 0.5 dec)"),
    ("stab_acc", "Stability Accuracy"),
]

# Benchmark group definitions: (key, dir_kind, set_list)
GROUPS = {
    "train": ("pairs_dags", ["test_3p3", "test_2p4", "test_4p2"]),
    "g7": ("pairs_dags", ["test_3p4", "test_4p3"]),
    "g8": ("pairs_dags", ["test_4p4", "test_3p5", "test_5p3"]),
    "g9": ("pairs_dags", ["test_4p5"]),
    "4p4": ("pairs_dags", ["test_4p4"]),
    "5p5": ("pairs_dags", ["test_5p5"]),
    "6p6": ("pairs_dags", ["test_6p6"]),
    "unseen": ("pairs_dags", ["test_3p4", "test_4p3", "test_4p4", "test_3p5",
                              "test_5p3", "test_4p5", "test_5p5", "test_6p6"]),
    "dags": ("pairs_dags", ["test_dag_chain333", "test_dag_chain444", "test_dag_chain3333",
                            "test_dag_fanout333", "test_dag_fanin333", "test_dag_diamond3333"]),
    "scc7": ("unseen_scc", ["test_scc7"]),
    "scc8": ("unseen_scc", ["test_scc8"]),
    "scc9": ("unseen_scc", ["test_scc9"]),
    "scc10": ("unseen_scc", ["test_scc10"]),
    "scc_7_8": ("unseen_scc", ["test_scc7", "test_scc8"]),
    "scc_9_10": ("unseen_scc", ["test_scc9", "test_scc10"]),
    "pairs_7_8": ("unseen_scc", ["test_7p3", "test_7p4", "test_7p5", "test_8p4", "test_3p7", "test_4p8"]),
    "forced_7_8": ("unseen_scc", ["test_3p7", "test_4p8"]),
    "9p3": ("unseen_scc", ["test_9p3"]),
}

# Clean directory resolution for every arm
ARM_PATHS = {
    "baseline_ens": (EVAL_BASE / "ensemble", EVAL_FINAL / "unseen_scc/baseline_ens"),
    "root_only_ens": (EVAL_BASE / "root_only", EVAL_FINAL / "unseen_scc/root_only_ens"),
    "root_ft_n6_ens": (EVAL_FINAL / "pairs_dags/root_ft_active_infobatch_n6_ens",
                       EVAL_FINAL / "unseen_scc/root_ft_active_infobatch_n6_ens"),
    "active_n8_ens": (EVAL_FINAL / "pairs_dags/active_scaling_n8_ens",
                      EVAL_FINAL / "unseen_scc/active_scaling_n8_ens"),
    "unified_ens": (EVAL_FINAL / "pairs_dags/unified_ens",
                    EVAL_FINAL / "unseen_scc/unified_ens"),
    "whole_gnn": (EVAL_BASE / "whole", None),
    "baseline_seed0": (EVAL_BASE / "seed0", EVAL_FINAL / "unseen_scc/baseline_seed0"),
    "root_only_seed0": (EVAL_FINAL / "pairs_dags/root_only_seed0",
                        EVAL_FINAL / "unseen_scc/root_only_seed0"),
    "forced_random_seed0": (EVAL_FINAL / "pairs_dags/forced_random_seed0", None),
    "forced_active_seed0": (EVAL_FINAL / "pairs_dags/forced_active_seed0", None),
    "forced_active_infobatch_seed0": (EVAL_FINAL / "pairs_dags/forced_active_infobatch_seed0", None),
    "root_ft_random_n6_seed0": (EVAL_FINAL / "pairs_dags/root_ft_random_n6_seed0", None),
    "root_ft_active_n6_seed0": (EVAL_FINAL / "pairs_dags/root_ft_active_n6_seed0", None),
    "root_ft_active_infobatch_n6_seed0": (EVAL_FINAL / "pairs_dags/root_ft_active_infobatch_n6_seed0",
                                          EVAL_FINAL / "unseen_scc/root_ft_active_infobatch_n6_seed0"),
    "root_ft_random_n8_seed0": (EVAL_FINAL / "pairs_dags/root_ft_random_n8_seed0",
                                EVAL_FINAL / "unseen_scc/root_ft_random_n8_seed0"),
    "root_ft_active_infobatch_n8_seed0": (EVAL_FINAL / "pairs_dags/root_ft_active_infobatch_n8_seed0",
                                          EVAL_FINAL / "unseen_scc/root_ft_active_infobatch_n8_seed0"),
    "mean_loss_n8_seed0": (EVAL_FINAL / "pairs_dags/mean_loss_n8_seed0",
                           EVAL_FINAL / "unseen_scc/mean_loss_n8_seed0"),
    "unified_seed0": (EVAL_FINAL / "pairs_dags/unified_seed0",
                      EVAL_FINAL / "unseen_scc/unified_seed0"),
    "from_scratch_random_025x_seed0": (EVAL_FINAL / "pairs_dags/from_scratch_random_025x_seed0",
                                       EVAL_FINAL / "unseen_scc/from_scratch_random_025x_seed0"),
    "from_scratch_active_025x_seed0": (EVAL_FINAL / "pairs_dags/from_scratch_active_025x_seed0",
                                       EVAL_FINAL / "unseen_scc/from_scratch_active_025x_seed0"),
}


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 6.4,
        "axes.titlesize": 6.9,
        "axes.labelsize": 6.3,
        "xtick.labelsize": 5.6,
        "ytick.labelsize": 5.6,
        "legend.fontsize": 5.7,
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
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "legend.frameon": False,
        "legend.handlelength": 1.3,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.0,
    })


def panel_label(ax, letter, x=-0.14, y=1.14):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8.2, fontweight="bold",
            va="top", ha="left", color=INK)


def save_fig(fig, base_path):
    for ext in ("pdf", "png"):
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(f"{base_path}.{ext}", bbox_inches="tight", pad_inches=0.04, **kw)
    plt.close(fig)
    print(f"wrote {base_path}.pdf and .png", flush=True)


# ---------------------------------------------------------------------------
# Cached Paired Bootstrap Engines (10,000 resamples, seed=0)
# ---------------------------------------------------------------------------
_ARR_CACHE = {}
_SINGLE_CACHE = {}
_PAIRED_CACHE = {}


def load_synth_arrays(arm_id, gkey, R):
    ck = (arm_id, gkey, R)
    if ck not in _ARR_CACHE:
        kind, sets = GROUPS[gkey]
        dpath = ARM_PATHS[arm_id][0 if kind == "pairs_dags" else 1]
        assert dpath is not None, f"{arm_id} has no {kind} logs"
        _ARR_CACHE[ck] = analysis.load_group(str(dpath.parent), dpath.name, sets, R)
    return _ARR_CACHE[ck]


def eval_single(arm_id, gkey, R):
    ck = (arm_id, gkey, R)
    if ck not in _SINGLE_CACHE:
        arr = load_synth_arrays(arm_id, gkey, R)
        pts, reps = analysis.bootstrap([arr], N_BOOT, np.random.default_rng(BOOT_SEED))
        out = {"n": int(arr["n_gt"].size)}
        for mk, _ in METRICS:
            lo, hi = np.percentile(reps[0][mk], [2.5, 97.5])
            out[mk] = (float(pts[0][mk]), float(lo), float(hi))
        _SINGLE_CACHE[ck] = out
    return _SINGLE_CACHE[ck]


def eval_paired(arm_a, arm_b, gkey, R):
    ck = (arm_a, arm_b, gkey, R)
    if ck not in _PAIRED_CACHE:
        da = load_synth_arrays(arm_a, gkey, R)
        db = load_synth_arrays(arm_b, gkey, R)
        assert np.array_equal(da["n_gt"], db["n_gt"]), f"GT mismatch {arm_a} vs {arm_b} on {gkey}"
        pts, reps = analysis.bootstrap([da, db], N_BOOT, np.random.default_rng(BOOT_SEED))
        out = {}
        for mk, _ in METRICS:
            d = reps[0][mk] - reps[1][mk]
            lo, hi = np.percentile(d, [2.5, 97.5])
            out[mk] = (float(pts[0][mk] - pts[1][mk]), float(lo), float(hi))
        _PAIRED_CACHE[ck] = out
    return _PAIRED_CACHE[ck]


def load_real_arrays(arm_tag, R, names):
    cols = ("n_gt", "count_exact", "fp_hits", "fp_hits_random", "stable_acc", "stable_count_exact", "certified")
    d = REPO / f"logs/real/ensemble_r{R}" if arm_tag == "baseline" else EVAL_FINAL / f"bio_ops/real_grn/{arm_tag}_r{R}"
    out = {k: [] for k in cols}
    for nm in names:
        with open(d / f"{nm}.csv", newline="") as fh:
            for r in csv.DictReader(fh):
                for k in cols:
                    out[k].append(float(r[k]))
    return {k: np.array(v, dtype=np.float64) for k, v in out.items()}


def boot_real(da, db=None):
    if db is None:
        pts, reps = analysis.bootstrap([da], N_BOOT, np.random.default_rng(BOOT_SEED))
        return {mk: (float(pts[0][mk]), *map(float, np.percentile(reps[0][mk], [2.5, 97.5]))) for mk, _ in METRICS}
    assert np.array_equal(da["n_gt"], db["n_gt"])
    pts, reps = analysis.bootstrap([da, db], N_BOOT, np.random.default_rng(BOOT_SEED))
    return {mk: (float(pts[0][mk] - pts[1][mk]), *map(float, np.percentile(reps[0][mk] - reps[1][mk], [2.5, 97.5])))
            for mk, _ in METRICS}


def load_racipe_arrays(arm_tag, subset, R, nets):
    d_root = EVAL_FINAL / f"bio_ops/racipe/{arm_tag}_{subset}_r{R}"
    cols = ("count_exact", "set_exact", "fp_hits", "n_gt", "n_pred",
            "stable_hits", "stable_gt", "stable_pred", "pattern_hits", "patterns")
    out = {k: [] for k in cols}
    for net in nets:
        with open(d_root / f"{net}.csv", newline="") as fh:
            for r in csv.DictReader(fh):
                for k in cols:
                    out[k].append(float(r[k]))
    return {k: np.array(v, dtype=np.float64) for k, v in out.items()}


def _racipe_stats(d, idx):
    ngt = np.maximum(d["n_gt"][idx].sum(1), 1.0)
    npred = np.maximum(d["n_pred"][idx].sum(1), 1.0)
    sgt = np.maximum(d["stable_gt"][idx].sum(1), 1.0)
    pats = np.maximum(d["patterns"][idx].sum(1), 1.0)
    return {
        "count": d["count_exact"][idx].mean(1),
        "recall": d["fp_hits"][idx].sum(1) / ngt,
        "precision": d["fp_hits"][idx].sum(1) / npred,
        "stable_recall": d["stable_hits"][idx].sum(1) / sgt,
        "pattern_recall": d["pattern_hits"][idx].sum(1) / pats,
    }


def boot_racipe(da, db):
    assert np.array_equal(da["n_gt"], db["n_gt"])
    n = da["n_gt"].size
    rng = np.random.default_rng(BOOT_SEED)
    ar = np.arange(n)[None]
    pa = {k: float(v[0]) for k, v in _racipe_stats(da, ar).items()}
    pb = {k: float(v[0]) for k, v in _racipe_stats(db, ar).items()}
    ra, rd = {k: [] for k in pa}, {k: [] for k in pa}
    for s in range(0, N_BOOT, 1000):
        idx = rng.integers(0, n, (min(1000, N_BOOT - s), n))
        ma, mb = _racipe_stats(da, idx), _racipe_stats(db, idx)
        for k in pa:
            ra[k].append(ma[k])
            rd[k].append(ma[k] - mb[k])
    out = {}
    for k in pa:
        alo, ahi = np.percentile(np.concatenate(ra[k]), [2.5, 97.5])
        dlo, dhi = np.percentile(np.concatenate(rd[k]), [2.5, 97.5])
        out[k] = {"val": pa[k], "lo": float(alo), "hi": float(ahi),
                  "ref": pb[k], "delta": float(pa[k] - pb[k]),
                  "ci_lo": float(dlo), "ci_hi": float(dhi)}
    return out


# ---------------------------------------------------------------------------
# Figure 2: Compositional Generalization vs. Whole-Network GNN + Deferral
# ---------------------------------------------------------------------------
def plot_fig2():
    sel = json.loads((EVAL_FINAL / "bio_ops/select/select_ltt.json").read_text())
    fig = plt.figure(figsize=(FULL, 162.0 * MM))
    gs = GridSpec(
        3, 3, figure=fig,
        height_ratios=[1.05, 1.05, 0.98],
        hspace=0.45, wspace=0.25,
        left=0.07, right=0.985, top=0.91, bottom=0.088,
    )

    size_grps = [
        ("train", "6g\nTrain"),
        ("g7", "7g\n(3+4)"),
        ("g8", "8g\n(4+4)"),
        ("g9", "9g\n(4+5)"),
        ("5p5", "10g\n(5+5)"),
        ("6p6", "12g\n(6+6)"),
        ("dags", "DAGs\n9–12g"),
    ]
    xs = np.arange(len(size_grps))

    series = [
        ("whole_gnn", "Whole-Network GNN (10.4M)", C_WHOLE, "^", "--"),
        ("baseline_ens", "Baseline (Root+Forced, n≤6)", C_BASE, "s", "-"),
        ("unified_ens", "Unified Method (Ours, 3-seed)", C_OURS, "o", "-"),
    ]

    for r_idx, R in enumerate((0, 15)):
        row_lbl = "R = 0 (Pure ML)" if R == 0 else "R = 15 (Newton-Polished)"
        for c_idx, (mk, mtitle) in enumerate(METRICS):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            ax.axvspan(-0.48, 0.48, color="#F4F6F8", zorder=0)
            ax.axvspan(len(size_grps) - 1.48, len(size_grps) - 0.52, color=SHADE, zorder=0)
            ax.axvline(len(size_grps) - 1.5, color=RULE, lw=0.6, ls=":", zorder=1)
            ax.grid(axis="y", color=GRID, lw=0.5, zorder=1)
            ax.set_axisbelow(True)

            for aid, lbl, col, mkr, ls in series:
                pts_x, vals, elo, ehi = [], [], [], []
                for gi, (gk, _) in enumerate(size_grps):
                    if aid == "whole_gnn" and gk == "dags":
                        continue
                    v, lo, hi = eval_single(aid, gk, R)[mk]
                    pts_x.append(gi)
                    vals.append(v)
                    elo.append(max(0.0, v - lo))
                    ehi.append(max(0.0, hi - v))
                ax.errorbar(pts_x, vals, yerr=[elo, ehi], color=col, marker=mkr, linestyle=ls,
                            markersize=3.6, lw=1.15, capsize=1.5, elinewidth=0.6,
                            markeredgecolor="white", markeredgewidth=0.4, zorder=4)

            # Star markers where Unified Method significantly beats Baseline
            for gi, (gk, _) in enumerate(size_grps):
                d, dlo, _ = eval_paired("unified_ens", "baseline_ens", gk, R)[mk]
                if dlo > 0.0:
                    hi_y = eval_single("unified_ens", gk, R)[mk][2]
                    ax.text(gi, min(hi_y + 0.025, 0.995), "*", ha="center", va="bottom",
                            fontsize=6.5, fontweight="bold", color=C_OURS)

            ax.set_xticks(xs)
            ax.set_xticklabels([gl for _, gl in size_grps], fontsize=5.0)
            ax.set_xlim(-0.55, len(size_grps) - 0.45)
            ax.set_ylim(-0.03, 1.05)
            if r_idx == 0:
                ax.set_title(mtitle, fontweight="bold", pad=4)
            if c_idx == 0:
                ax.set_ylabel(row_lbl, fontweight="bold")
                panel_label(ax, "a" if r_idx == 0 else "b", x=-0.24, y=1.14)
            if r_idx == 0 and c_idx == 0:
                ax.annotate("Whole-GNN\ncollapses\nat ≥9 genes", xy=(4.0, 0.03), xytext=(4.35, 0.34),
                            fontsize=4.9, color=C_WHOLE, fontweight="bold", ha="center",
                            arrowprops=dict(arrowstyle="->", color=C_WHOLE, lw=0.7))

    # Row 3: Panel (c) Learn-then-Test Selective Deferral (spanning columns cleanly)
    gs_bot = gs[2, :].subgridspec(1, 2, wspace=0.28)
    ax_rc = fig.add_subplot(gs_bot[0, 0])
    ax_ltt = fig.add_subplot(gs_bot[0, 1])

    # (c-left) Risk-Coverage Curve on Unseen Pairs (7-12g, R=0)
    for key, lbl, col, ls in (
        ("baseline", "Baseline (Root+Forced, n≤6)", C_BASE, "--"),
        ("ours", "Unified Method (Ours)", C_OURS, "-"),
    ):
        rc = sel["rc_curves"][key]["0"]["unseen"]
        aurc = sel["aurc"][key]["0"]["unseen"]["aurc"]
        ax_rc.plot(rc["cov"], rc["risk"], color=col, ls=ls, lw=1.3,
                   label=f"{lbl} (AURC {aurc:.3f})")
        pt = sel["ltt"][key]["0"]["0.10"]["pool_unseen"]
        ax_rc.scatter([pt["cov"]], [pt["risk"]], color=col, edgecolor="white", s=26, zorder=6)

    ax_rc.axhline(0.10, color=C_WHOLE, lw=0.75, ls=":", zorder=2)
    ax_rc.text(0.06, 0.106, "Target risk α = 0.10", fontsize=5.1, color=C_WHOLE, fontweight="bold")
    p_b = sel["ltt"]["baseline"]["0"]["0.10"]["pool_unseen"]
    p_o = sel["ltt"]["ours"]["0"]["0.10"]["pool_unseen"]
    ax_rc.annotate(f"+{(p_o['cov']-p_b['cov'])*100:.1f} pp coverage\nat α = 0.10",
                   xy=(p_o["cov"], p_o["risk"]), xytext=(0.45, 0.155),
                   fontsize=5.2, fontweight="bold", color=C_OURS,
                   arrowprops=dict(arrowstyle="->", color=C_OURS, lw=0.75))
    ax_rc.set_xlim(0.04, 1.01)
    ax_rc.set_ylim(0.0, 0.25)
    ax_rc.set_xlabel("Accepted coverage (fraction handled without solver)")
    ax_rc.set_ylabel("Empirical count error on accepted")
    ax_rc.set_title("Unseen Pairs (7–12g): Risk–Coverage Curve (R = 0)", fontweight="bold", pad=4)
    ax_rc.grid(color=GRID, lw=0.5)
    ax_rc.legend(loc="upper left", fontsize=5.2)
    panel_label(ax_rc, "c", x=-0.15, y=1.15)

    # (c-right) Accepted Coverage across Target Risk Levels alpha
    alphas = ["0.05", "0.10", "0.15", "0.20"]
    xa = np.arange(len(alphas))
    w = 0.19
    configs = [
        ("baseline", "pool_train", "Baseline (Train)", "#B0B0B0"),
        ("ours", "pool_train", "Ours (Train)", C_FT6),
        ("baseline", "pool_unseen", "Baseline (Unseen)", C_BASE),
        ("ours", "pool_unseen", "Ours (Unseen)", C_OURS),
    ]
    for ci, (ak, pk, lbl, col) in enumerate(configs):
        offs = (ci - 1.5) * w
        vals = [sel["ltt"][ak]["0"][a][pk]["cov"] for a in alphas]
        ax_ltt.bar(xa + offs, vals, width=w, color=col, edgecolor="white", lw=0.35, label=lbl)
    ax_ltt.set_xticks(xa)
    ax_ltt.set_xticklabels([f"α = {a}" for a in alphas], fontsize=5.6)
    ax_ltt.set_ylim(0.0, 1.05)
    ax_ltt.set_ylabel("Accepted coverage (all risks ≤ α)")
    ax_ltt.set_title("Learn-then-Test Certified Coverage (δ = 0.10, R = 0)", fontweight="bold", pad=4)
    ax_ltt.grid(axis="y", color=GRID, lw=0.5)
    ax_ltt.set_axisbelow(True)
    ax_ltt.legend(loc="upper left", ncol=2, fontsize=5.0)

    # Top shared legend for panels (a)-(b)
    leg_h = [
        Line2D([0], [0], color=col, marker=mkr, ls=ls, markersize=4.2, lw=1.2,
               markeredgecolor="white", markeredgewidth=0.4, label=lbl)
        for _, lbl, col, mkr, ls in series
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.52, 0.985), ncol=3, fontsize=5.9)
    fig.text(0.50, 0.008,
             "Error bars: 95% bootstrap CIs (10,000 resamples). * p < 0.05 (paired 95% CI > 0) for Unified Method vs. Baseline (Root+Forced, n≤6).",
             ha="center", va="bottom", fontsize=5.1, color=INK2)
    save_fig(fig, FIG_DIR / "fig2_compositional_generalization")


# ---------------------------------------------------------------------------
# Figure 3: Scaling to Large (n=7,8) & Strictly Unseen (n=9*,10*) SCC Sizes
# ---------------------------------------------------------------------------
def plot_fig3():
    fig = plt.figure(figsize=(FULL, 118.0 * MM))
    gs = GridSpec(2, 3, figure=fig, hspace=0.44, wspace=0.25,
                  left=0.07, right=0.985, top=0.875, bottom=0.09)

    grps = [
        ("scc7", "SCC\n7"),
        ("scc8", "SCC\n8"),
        ("scc9", "SCC\n9*"),
        ("scc10", "SCC\n10*"),
        ("pairs_7_8", "Pairs\n(7,8)"),
        ("forced_7_8", "3+7 &\n4+8"),
        ("9p3", "9+3*"),
    ]
    arms = [
        ("baseline_ens", "Baseline (Root+Forced, n≤6)", C_BASE),
        ("root_only_ens", "Drop ForcedNet (Root-Only, n≤6)", C_ROOT),
        ("active_n8_ens", "+ Active Scaling (n≤8) & Calib", C_ACT8),
        ("unified_ens", "Unified Method (Ours)", C_OURS),
    ]
    xg = np.arange(len(grps))
    bw = 0.19

    for r_idx, R in enumerate((0, 15)):
        row_lbl = "R = 0 (Pure ML)" if R == 0 else "R = 15 (Newton-Polished)"
        for c_idx, (mk, mtitle) in enumerate(METRICS):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            # Shade strictly unseen SCC 9*, 10* and 9+3*
            ax.axvspan(1.52, 3.48, color=SHADE, zorder=0)
            ax.axvspan(5.52, 6.48, color=SHADE, zorder=0)
            ax.axvline(3.5, color=RULE, lw=0.7, ls="--", zorder=1)
            ax.grid(axis="y", color=GRID, lw=0.5, zorder=1)
            ax.set_axisbelow(True)

            for ai, (aid, _, col) in enumerate(arms):
                offs = (ai - 1.5) * bw
                vals, elo, ehi = [], [], []
                for gk, _ in grps:
                    v, lo, hi = eval_single(aid, gk, R)[mk]
                    vals.append(v)
                    elo.append(max(0.0, v - lo))
                    ehi.append(max(0.0, hi - v))
                ax.bar(xg + offs, vals, width=bw, color=col, edgecolor="white", lw=0.35, zorder=3)
                ax.errorbar(xg + offs, vals, yerr=[elo, ehi], fmt="none",
                            ecolor=INK, elinewidth=0.5, capsize=1.1, capthick=0.5, zorder=4)

            # Star markers where Unified Method beats Baseline
            for gi, (gk, _) in enumerate(grps):
                d, dlo, _ = eval_paired("unified_ens", "baseline_ens", gk, R)[mk]
                if dlo > 0.0:
                    top_y = eval_single("unified_ens", gk, R)[mk][2]
                    ax.text(gi + 1.5 * bw, min(top_y + 0.015, 0.995), "*",
                            ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_OURS)

            ax.set_xticks(xg)
            ax.set_xticklabels([gl for _, gl in grps], fontsize=5.0)
            ax.set_xlim(-0.55, len(grps) - 0.45)
            ax.set_ylim(0.18 if R == 0 else 0.25, 1.06)
            if r_idx == 0:
                ax.set_title(mtitle, fontweight="bold", pad=4)
                ax.text(2.5, 1.02, "Unseen SCCs\n(0 train)", ha="center", va="top",
                        fontsize=4.6, color=INK2, style="italic")
                if c_idx == 0:
                    ax.text(6.0, 1.02, "Unseen", ha="center", va="top",
                            fontsize=4.5, color=INK2, style="italic")
            if c_idx == 0:
                ax.set_ylabel(row_lbl, fontweight="bold")
                panel_label(ax, "a" if r_idx == 0 else "b", x=-0.24, y=1.14)

    handles = [Patch(facecolor=col, edgecolor="white", label=lbl) for _, lbl, col in arms]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.985), ncol=2, fontsize=5.8)
    fig.text(0.50, 0.01,
             "3-seed ensembles. Shaded columns (*): n = 9, 10 topologies never appear in any training or active pool. "
             "* p < 0.05 (95% paired CI > 0) vs. Baseline (Root+Forced, n≤6).",
             ha="center", va="bottom", fontsize=5.0, color=INK2)
    save_fig(fig, FIG_DIR / "fig3_unseen_scc_scaling")


# ---------------------------------------------------------------------------
# Figure 4: 2x2 Isolated Single-Seed (seed=0) Method Ablations
# ---------------------------------------------------------------------------
def plot_fig4():
    tim = json.loads((EVAL_FINAL / "metadata/training_timings.json").read_text())
    yld = json.loads((EVAL_FINAL / "metadata/active_yield_stats.json").read_text())

    fig = plt.figure(figsize=(FULL, 146.0 * MM))
    gs = GridSpec(2, 2, figure=fig, hspace=0.48, wspace=0.28,
                  left=0.07, right=0.985, top=0.935, bottom=0.092)

    # --- Panel (a): Frozen Adapter Ceiling vs. Unfrozen Unified RootNet (R=0 FP-HD) ---
    ax_a = fig.add_subplot(gs[0, 0])
    a_arms = [
        ("baseline_seed0", "Baseline\n(Root+Forced)", C_BASE),
        ("forced_random_seed0", "ForcedNet\n+Random", "#D9A8C4"),
        ("forced_active_seed0", "ForcedNet\n+Active", C_FORCED),
        ("forced_active_infobatch_seed0", "ForcedNet\n+Act+IB", "#9E4B7A"),
        ("root_ft_active_infobatch_n6_seed0", "Unfrozen FT\n(n≤6)", C_FT6),
        ("unified_seed0", "Unified\n(Ours, n≤8)", C_OURS),
    ]
    a_grps = [("6p6", "6+6"), ("unseen", "Unseen Pairs"), ("dags", "DAGs")]
    xg_a = np.arange(len(a_arms))
    bw_a = 0.25
    grp_cols = [C_WHOLE, C_FT6, C_OURS]
    # Plot Unseen Pairs FP-HD as clean bars + dashed Root-Only ceiling line, with 6+6 and DAGs markers!
    vals_u = [eval_single(a, "unseen", 0)["fp_hd"][0] for a, _, _ in a_arms]
    elo_u = [eval_single(a, "unseen", 0)["fp_hd"][0] - eval_single(a, "unseen", 0)["fp_hd"][1] for a, _, _ in a_arms]
    ehi_u = [eval_single(a, "unseen", 0)["fp_hd"][2] - eval_single(a, "unseen", 0)["fp_hd"][0] for a, _, _ in a_arms]
    ax_a.bar(xg_a, vals_u, width=0.58, color=[c for _, _, c in a_arms], edgecolor="white", lw=0.4, zorder=3)
    ax_a.errorbar(xg_a, vals_u, yerr=[elo_u, ehi_u], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=4)

    # Dashed reference line: Drop ForcedNet (Root-Only, n<=6, seed=0)
    ro_u = eval_single("root_only_seed0", "unseen", 0)["fp_hd"][0]
    ax_a.axhline(ro_u, color=C_ROOT, lw=1.15, ls="--", zorder=5)
    ax_a.annotate(f"Drop ForcedNet (Root-Only, n≤6): {ro_u:.3f}",
                  xy=(1.5, ro_u + 0.001), xytext=(1.5, 0.734),
                  fontsize=4.9, fontweight="bold", color=C_FT6, va="center", ha="center",
                  bbox=dict(boxstyle="round,pad=0.2", fc="#EAF3FA", ec=C_ROOT, lw=0.5),
                  arrowprops=dict(arrowstyle="->", color=C_ROOT, lw=0.75))
    for i, v in enumerate(vals_u):
        ax_a.text(i, v + ehi_u[i] + 0.005, f"{v:.3f}", ha="center", va="bottom",
                  fontsize=4.85, fontweight=("bold" if i >= 4 else "normal"),
                  color=(C_OURS if i == 5 else INK))
    ax_a.set_xticks(xg_a)
    ax_a.set_xticklabels([lb.replace("+Act+IB", "+Act+Prune") for _, lb, _ in a_arms], fontsize=4.9)
    ax_a.set_ylim(0.58, 0.765)
    ax_a.set_ylabel("Unseen Pairs FP-HD (R = 0)")
    ax_a.set_title("Frozen Adapter Ceiling vs. Unfrozen RootNet", fontweight="bold", pad=5)
    ax_a.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.axvspan(-0.45, 3.45, color="#FDF7FA", zorder=0)
    ax_a.text(1.5, 0.592, "Frozen 10.4M backbone plateau", ha="center", va="bottom",
              fontsize=4.9, color="#9E4B7A", style="italic")
    panel_label(ax_a, "a", x=-0.16, y=1.13)

    # --- Panel (b): Power-SBAL Active vs. Matched-Budget Uniform Random (Paired Deltas) ---
    ax_b = fig.add_subplot(gs[0, 1])
    b_rows = [
        ("n≤6: Train", "root_ft_active_n6_seed0", "root_ft_random_n6_seed0", "train"),
        ("n≤6: Unseen", "root_ft_active_n6_seed0", "root_ft_random_n6_seed0", "unseen"),
        ("n≤6: DAGs", "root_ft_active_n6_seed0", "root_ft_random_n6_seed0", "dags"),
        ("n≤8: Unseen", "root_ft_active_infobatch_n8_seed0", "root_ft_random_n8_seed0", "unseen"),
        ("n≤8: Pairs 7–8", "root_ft_active_infobatch_n8_seed0", "root_ft_random_n8_seed0", "pairs_7_8"),
        ("n≤8: SCC 9–10*", "root_ft_active_infobatch_n8_seed0", "root_ft_random_n8_seed0", "scc_9_10"),
    ]
    yb = np.arange(len(b_rows))
    ax_b.axvline(0.0, color=INK2, lw=0.75, ls="--", zorder=1)
    ax_b.axhline(2.5, color=RULE, lw=0.6, ls=":", zorder=1)
    ax_b.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    mk_styles = [
        ("count", "Count", C_FT6, "o", -0.20),
        ("fp_hd", "FP-HD", C_OURS, "s", 0.0),
        ("stab_acc", "Stability", C_ACT8, "^", 0.20),
    ]
    for mk, mlbl, col, mkr, dy in mk_styles:
        ds, elo, ehi = [], [], []
        for _, aa, ab, gk in b_rows:
            d, lo, hi = eval_paired(aa, ab, gk, 0)[mk]
            ds.append(100.0 * d)
            elo.append(max(0.0, 100.0 * (d - lo)))
            ehi.append(max(0.0, 100.0 * (hi - d)))
        ax_b.errorbar(ds, yb + dy, xerr=[elo, ehi], fmt=mkr, color=col, markersize=3.4,
                      lw=0.85, capsize=1.5, markeredgecolor="white", markeredgewidth=0.3, label=mlbl, zorder=4)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in b_rows], fontsize=5.3)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-3.2, 6.2)
    ax_b.set_xlabel("Paired Δ (Active − Random, percentage points, R = 0)")
    ax_b.set_title("Power-SBAL Active vs. Matched Random", fontweight="bold", pad=5)
    ax_b.legend(loc="lower right", fontsize=5.0)
    # Compact yield annotation
    k3_n6 = yld["n6_active_400k"]["by_n"]["6"]["frac_k_ge_3"] / yld["n6_random_400k"]["by_n"]["6"]["frac_k_ge_3"]
    k3_n8 = yld["n8_active_round1"]["by_n"]["8"]["frac_k_ge_3"] / yld["n8_random_matched"]["by_n"]["8"]["frac_k_ge_3"]
    ax_b.text(0.98, 0.97, f"k≥3 yield: {k3_n6:.1f}× (n=6), {k3_n8:.1f}× (n=8)",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=4.8,
              color=C_OURS, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.2", fc="#E8F7F2", ec=C_OURS, lw=0.4))
    panel_label(ax_b, "b", x=-0.20, y=1.13)

    # --- Panel (c): InfoBatch Dynamic Pruning (Step Savings + Lossless Accuracy) ---
    gs_c = gs[1, 0].subgridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.22)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])

    regimes = [
        ("Forced\n(n≤6)", tim["forced_active_infobatch_seed0"]["total_steps"] / tim["forced_active_seed0"]["total_steps"],
         tim["forced_active_infobatch_seed0"]["elapsed_s"] / tim["forced_active_seed0"]["elapsed_s"]),
        ("Root FT\n(n≤6)", tim["root_ft_active_infobatch_n6_seed0"]["total_steps"] / tim["root_ft_active_n6_seed0"]["total_steps"],
         tim["root_ft_active_infobatch_n6_seed0"]["elapsed_s"] / tim["root_ft_active_n6_seed0"]["elapsed_s"]),
        ("Root FT\n(n≤8)", tim["root_ft_active_infobatch_n8_seed0"]["total_steps"] / tim["root_ft_random_n8_seed0"]["total_steps"],
         tim["root_ft_active_infobatch_n8_seed0"]["elapsed_s"] / tim["root_ft_random_n8_seed0"]["elapsed_s"]),
        ("Scratch\n(0.25×)", tim["from_scratch_active_025x_seed0"]["total_steps"] / tim["from_scratch_random_025x_seed0"]["total_steps"],
         tim["from_scratch_active_025x_seed0"]["elapsed_s"] / tim["from_scratch_random_025x_seed0"]["elapsed_s"]),
    ]
    xr = np.arange(len(regimes))
    ax_c1.axhline(100.0, color=C_BASE, lw=0.8, ls="--", zorder=1)
    s_pct = [100.0 * r[1] for r in regimes]
    t_pct = [100.0 * r[2] for r in regimes]
    ax_c1.bar(xr - 0.18, s_pct, width=0.34, color=C_OURS, edgecolor="white", lw=0.35, label="Steps", zorder=3)
    ax_c1.bar(xr + 0.18, t_pct, width=0.34, color=C_ROOT, edgecolor="white", lw=0.35, label="GPU Time", zorder=3)
    for i, sv in enumerate(s_pct):
        ax_c1.text(i - 0.18, sv + 1.8, f"−{100-sv:.0f}%", ha="center", va="bottom",
                   fontsize=4.6, fontweight="bold", color=C_OURS)
    ax_c1.set_xticks(xr)
    ax_c1.set_xticklabels([r[0] for r in regimes], fontsize=4.7)
    ax_c1.set_ylim(0, 118)
    ax_c1.set_ylabel("% of Standard Sampler")
    ax_c1.set_title("InfoBatch Savings", fontweight="bold", pad=5)
    ax_c1.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_c1.set_axisbelow(True)
    ax_c1.legend(loc="lower left", fontsize=4.6)
    panel_label(ax_c1, "c", x=-0.34, y=1.13)

    # Identical-data accuracy delta (InfoBatch - Standard on RootNet FT n<=6 & ForcedNet n<=6)
    c2_rows = [
        ("Root FT:\nTrain", "root_ft_active_infobatch_n6_seed0", "root_ft_active_n6_seed0", "train"),
        ("Root FT:\nUnseen", "root_ft_active_infobatch_n6_seed0", "root_ft_active_n6_seed0", "unseen"),
        ("Root FT:\nDAGs", "root_ft_active_infobatch_n6_seed0", "root_ft_active_n6_seed0", "dags"),
        ("Forced:\nUnseen", "forced_active_infobatch_seed0", "forced_active_seed0", "unseen"),
    ]
    yc2 = np.arange(len(c2_rows))
    ax_c2.axvline(0.0, color=INK2, lw=0.75, ls="--", zorder=1)
    ax_c2.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    for mk, mlbl, col, mkr, dy in mk_styles:
        ds, elo, ehi = [], [], []
        for _, aa, ab, gk in c2_rows:
            d, lo, hi = eval_paired(aa, ab, gk, 0)[mk]
            ds.append(100.0 * d)
            elo.append(max(0.0, 100.0 * (d - lo)))
            ehi.append(max(0.0, 100.0 * (hi - d)))
        ax_c2.errorbar(ds, yc2 + dy, xerr=[elo, ehi], fmt=mkr, color=col, markersize=3.0,
                       lw=0.8, capsize=1.3, markeredgecolor="white", markeredgewidth=0.3, zorder=4)
    ax_c2.set_yticks(yc2)
    ax_c2.set_yticklabels([r[0] for r in c2_rows], fontsize=4.8)
    ax_c2.invert_yaxis()
    ax_c2.set_xlim(-3.2, 2.8)
    ax_c2.set_xlabel("Δ Acc (pp, same data)")
    ax_c2.set_title("Lossless Pruning (R = 0)", fontweight="bold", pad=5)

    # --- Panel (d): Worst-Gene (L_inf) & Relative-ODE Supervision (Matched Data, seed=0) ---
    ax_d = fig.add_subplot(gs[1, 1])
    d_grps = [
        ("6p6", "6+6"),
        ("unseen", "Unseen\nPairs"),
        ("dags", "DAGs"),
        ("scc_7_8", "SCC\n7–8"),
        ("pairs_7_8", "Pairs\n(7,8)"),
        ("scc_9_10", "SCC\n9–10*"),
        ("9p3", "9+3*"),
    ]
    yd = np.arange(len(d_grps))
    ax_d.axvline(0.0, color=INK2, lw=0.75, ls="--", zorder=1)
    ax_d.axhspan(4.55, 6.45, color=SHADE, zorder=0)
    ax_d.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    for R, mfc_mode, offset_scale in ((0, True, -0.14), (15, False, +0.14)):
        for mk, mlbl, col, mkr, dy_m in (("fp_hd", "FP-HD", C_OURS, "s", 0.0), ("count", "Count", C_FT6, "o", 0.0)):
            dy = (-0.17 if mk == "fp_hd" else 0.17) + (0.0 if R == 0 else (0.08 if mk == "fp_hd" else -0.08))
            ds, elo, ehi = [], [], []
            for gk, _ in d_grps:
                d, lo, hi = eval_paired("unified_seed0", "mean_loss_n8_seed0", gk, R)[mk]
                ds.append(100.0 * d)
                elo.append(max(0.0, 100.0 * (d - lo)))
                ehi.append(max(0.0, 100.0 * (hi - d)))
            ax_d.errorbar(ds, yd + dy, xerr=[elo, ehi], fmt=mkr, color=col,
                          markerfacecolor=(col if mfc_mode else "white"),
                          markersize=3.4, lw=0.85, capsize=1.4, zorder=4)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([gl.replace("\n", " ") for _, gl in d_grps], fontsize=5.3)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-3.2, 9.2)
    ax_d.set_xlabel("Paired Δ (+ L∞ & Rel-ODE − Mean Loss, pp)")
    ax_d.set_title("Worst-Gene (L∞) & Relative-ODE Loss", fontweight="bold", pad=5)
    leg_d = [
        Line2D([0], [0], color=C_OURS, marker="s", markerfacecolor=C_OURS, markersize=3.8, lw=0.8, label="FP-HD (R=0)"),
        Line2D([0], [0], color=C_OURS, marker="s", markerfacecolor="white", markersize=3.8, lw=0.8, label="FP-HD (R=15)"),
        Line2D([0], [0], color=C_FT6, marker="o", markerfacecolor=C_FT6, markersize=3.8, lw=0.8, label="Count (R=0)"),
    ]
    ax_d.legend(handles=leg_d, loc="upper right", fontsize=4.8)
    panel_label(ax_d, "d", x=-0.20, y=1.13)

    fig.text(0.50, 0.008,
             "All four panels isolate single-seed (seed = 0) controlled ablations with 95% paired bootstrap CIs (10,000 resamples). Shaded rows (*): unseen SCC sizes n = 9, 10.",
             ha="center", va="bottom", fontsize=5.0, color=INK2)
    save_fig(fig, FIG_DIR / "fig4_method_ablations")


# ---------------------------------------------------------------------------
# Figure 5: Zero-Shot Transfer to Published Biological GRNs & RACIPE Circuits
# ---------------------------------------------------------------------------
def plot_fig5():
    with open(REPO / "logs/real/ensemble_r0/summary.csv", newline="") as fh:
        rrows = list(csv.DictReader(fh))
    real_grps = [
        ("All\n84", [r["name"] for r in rrows]),
        ("2–6\n(57)", [r["name"] for r in rrows if 2 <= int(r["max_scc"]) <= 6]),
        ("7–10\n(27)", [r["name"] for r in rrows if 7 <= int(r["max_scc"]) <= 10]),
        ("n=7\n(7)", [r["name"] for r in rrows if int(r["max_scc"]) == 7]),
        ("n=8\n(5)", [r["name"] for r in rrows if int(r["max_scc"]) == 8]),
        ("n=9*\n(8)", [r["name"] for r in rrows if int(r["max_scc"]) == 9]),
        ("n=10*\n(7)", [r["name"] for r in rrows if int(r["max_scc"]) == 10]),
    ]
    arms4 = [
        ("baseline", "Baseline (Root+Forced, n≤6)", C_BASE),
        ("root_only", "Drop ForcedNet (Root-Only, n≤6)", C_ROOT),
        ("active_n8", "+ Active Scaling (n≤8) & Calib", C_ACT8),
        ("ours", "Unified Method (Ours)", C_OURS),
    ]

    fig = plt.figure(figsize=(FULL, 152.0 * MM))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.12, 1.0],
                  hspace=0.46, wspace=0.25,
                  left=0.07, right=0.985, top=0.90, bottom=0.065)

    # Row 1: 84 Real Biological GRNs (R=0 solid bars + R=15 open diamond markers!)
    xr = np.arange(len(real_grps))
    bw = 0.19
    for c_idx, (mk, mtitle) in enumerate(METRICS):
        ax = fig.add_subplot(gs[0, c_idx])
        ax.axvspan(4.52, 6.48, color=SHADE, zorder=0)
        ax.axvline(2.5, color=RULE, lw=0.65, ls="--", zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=1)
        ax.set_axisbelow(True)

        for ai, (atag, _, col) in enumerate(arms4):
            offs = (ai - 1.5) * bw
            vals0, elo0, ehi0, vals15 = [], [], [], []
            for _, nms in real_grps:
                a0 = load_real_arrays(atag, 0, nms)
                b0 = boot_real(a0)[mk]
                vals0.append(b0[0])
                elo0.append(max(0.0, b0[0] - b0[1]))
                ehi0.append(max(0.0, b0[2] - b0[0]))
                a15 = load_real_arrays(atag, 15, nms)
                vals15.append(boot_real(a15)[mk][0])
            ax.bar(xr + offs, vals0, width=bw, color=col, edgecolor="white", lw=0.3, zorder=3)
            ax.errorbar(xr + offs, vals0, yerr=[elo0, ehi0], fmt="none",
                        ecolor=INK, elinewidth=0.45, capsize=1.0, capthick=0.45, zorder=4)
            ax.scatter(xr + offs, vals15, marker="D", s=10, facecolor="white",
                       edgecolor=col, linewidth=0.75, zorder=5)

        for gi, (_, nms) in enumerate(real_grps):
            d_o = load_real_arrays("ours", 0, nms)
            d_b = load_real_arrays("baseline", 0, nms)
            _, dlo, _ = boot_real(d_o, d_b)[mk]
            if dlo > 0.0:
                hi_y = max(boot_real(d_o)[mk][2], boot_real(load_real_arrays("ours", 15, nms))[mk][0])
                ax.text(gi + 1.5 * bw, min(hi_y + 0.02, 1.01), "*",
                        ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_OURS)

        ax.set_xticks(xr)
        ax.set_xticklabels([gl for gl, _ in real_grps], fontsize=4.8)
        ax.set_xlim(-0.55, len(real_grps) - 0.45)
        ax.set_ylim(0.10, 1.08)
        ax.set_title(mtitle, fontweight="bold", pad=4)
        if c_idx == 0:
            ax.set_ylabel("84 Real GRNs (4,200 draws)", fontweight="bold")
            panel_label(ax, "a", x=-0.24, y=1.14)
        if c_idx == 1:
            ax.text(3.4, 0.99, "Gap-Gene Model B: 1.000\nModel A: count 0.33→0.67",
                    ha="center", va="top", fontsize=4.6, color=C_OURS, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#E8F7F2", ec=C_OURS, lw=0.4))
        if c_idx == 2:
            ax.text(5.5, 1.045, "Unseen\n(0 train)", ha="center", va="top",
                    fontsize=4.6, color=INK2, style="italic")

    # Row 2: RACIPE Cell-Fate Circuits (Krumsiek 2011, Shin 2025, Pooled; All & Matched)
    rac_specs = [
        ("all", ["krumsiek2011"], "Krumsiek\nAll (2k)"),
        ("all", ["shin2025"], "Shin\nAll (2k)"),
        ("all", ["krumsiek2011", "shin2025"], "Pooled\nAll (4k)"),
        ("matched", ["krumsiek2011"], "Krumsiek\nMatch"),
        ("matched", ["shin2025"], "Shin\nMatch"),
    ]
    rac_metrics = [
        ("count", "Count Exact"),
        ("recall", "Fixed-Point Recall"),
        ("stable_recall", "Stable Attractor Recall"),
    ]
    xrc = np.arange(len(rac_specs))
    for c_idx, (mk, mtitle) in enumerate(rac_metrics):
        ax = fig.add_subplot(gs[1, c_idx])
        ax.axvspan(2.52, 4.48, color=SHADE, zorder=0)
        ax.axvline(2.5, color=RULE, lw=0.65, ls="--", zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=1)
        ax.set_axisbelow(True)

        for ai, (atag, _, col) in enumerate(arms4):
            offs = (ai - 1.5) * bw
            vals0, elo0, ehi0, vals15 = [], [], [], []
            for sub, nets, _ in rac_specs:
                da0 = load_racipe_arrays(atag, sub, 0, nets)
                db0 = load_racipe_arrays("baseline", sub, 0, nets)
                st0 = boot_racipe(da0, db0)[mk]
                vals0.append(st0["val"])
                elo0.append(max(0.0, st0["val"] - st0["lo"]))
                ehi0.append(max(0.0, st0["hi"] - st0["val"]))
                da15 = load_racipe_arrays(atag, sub, 15, nets)
                db15 = load_racipe_arrays("baseline", sub, 15, nets)
                vals15.append(boot_racipe(da15, db15)[mk]["val"])
            ax.bar(xrc + offs, vals0, width=bw, color=col, edgecolor="white", lw=0.35, zorder=3)
            ax.errorbar(xrc + offs, vals0, yerr=[elo0, ehi0], fmt="none",
                        ecolor=INK, elinewidth=0.45, capsize=1.0, capthick=0.45, zorder=4)
            ax.scatter(xrc + offs, vals15, marker="D", s=11, facecolor="white",
                       edgecolor=col, linewidth=0.75, zorder=5)

        for gi, (sub, nets, _) in enumerate(rac_specs):
            da0 = load_racipe_arrays("ours", sub, 0, nets)
            db0 = load_racipe_arrays("baseline", sub, 0, nets)
            st0 = boot_racipe(da0, db0)[mk]
            da15 = load_racipe_arrays("ours", sub, 15, nets)
            st15 = boot_racipe(da15, load_racipe_arrays("baseline", sub, 15, nets))[mk]
            if st0["ci_lo"] > 0.0:
                hi_y = max(st0["hi"], st15["val"])
                ax.text(gi + 1.5 * bw, min(hi_y + 0.022, 1.02), "*",
                        ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_OURS)

        ax.set_xticks(xrc)
        ax.set_xticklabels([sp[2] for sp in rac_specs], fontsize=5.0)
        ax.set_xlim(-0.55, len(rac_specs) - 0.45)
        ax.set_ylim(0.05, 1.08)
        ax.set_title(mtitle, fontweight="bold", pad=4)
        if c_idx == 0:
            ax.set_ylabel("RACIPE Circuits (4,000 models)", fontweight="bold")
            panel_label(ax, "b", x=-0.24, y=1.14)
        if c_idx == 2:
            ax.text(3.5, 1.045, "Attractor-Matched", ha="center", va="top",
                    fontsize=4.6, color=INK2, style="italic")

    handles = [Patch(facecolor=col, edgecolor="white", label=lbl) for _, lbl, col in arms4] + [
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor=INK2, markeredgewidth=0.85, markersize=3.8, label="Open diamond: R = 15 (Bars: R = 0)")
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.992), ncol=3, fontsize=5.6)
    fig.text(0.50, 0.008,
             "Zero biological training data used by any model (3-seed ensembles). Bars: R = 0 (95% bootstrap CIs); open diamonds: R = 15. * p < 0.05 vs. Baseline (R = 0).",
             ha="center", va="bottom", fontsize=5.0, color=INK2)
    save_fig(fig, FIG_DIR / "fig5_biological_transfer")


# ---------------------------------------------------------------------------
# SI Figure S1: From-Scratch 0.25x Data Efficiency (Single-Seed seed=0)
# ---------------------------------------------------------------------------
def load_from_scratch_budget():
    g_sp = np.load(REPO / "work/full/corpusA/cache/g_split.npy")
    s_g = np.load(REPO / "work/full/corpusA/cache/s_graph.npy")
    n_a = int((g_sp[s_g] == 1).sum())
    n_d = len(ForcedDataset(str(REPO / "work/full/corpusD/cache"), 16, split="train", only_solved=False))
    yld = json.loads((EVAL_FINAL / "metadata/active_yield_stats.json").read_text())
    tim = json.loads((EVAL_FINAL / "metadata/training_timings.json").read_text())
    return {
        "n_a": n_a,
        "n_d": n_d,
        "n_ad": n_a + n_d,
        "n_act": yld["from_scratch_active_025x"]["n_train"],
        "n_rnd": yld["from_scratch_random_025x"]["n_train"],
        "n_ft": n_a + yld["n8_active_round1"]["n_train"] + yld["n8_active_round2"]["n_train"],
        "act_meta": yld["from_scratch_active_025x"],
        "rnd_meta": yld["from_scratch_random_025x"],
        "act_steps": tim["from_scratch_active_025x_seed0"]["total_steps"],
        "act_train_s": tim["from_scratch_active_025x_seed0"]["elapsed_s"],
        "rnd_steps": tim["from_scratch_random_025x_seed0"]["total_steps"],
        "rnd_train_s": tim["from_scratch_random_025x_seed0"]["elapsed_s"],
        "scorer_steps": tim["from_scratch_scorer_round0"]["total_steps"] + tim["from_scratch_scorer_round1"]["total_steps"],
        "scorer_s": tim["from_scratch_scorer_round0"]["elapsed_s"] + tim["from_scratch_scorer_round1"]["elapsed_s"],
        "act_gen_s": (tim["from_scratch_gen_round0"]["elapsed_s"]
                      + tim["from_scratch_gen_round1"]["elapsed_s"]
                      + tim["from_scratch_gen_round2"]["elapsed_s"]),
        "rnd_gen_s": tim["from_scratch_gen_random"]["elapsed_s"],
        "ft_steps": 120000 + tim["unified_seed0"]["total_steps"],
        "ft_train_s": tim["unified_seed0"]["elapsed_s"],
    }


def _fs_sig(p_b, p_r, mk):
    sb, sr = p_b[mk]["ci_lo"] > 0.0, p_r[mk]["ci_lo"] > 0.0
    if sb and sr:
        return "*†"
    if sb:
        return "*"
    if sr:
        return "†"
    return ""


def plot_figS1():
    rep = json.loads((EVAL_FINAL / "metadata/from_scratch_bootstrap.json").read_text())
    bud = load_from_scratch_budget()

    fig = plt.figure(figsize=(FULL, 212.0 * MM))
    gs = GridSpec(4, 3, figure=fig, height_ratios=[0.95, 1.15, 1.15, 1.05],
                  hspace=0.46, wspace=0.29, left=0.065, right=0.985, top=0.915, bottom=0.055)

    # Row 1: Budget & Yield
    ax_a1, ax_a2, ax_a3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    y_lbls = ["Baseline\n(Root+Forced)", "Root-Only\n(1.0× Data)", "Random\n(0.25×, Scratch)", "Active+InfoBatch\n(0.25×, Scratch)"]
    yp = np.arange(4)
    cols = [C_BASE, C_ROOT, C_RAND, C_OURS]

    sys_v = [bud["n_ad"] / 1e6, bud["n_a"] / 1e6, bud["n_rnd"] / 1e6, bud["n_act"] / 1e6]
    ax_a1.barh(yp, sys_v, height=0.60, color=cols, edgecolor="white", lw=0.4)
    ax_a1.set_yticks(yp)
    ax_a1.set_yticklabels(y_lbls, fontsize=5.3)
    ax_a1.invert_yaxis()
    ax_a1.set_xlim(0, 3.20)
    ax_a1.set_xlabel("Solved training systems (×10⁶)")
    ax_a1.set_title("Training Data Budget", fontweight="bold", pad=4)
    ax_a1.grid(axis="x", color=GRID, lw=0.5)
    ax_a1.set_axisbelow(True)
    for i, v in enumerate(sys_v):
        extra = f" ({bud['n_ad']/bud['n_act']:.1f}× less)" if i == 3 else ""
        ax_a1.text(v + 0.05, i, f"{v:.2f}M{extra}", va="center", ha="left",
                   fontsize=5.2, fontweight=("bold" if i == 3 else "normal"),
                   color=(C_OURS if i == 3 else INK))
    panel_label(ax_a1, "a", x=-0.30, y=1.18)

    st_v = [240.0, 120.0, bud["rnd_steps"] / 1e3, bud["act_steps"] / 1e3]
    sc_k = bud["scorer_steps"] / 1e3
    ax_a2.barh(yp, st_v, height=0.60, color=cols, edgecolor="white", lw=0.4)
    ax_a2.barh([3], [sc_k], left=[st_v[3]], height=0.60, color="#A6DFCE", edgecolor=C_OURS, lw=0.5, hatch="////")
    ax_a2.set_yticks(yp)
    ax_a2.set_yticklabels(["", "", "", ""])
    ax_a2.invert_yaxis()
    ax_a2.set_xlim(0, 355)
    ax_a2.set_xlabel("Optimizer steps (×10³)")
    ax_a2.set_title("Training Compute Budget", fontweight="bold", pad=4)
    ax_a2.grid(axis="x", color=GRID, lw=0.5)
    ax_a2.set_axisbelow(True)
    pct_s = 100.0 * (1.0 - bud["act_steps"] / bud["rnd_steps"])
    pct_t = 100.0 * (1.0 - bud["act_train_s"] / bud["rnd_train_s"])
    notes = [
        "240k\n(120k+120k)", "120k", f"120k ({bud['rnd_train_s']/60:.0f}m)",
        f"{st_v[3]:.1f}k ({bud['act_train_s']/60:.0f}m, −{pct_s:.0f}%)\n+{sc_k:.0f}k scorers (−{pct_t:.0f}% time)",
    ]
    for i, nt in enumerate(notes):
        xt = (st_v[i] + sc_k + 5.0) if i == 3 else (st_v[i] + 5.0)
        ax_a2.text(xt, i, nt, va="center", ha="left", fontsize=4.9,
                   fontweight=("bold" if i == 3 else "normal"), color=(C_OURS if i == 3 else INK))

    ns = [2, 3, 4, 5, 6, 7, 8]
    xn = np.arange(len(ns))
    rk3 = [100.0 * bud["rnd_meta"]["by_n"][str(n)]["frac_k_ge_3"] for n in ns]
    ak3 = [100.0 * bud["act_meta"]["by_n"][str(n)]["frac_k_ge_3"] for n in ns]
    ax_a3.bar(xn - 0.18, rk3, width=0.36, color=C_RAND, edgecolor="white", lw=0.4)
    ax_a3.bar(xn + 0.18, ak3, width=0.36, color=C_OURS, edgecolor="white", lw=0.4)
    ax_a3.set_xticks(xn)
    ax_a3.set_xticklabels([f"n={n}" for n in ns], fontsize=5.4)
    ax_a3.set_ylim(0, 58)
    ax_a3.set_ylabel("Multistable share, k ≥ 3 (%)")
    ax_a3.set_title("From-Scratch Active Yield (n = 2–8)", fontweight="bold", pad=4)
    ax_a3.grid(axis="y", color=GRID, lw=0.5)
    ax_a3.set_axisbelow(True)
    for i, (rv, av) in enumerate(zip(rk3, ak3)):
        ax_a3.text(i + 0.18, av + 1.0, f"{av/rv:.1f}×", ha="center", va="bottom",
                   fontsize=4.8, fontweight="bold", color=C_OURS)

    # Rows 2 & 3: Synthetic Generalization (R=0, R=15)
    s_grps = [("train", "Train\n(n≤4)"), ("6p6", "6+6\n(12g)"), ("unseen", "Unseen\nPairs"),
              ("dags", "Multi-SCC\nDAGs"), ("pairs_7_8", "Pairs\n(n=7,8)"), ("scc_9_10", "SCC\n9–10*")]
    bar_arms = [("baseline_seed0", C_BASE), ("from_scratch_random_025x_seed0", C_RAND),
                ("from_scratch_active_025x_seed0", C_OURS)]
    xg = np.arange(len(s_grps))
    bw = 0.25

    for r_idx, R in enumerate((0, 15)):
        rk = str(R)
        for c_idx, (mk, mtitle) in enumerate(METRICS):
            ax = fig.add_subplot(gs[1 + r_idx, c_idx])
            ax.axvspan(len(s_grps) - 1.48, len(s_grps) - 0.52, color=SHADE, zorder=0)
            ax.grid(axis="y", color=GRID, lw=0.5, zorder=1)
            ax.set_axisbelow(True)
            for ai, (aid, col) in enumerate(bar_arms):
                offs = (ai - 1) * bw
                vals = [rep["synthetic"][rk][gk][aid][mk]["val"] for gk, _ in s_grps]
                elo = [max(0.0, rep["synthetic"][rk][gk][aid][mk]["val"] - rep["synthetic"][rk][gk][aid][mk]["lo"]) for gk, _ in s_grps]
                ehi = [max(0.0, rep["synthetic"][rk][gk][aid][mk]["hi"] - rep["synthetic"][rk][gk][aid][mk]["val"]) for gk, _ in s_grps]
                ax.bar(xg + offs, vals, width=bw, color=col, edgecolor="white", lw=0.35, zorder=3)
                ax.errorbar(xg + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=INK, elinewidth=0.5, capsize=1.2, zorder=4)
            ref_v = [rep["synthetic"][rk][gk]["unified_seed0"][mk]["val"] for gk, _ in s_grps]
            ax.plot(xg + bw, ref_v, ls="none", marker="D", markersize=2.6,
                    markerfacecolor="white", markeredgecolor=C_ACT8, markeredgewidth=0.85, zorder=5)
            for gi, (gk, _) in enumerate(s_grps):
                sg = _fs_sig(rep["paired_synthetic"][rk][gk]["active_vs_baseline"],
                             rep["paired_synthetic"][rk][gk]["active_vs_random"], mk)
                if sg:
                    ty = max(rep["synthetic"][rk][gk]["from_scratch_active_025x_seed0"][mk]["hi"], ref_v[gi])
                    ax.text(gi + bw, min(ty + 0.015, 0.995), sg, ha="center", va="bottom",
                            fontsize=5.2, fontweight="bold", color=C_OURS)
            ax.set_xticks(xg)
            ax.set_xticklabels([gl for _, gl in s_grps], fontsize=5.1)
            ax.set_xlim(-0.55, len(s_grps) - 0.45)
            ax.set_ylim(0.32 if R == 0 else 0.36, 1.04)
            if r_idx == 0:
                ax.set_title(mtitle, fontweight="bold", pad=4)
            if c_idx == 0:
                ax.set_ylabel("R = 0 (Pure ML)" if R == 0 else "R = 15 (Newton-Polished)", fontweight="bold")
            if r_idx == 0 and c_idx == 0:
                panel_label(ax, "b", x=-0.22, y=1.15)
            if r_idx == 0 and c_idx == 2:
                ax.text(len(s_grps) - 1, 0.985, "Unseen\n0 train", ha="center", va="top",
                        fontsize=4.7, color=INK2, style="italic")

    # Row 4: Zero-Shot Biological Transfer (R=0)
    bio_p = [
        ("real_grn", "real_scc_2_6", "84 Real GRNs: SCC 2–6 (57 nets)",
         [("count", "Count\nExact"), ("fp_hd", "Position\nFP-HD"), ("stab_acc", "Stability\nAcc")], False),
        ("real_grn", "real_scc_7_10", "84 Real GRNs: SCC 7–10 (27 nets)",
         [("count", "Count\nExact"), ("fp_hd", "Position\nFP-HD"), ("stab_acc", "Stability\nAcc")], True),
        ("racipe", "pooled_all", "RACIPE Cell-Fate (4,000 models)",
         [("count", "Count\nExact"), ("recall", "FP\nRecall"), ("stable_recall", "Stable\nRecall")], False),
    ]
    for ci, (src, gkey, title, mlist, sh) in enumerate(bio_p):
        ax = fig.add_subplot(gs[3, ci])
        if sh:
            ax.set_facecolor("#FAFBFD")
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=1)
        ax.set_axisbelow(True)
        xm = np.arange(len(mlist))
        for ai, (aid, col) in enumerate(bar_arms):
            offs = (ai - 1) * 0.24
            vals = [rep[src]["0"][gkey][aid][mk]["val"] for mk, _ in mlist]
            elo = [max(0.0, rep[src]["0"][gkey][aid][mk]["val"] - rep[src]["0"][gkey][aid][mk]["lo"]) for mk, _ in mlist]
            ehi = [max(0.0, rep[src]["0"][gkey][aid][mk]["hi"] - rep[src]["0"][gkey][aid][mk]["val"]) for mk, _ in mlist]
            ax.bar(xm + offs, vals, width=0.24, color=col, edgecolor="white", lw=0.35, zorder=3)
            ax.errorbar(xm + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=INK, elinewidth=0.5, capsize=1.2, zorder=4)
        ref_v = [rep[src]["0"][gkey]["unified_seed0"][mk]["val"] for mk, _ in mlist]
        ax.plot(xm + 0.24, ref_v, ls="none", marker="D", markersize=2.8,
                markerfacecolor="white", markeredgecolor=C_ACT8, markeredgewidth=0.9, zorder=5)
        for mi, (mk, _) in enumerate(mlist):
            sg = _fs_sig(rep["paired_" + src]["0"][gkey]["active_vs_baseline"],
                         rep["paired_" + src]["0"][gkey]["active_vs_random"], mk)
            av = rep[src]["0"][gkey]["from_scratch_active_025x_seed0"][mk]["val"]
            ty = max(rep[src]["0"][gkey]["from_scratch_active_025x_seed0"][mk]["hi"], ref_v[mi])
            ax.text(mi + 0.24, ty + 0.018, f"{av:.3f}{sg}", ha="center", va="bottom",
                    fontsize=4.9, fontweight="bold", color=C_OURS)
        ax.set_xticks(xm)
        ax.set_xticklabels([ml for _, ml in mlist], fontsize=5.5)
        ax.set_xlim(-0.52, len(mlist) - 0.48)
        ax.set_ylim(0.15, 1.06)
        ax.set_title(title, fontweight="bold", pad=4)
        if ci == 0:
            ax.set_ylabel("Zero-Shot R = 0", fontweight="bold")
            panel_label(ax, "c", x=-0.22, y=1.16)

    handles = [
        Patch(facecolor=C_BASE, edgecolor="white", label="Baseline (1.0× Data, Root+Forced)"),
        Patch(facecolor=C_ROOT, edgecolor="white", label="Drop ForcedNet (1.0×, Root-Only; Panel a)"),
        Patch(facecolor=C_RAND, edgecolor="white", label="From-Scratch Random (0.25× Data, n≤8)"),
        Patch(facecolor=C_OURS, edgecolor="white", label="From-Scratch Active + InfoBatch (0.25×, n≤8)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor=C_ACT8, markeredgewidth=0.9, markersize=3.8, label="Fine-Tuned Full Recipe (1.18× Ref.)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.992), ncol=3, fontsize=5.7)
    fig.text(0.50, 0.008,
             "Single-seed (seed = 0) from random initialization (0.25× arms never load pretrained weights or n = 9, 10 graphs). * p < 0.05 vs. Baseline (1.0×); † p < 0.05 vs. Random (0.25×).",
             ha="center", va="bottom", fontsize=5.0, color=INK2)
    save_fig(fig, FIG_DIR / "figS1_from_scratch_efficiency")


# ---------------------------------------------------------------------------
# SI Figure S2: Full 5-Step Cumulative 3-Seed Ensemble Ladder
# ---------------------------------------------------------------------------
def plot_figS2():
    fig = plt.figure(figsize=(FULL, 118.0 * MM))
    gs = GridSpec(2, 3, figure=fig, hspace=0.44, wspace=0.25,
                  left=0.07, right=0.985, top=0.865, bottom=0.09)

    arms5 = [
        ("baseline_ens", "Baseline (Root+Forced, n≤6)", C_BASE),
        ("root_only_ens", "Drop ForcedNet (Root-Only, n≤6)", C_ROOT),
        ("root_ft_n6_ens", "+ Active Forced-Frame FT (n≤6)", C_FT6),
        ("active_n8_ens", "+ Active Scaling (n≤8) & Calib", C_ACT8),
        ("unified_ens", "+ L∞ & Rel-ODE Loss (Ours)", C_OURS),
    ]
    grps = [("train", "Train\n(n≤4)"), ("4p4", "4+4"), ("5p5", "5+5"),
            ("6p6", "6+6"), ("unseen", "Unseen\nPairs"), ("dags", "Multi-SCC\nDAGs")]
    xg = np.arange(len(grps))
    bw = 0.16

    for r_idx, R in enumerate((0, 15)):
        for c_idx, (mk, mtitle) in enumerate(METRICS):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            ax.grid(axis="y", color=GRID, lw=0.5, zorder=1)
            ax.set_axisbelow(True)
            for ai, (aid, _, col) in enumerate(arms5):
                offs = (ai - 2.0) * bw
                vals, elo, ehi = [], [], []
                for gk, _ in grps:
                    v, lo, hi = eval_single(aid, gk, R)[mk]
                    vals.append(v)
                    elo.append(max(0.0, v - lo))
                    ehi.append(max(0.0, hi - v))
                ax.bar(xg + offs, vals, width=bw, color=col, edgecolor="white", lw=0.3, zorder=3)
                ax.errorbar(xg + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=INK, elinewidth=0.45, capsize=0.9, zorder=4)
            for gi, (gk, _) in enumerate(grps):
                if eval_paired("unified_ens", "baseline_ens", gk, R)[mk][1] > 0.0:
                    hi_y = eval_single("unified_ens", gk, R)[mk][2]
                    ax.text(gi + 2.0 * bw, min(hi_y + 0.015, 0.995), "*", ha="center", va="bottom",
                            fontsize=5.6, fontweight="bold", color=C_OURS)
            ax.set_xticks(xg)
            ax.set_xticklabels([gl for _, gl in grps], fontsize=5.1)
            ax.set_xlim(-0.55, len(grps) - 0.45)
            ax.set_ylim(0.45 if R == 0 else 0.54, 1.02)
            if r_idx == 0:
                ax.set_title(mtitle, fontweight="bold", pad=4)
            if c_idx == 0:
                ax.set_ylabel("R = 0 (Pure ML)" if R == 0 else "R = 15 (Newton-Polished)", fontweight="bold")
                panel_label(ax, "a" if r_idx == 0 else "b", x=-0.24, y=1.14)

    handles = [Patch(facecolor=col, edgecolor="white", label=lbl) for _, lbl, col in arms5]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.992), ncol=3, fontsize=5.5)
    fig.text(0.50, 0.01,
             "Full 5-stage cumulative 3-seed ensemble progression. Error bars: 95% bootstrap CIs (10,000 resamples). * p < 0.05 vs. Baseline.",
             ha="center", va="bottom", fontsize=5.0, color=INK2)
    save_fig(fig, FIG_DIR / "figS2_method_ladder_full")


# ---------------------------------------------------------------------------
# SI Figure S3: Operational Latency (GPU, CPU, Homotopy) & Selective Deferral
# ---------------------------------------------------------------------------
def plot_figS3():
    lat = json.loads((EVAL_FINAL / "bio_ops/latency/latency_summary.json").read_text())
    sel = json.loads((EVAL_FINAL / "bio_ops/select/select_ltt.json").read_text())
    hc_vals = {}
    with open(REPO / "logs/homotopy/summary.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            hc_vals.setdefault(r["set"], []).append(float(r["projected_seconds"]) * 1000.0)
    hc_rows = {k: float(np.median(v)) for k, v in hc_vals.items()}

    fig = plt.figure(figsize=(FULL, 128.0 * MM))
    gs = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.28,
                  left=0.075, right=0.985, top=0.90, bottom=0.075)

    sets = ["test_3p3", "test_4p4", "test_5p5", "test_6p6", "test_dag_diamond3333"]
    slbls = ["3+3\n(6g)", "4+4\n(8g)", "5+5\n(10g)", "6+6\n(12g)", "Diamond\n(12g)"]
    xs = np.arange(len(sets))
    bw = 0.19

    # (a) GPU Latency (ms, log scale)
    ax_gpu = fig.add_subplot(gs[0, 0])
    gpu_bars = [
        ("baseline_r0", "Baseline R=0", C_BASE),
        ("ours_r0", "Ours R=0", C_OURS),
        ("baseline_r15", "Baseline R=15", "#B0B0B0"),
        ("ours_r15", "Ours R=15", C_ROOT),
        ("solver_dag", "GPU DAG Solver", C_WHOLE),
    ]
    bw5 = 0.16
    for mi, (mk, lbl, col) in enumerate(gpu_bars):
        offs = (mi - 2.0) * bw5
        vals = [lat["stats"][s]["cuda"][mk]["median_ms"] for s in sets]
        ax_gpu.bar(xs + offs, vals, width=bw5, color=col, edgecolor="white", lw=0.3, label=lbl, zorder=3)
    for si, s in enumerate(sets):
        sp = lat["stats"][s]["cuda"]["baseline_r0"]["median_ms"] / lat["stats"][s]["cuda"]["ours_r0"]["median_ms"]
        y_top = max(lat["stats"][s]["cuda"]["baseline_r0"]["median_ms"],
                    lat["stats"][s]["cuda"]["baseline_r15"]["median_ms"])
        ax_gpu.text(si - 0.5 * bw5, y_top * 1.16, f"{sp:.2f}×", ha="center", va="bottom",
                    fontsize=4.7, fontweight="bold", color=C_OURS)
    ax_gpu.set_yscale("log")
    ax_gpu.set_xticks(xs)
    ax_gpu.set_xticklabels(slbls, fontsize=5.2)
    ax_gpu.set_ylim(40, 2600)
    ax_gpu.set_ylabel("Median GPU latency (ms / case)")
    ax_gpu.set_title("GPU Inference Speedup (Unified vs. Root+Forced)", fontweight="bold", pad=4)
    ax_gpu.grid(axis="y", color=GRID, lw=0.5, which="major")
    ax_gpu.set_axisbelow(True)
    panel_label(ax_gpu, "a", x=-0.18, y=1.14)

    # (b) CPU Latency + Homotopy Continuation Context (ms, log scale)
    ax_cpu = fig.add_subplot(gs[0, 1])
    for mi, (mk, lbl, col) in enumerate(gpu_bars[:4]):
        offs = (mi - 1.5) * bw
        vals = [lat["stats"][s]["cpu"][mk]["median_ms"] for s in sets]
        ax_cpu.bar(xs + offs, vals, width=bw, color=col, edgecolor="white", lw=0.3, zorder=3)
    hc_x = [i for i, s in enumerate(sets) if s in hc_rows]
    hc_y = [hc_rows[sets[i]] for i in hc_x]
    ax_cpu.plot(hc_x, hc_y, color=C_ACT8, marker="D", ls="--", markersize=4.0, lw=1.1,
                label="HomotopyContinuation.jl (proj. med)", zorder=5)
    for i, yv in zip(hc_x, hc_y):
        lbl_t = f"{yv/1000:.0f}s" if yv < 1e6 else (f"{yv/1e6:.1f}ks" if yv < 1e7 else f"{yv/1e6:.0f}ks")
        ax_cpu.text(i, yv * 1.35, lbl_t,
                    ha="center", va="bottom", fontsize=4.7, fontweight="bold", color=C_ACT8)
    ax_cpu.set_yscale("log")
    ax_cpu.set_xticks(xs)
    ax_cpu.set_xticklabels(slbls, fontsize=5.2)
    ax_cpu.set_ylim(40, 2e9)
    ax_cpu.set_ylabel("Median CPU latency (ms / case, log)")
    ax_cpu.set_title("CPU Latency vs. Exact Polyhedral Homotopy", fontweight="bold", pad=4)
    ax_cpu.grid(axis="y", color=GRID, lw=0.5, which="major")
    ax_cpu.set_axisbelow(True)
    ax_cpu.legend(loc="upper left", fontsize=4.9)
    panel_label(ax_cpu, "b", x=-0.18, y=1.14)

    # (c) Risk-Coverage Curves (R=0 and R=15, Train & Unseen)
    ax_rc = fig.add_subplot(gs[1, 0])
    rc_specs = [
        ("baseline", "0", "unseen", "Baseline Unseen (R=0)", C_BASE, "--"),
        ("ours", "0", "unseen", "Ours Unseen (R=0)", C_OURS, "-"),
        ("ours", "15", "unseen", "Ours Unseen (R=15)", C_ROOT, "-."),
        ("baseline", "0", "train", "Baseline Train (R=0)", "#B0B0B0", ":"),
        ("ours", "0", "train", "Ours Train (R=0)", C_FT6, "-"),
    ]
    for ak, rk, pk, lbl, col, ls in rc_specs:
        rc = sel["rc_curves"][ak][rk][pk]
        au = sel["aurc"][ak][rk][pk]["aurc"]
        ax_rc.plot(rc["cov"], rc["risk"], color=col, ls=ls, lw=1.15, label=f"{lbl} ({au:.3f})")
    ax_rc.set_xlim(0.05, 1.01)
    ax_rc.set_ylim(0.0, 0.24)
    ax_rc.set_xlabel("Accepted coverage")
    ax_rc.set_ylabel("Empirical count error")
    ax_rc.set_title("Risk–Coverage Curves & AURC (in legend)", fontweight="bold", pad=4)
    ax_rc.grid(color=GRID, lw=0.5)
    ax_rc.legend(loc="upper left", fontsize=4.8)
    panel_label(ax_rc, "c", x=-0.18, y=1.14)

    # (d) Empirical Risk vs Target alpha Ceiling (Verifying Finite-Sample Control)
    ax_rk = fig.add_subplot(gs[1, 1])
    alphas = ["0.05", "0.10", "0.15", "0.20"]
    af = np.array([float(a) for a in alphas])
    ax_rk.plot([0.03, 0.22], [0.03, 0.22], color=C_WHOLE, lw=0.85, ls=":", label="Risk ceiling (risk = α)")
    for ak, pk, lbl, col, mkr in (
        ("baseline", "pool_unseen", "Baseline Unseen (R=0)", C_BASE, "s"),
        ("ours", "pool_unseen", "Ours Unseen (R=0)", C_OURS, "o"),
        ("ours", "pool_train", "Ours Train (R=0)", C_FT6, "^"),
        ("ours", "pool_unseen", "Ours Unseen (R=15)", C_ROOT, "D"),
    ):
        rk_key = "15" if "R=15" in lbl else "0"
        emp = [sel["ltt"][ak][rk_key][a][pk]["risk"] for a in alphas]
        ax_rk.plot(af, emp, color=col, marker=mkr, markersize=4.0, lw=1.1, label=lbl)
    ax_rk.set_xlim(0.035, 0.215)
    ax_rk.set_ylim(0.0, 0.22)
    ax_rk.set_xticks(af)
    ax_rk.set_xticklabels([f"{a}" for a in alphas], fontsize=5.4)
    ax_rk.set_xlabel("Target risk level α (δ = 0.10)")
    ax_rk.set_ylabel("Empirical risk on accepted test cases")
    ax_rk.set_title("Learn-then-Test Empirical Risk Control", fontweight="bold", pad=4)
    ax_rk.grid(color=GRID, lw=0.5)
    ax_rk.legend(loc="upper left", fontsize=4.9)
    panel_label(ax_rk, "d", x=-0.18, y=1.14)

    handles = [Patch(facecolor=col, edgecolor="white", label=lbl) for _, lbl, col in gpu_bars]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.985), ncol=5, fontsize=5.3)
    save_fig(fig, FIG_DIR / "figS3_operational_latency_deferral")


# ---------------------------------------------------------------------------
# SI Figure S4: Error Diagnosis (OFF-Gene & Density) + Architectural Boundaries
# ---------------------------------------------------------------------------
def plot_figS4():
    diag = json.loads((EVAL_FINAL / "metadata/coord_error_diagnosis.json").read_text())
    v12_b = json.loads((REPO / "logs/validation/ensemble_r0/summary.json").read_text())
    v12_o = json.loads((EVAL_FINAL / "bio_ops/validation_12/ours_r0/summary.json").read_text())

    fig = plt.figure(figsize=(FULL, 134.0 * MM))
    gs = GridSpec(2, 2, figure=fig, hspace=0.46, wspace=0.28,
                  left=0.075, right=0.985, top=0.945, bottom=0.07)

    # (a) ON vs OFF Repressed Gene Median Error (decades) before L_inf + Rel-ODE
    ax_a = fig.add_subplot(gs[0, 0])
    dsets = [("test_6p6", "6+6"), ("test_scc7", "SCC 7"), ("test_scc8", "SCC 8"),
             ("test_scc9", "SCC 9*"), ("test_scc10", "SCC 10*")]
    xd = np.arange(len(dsets))
    bw = 0.25
    bins = [("OFF (<1e-2)", r"Repressed OFF ($<10^{-2}$)", C_WHOLE),
            ("Mid (1e-2..1e-1)", r"Mid ($10^{-2}$–$10^{-1}$)", C_RAND),
            ("ON (>1e-1)", r"Active ON ($>10^{-1}$)", C_FT6)]
    for bi, (bk, blbl, col) in enumerate(bins):
        offs = (bi - 1) * bw
        vals = [diag["test_ens"][sk]["by_box_bin"][bk]["median_dec"] for sk, _ in dsets]
        ax_a.bar(xd + offs, vals, width=bw, color=col, edgecolor="white", lw=0.35, label=blbl, zorder=3)
    for si, (sk, _) in enumerate(dsets):
        ratio = (diag["test_ens"][sk]["by_box_bin"]["OFF (<1e-2)"]["median_dec"]
                 / max(diag["test_ens"][sk]["by_box_bin"]["ON (>1e-1)"]["median_dec"], 1e-6))
        yv = diag["test_ens"][sk]["by_box_bin"]["OFF (<1e-2)"]["median_dec"]
        ax_a.text(si - bw, yv + 0.006, f"{ratio:.0f}×", ha="center", va="bottom",
                  fontsize=4.8, fontweight="bold", color=C_WHOLE)
    ax_a.set_xticks(xd)
    ax_a.set_xticklabels([lb for _, lb in dsets], fontsize=5.3)
    ax_a.set_ylim(0, 0.23)
    ax_a.set_ylabel("Median gene error (decades, R = 0)")
    ax_a.set_title("ON vs. Repressed OFF-Gene Error Gap", fontweight="bold", pad=4)
    ax_a.grid(axis="y", color=GRID, lw=0.5)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="upper left", fontsize=4.8)
    panel_label(ax_a, "a", x=-0.18, y=1.13)

    # (b) Graph Density-Tier Scaling (T1 Sparse -> T3 Dense)
    ax_b = fig.add_subplot(gs[0, 1])
    tiers = ["T1 (Sparse)", "T2 (Medium)", "T3 (Dense)"]
    tcols = [C_OURS, C_RAND, C_WHOLE]
    for ti in range(3):
        offs = (ti - 1) * bw
        vals = []
        for sk, _ in dsets:
            tlist = list(diag["test_ens"][sk]["by_density"].values())
            vals.append(tlist[ti]["matched_hd_pass"])
        ax_b.bar(xd + offs, vals, width=bw, color=tcols[ti], edgecolor="white", lw=0.35, label=tiers[ti], zorder=3)
    ax_b.set_xticks(xd)
    ax_b.set_xticklabels([lb for _, lb in dsets], fontsize=5.3)
    ax_b.set_ylim(0.20, 1.15)
    ax_b.set_ylabel("Matched FP-HD pass rate (R = 0)")
    ax_b.set_title("Coordinate Drift with Graph In-Degree Density", fontweight="bold", pad=4)
    ax_b.grid(axis="y", color=GRID, lw=0.5)
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="upper center", ncol=3, fontsize=4.8)
    panel_label(ax_b, "b", x=-0.18, y=1.13)

    # (c) Legacy 12-Circuit Saturated-Logic 16-Slot Ceiling Boundary
    ax_c = fig.add_subplot(gs[1, 0])
    b_map = {r["name"]: r for r in v12_b["networks"]}
    o_map = {r["name"]: r for r in v12_o["networks"]}
    fps = [b_map[n]["mean_fixed_points"] for n in b_map]
    rec_b = [b_map[n]["recall"] for n in b_map]
    rec_o = [o_map[n]["recall"] for n in b_map]
    ax_c.axvspan(16.0, 70.0, color="#FDEEE5", zorder=0)
    ax_c.axvline(16.0, color=C_WHOLE, lw=0.9, ls="--", zorder=2)
    ax_c.text(17.5, 0.72, "16-slot ceiling\n(>16 FPs unrepresentable)", fontsize=4.8,
              color=C_WHOLE, fontweight="bold", va="top")
    ax_c.scatter(fps, rec_b, color=C_BASE, marker="s", s=20, label="Baseline (Root+Forced)", zorder=4)
    ax_c.scatter(fps, rec_o, color=C_OURS, marker="o", s=22, label="Unified Method (Ours)", zorder=5)
    for x, yb_, yo_ in zip(fps, rec_b, rec_o):
        ax_c.plot([x, x], [yb_, yo_], color=C_OURS if yo_ >= yb_ else C_BASE, lw=0.7, alpha=0.7, zorder=3)
    ax_c.set_xscale("log")
    ax_c.set_xlim(2.2, 70.0)
    ax_c.set_ylim(-0.02, 0.85)
    ax_c.set_xlabel("Mean fixed points per circuit (log scale)")
    ax_c.set_ylabel("Fixed-point recall (R = 0)")
    ax_c.set_title("12 Published-Logic Circuits: 16-Slot Boundary", fontweight="bold", pad=4)
    ax_c.grid(color=GRID, lw=0.5)
    ax_c.legend(loc="upper right", fontsize=4.8)
    panel_label(ax_c, "c", x=-0.18, y=1.13)

    # (d) Biodivine Repository Scope (284 Biological Networks, max SCC size)
    ax_d = fig.add_subplot(gs[1, 1])
    # Exact counts from logs/real/scc_scope.txt
    sc_lbls = ["2–6", "7–10", "11–15", "16–20", "21–30", "31–50", "51–100", "101–200"]
    sc_cnts = [61, 32, 35, 20, 37, 49, 29, 21]
    sc_cols = [C_FT6, C_OURS] + ["#C8CDD4"] * 6
    xsc = np.arange(len(sc_lbls))
    ax_d.bar(xsc, sc_cnts, width=0.66, color=sc_cols, edgecolor="white", lw=0.4, zorder=3)
    for i, c in enumerate(sc_cnts):
        ax_d.text(i, c + 1.2, f"{c}", ha="center", va="bottom", fontsize=5.0,
                  fontweight=("bold" if i < 2 else "normal"), color=(INK if i < 2 else INK2))
    ax_d.axvline(1.5, color=C_OURS, lw=0.9, ls="--", zorder=4)
    ax_d.text(0.45, 74.0, "In scope (n≤10):\n93 / 284 (32.7%)", ha="center", va="top",
              fontsize=4.75, fontweight="bold", color=C_OURS,
              bbox=dict(boxstyle="round,pad=0.22", fc="#E8F7F2", ec=C_OURS, lw=0.45))
    ax_d.text(4.75, 73.5, "Future work (n > 10):\n191 / 284 (67.3%)", ha="center", va="top",
              fontsize=4.75, color=INK2)
    ax_d.set_xticks(xsc)
    ax_d.set_xticklabels(sc_lbls, fontsize=5.1)
    ax_d.set_ylim(0, 77)
    ax_d.set_xlabel("Largest SCC size (genes)")
    ax_d.set_ylabel("Number of Biodivine networks")
    ax_d.set_title("Biological Scope Across 284 Biodivine Models", fontweight="bold", pad=4)
    ax_d.grid(axis="y", color=GRID, lw=0.5)
    ax_d.set_axisbelow(True)
    panel_label(ax_d, "d", x=-0.18, y=1.13)

    save_fig(fig, FIG_DIR / "figS4_error_diagnosis_boundaries")


# ---------------------------------------------------------------------------
# Publication Tables (CSV + booktabs LaTeX in paper/results/)
# ---------------------------------------------------------------------------
def build_all_tables():
    tim = json.loads((EVAL_FINAL / "metadata/training_timings.json").read_text())
    yld = json.loads((EVAL_FINAL / "metadata/active_yield_stats.json").read_text())

    # 1. Table 1: Main 3-Seed Ensemble Benchmarks (Standard + Unseen SCC)
    ens_arms = [
        ("baseline_ens", "Baseline (Root+Forced, $n\\le 6$)", "Baseline (Root+Forced, n<=6)"),
        ("root_only_ens", "Drop ForcedNet (Root-Only, $n\\le 6$)", "Drop ForcedNet (Root-Only, n<=6)"),
        ("root_ft_n6_ens", "+ Active Forced-Frame FT ($n\\le 6$)", "+ Active Forced-Frame FT (n<=6)"),
        ("active_n8_ens", "+ Active Scaling ($n\\le 8$) \\& Calib", "+ Active Scaling (n<=8) & Calib"),
        ("unified_ens", "+ $L_\\infty$ \\& Rel-ODE Loss (Ours)", "+ L_inf & Rel-ODE Loss (Ours)"),
    ]
    ens_grps = [
        ("train", "Train"), ("4p4", "4+4"), ("5p5", "5+5"), ("6p6", "6+6"),
        ("unseen", "Unseen Pairs"), ("dags", "Multi-SCC DAGs"),
        ("scc_7_8", "SCC 7--8"), ("pairs_7_8", "Pairs (n=7,8)"),
        ("scc_9_10", "SCC 9--10*"), ("9p3", "9+3*"),
    ]
    rows1 = []
    for R in (0, 15):
        for aid, _, disp in ens_arms:
            for gk, gl in ens_grps:
                st = eval_single(aid, gk, R)
                row = {"method": disp, "R": R, "benchmark": gl.replace("--", "-"), "N": st["n"]}
                for mk, _ in METRICS:
                    v, lo, hi = st[mk]
                    row[mk], row[f"{mk}_lo"], row[f"{mk}_hi"] = f"{v:.4f}", f"{lo:.4f}", f"{hi:.4f}"
                    if aid != "baseline_ens":
                        d, dlo, _ = eval_paired(aid, "baseline_ens", gk, R)[mk]
                        row[f"{mk}_delta_vs_base"] = f"{d:+.4f}"
                        row[f"{mk}_sig_vs_base"] = "1" if dlo > 0.0 else "0"
                    else:
                        row[f"{mk}_delta_vs_base"], row[f"{mk}_sig_vs_base"] = "0.0000", "0"
                rows1.append(row)
    with open(RES_DIR / "table1_main_benchmarks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows1[0].keys()))
        w.writeheader()
        w.writerows(rows1)

    best1 = {(R, gk, mk): max(eval_single(a[0], gk, R)[mk][0] for a in ens_arms)
             for R in (0, 15) for gk, _ in ens_grps for mk, _ in METRICS}

    def fmt1(aid, gk, R):
        st = eval_single(aid, gk, R)
        out = []
        for mk, _ in METRICS:
            v = st[mk][0]
            s = f"{v:.3f}"
            if s == f"{best1[(R, gk, mk)]:.3f}":
                s = f"\\textbf{{{s}}}"
            if aid != "baseline_ens" and eval_paired(aid, "baseline_ens", gk, R)[mk][1] > 0.0:
                s = f"{s}$^*$"
            out.append(s)
        return "/".join(out)

    tex1 = [
        "% Auto-generated by paper/figures.py. Entries: Count Exact / Position FP-HD / Stability Acc.",
        "\\begin{table*}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{3.5pt}",
        "\\caption{Cumulative 3-seed ensemble progression across standard synthetic benchmarks (top) and large/strictly unseen SCC sizes (bottom). Entries report Count Exact / Position FP-HD / Stability Accuracy. Sizes marked $^*$ ($n=9,10$) never appear in any training or active pool. Bold: best per column; $^*$: 95\\% paired bootstrap CI $>0$ vs.\\ Baseline.}",
        "\\label{tab:main_benchmarks}",
        "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
        "\\multicolumn{7}{l}{\\textbf{Panel A: Standard Synthetic Pairs \\& Multi-SCC DAGs}} \\\\", "\\midrule",
        "Method (3-seed) & Train & 4+4 & 5+5 & 6+6 & Unseen Pairs & Multi-SCC DAGs \\\\", "\\midrule",
    ]
    for R in (0, 15):
        tex1.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{$R = {R}${' (Pure ML)' if R == 0 else ' (Newton-Polished)'}}}}} \\\\")
        for aid, ltx, _ in ens_arms:
            tex1.append(f"{ltx} & " + " & ".join(fmt1(aid, gk, R) for gk in ("train", "4p4", "5p5", "6p6", "unseen", "dags")) + " \\\\")
        if R == 0:
            tex1.append("\\midrule")
    tex1 += [
        "\\midrule",
        "\\multicolumn{7}{l}{\\textbf{Panel B: Large ($n=7,8$) \\& Strictly Unseen ($n=9^*,10^*$) SCC Benchmarks}} \\\\", "\\midrule",
        "Method (3-seed) & SCC 7--8 & Pairs ($n{=}7,8$) & SCC 9--10$^*$ & 9+3$^*$ & \\multicolumn{2}{c}{Notes} \\\\", "\\midrule",
    ]
    for R in (0, 15):
        tex1.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{$R = {R}${' (Pure ML)' if R == 0 else ' (Newton-Polished)'}}}}} \\\\")
        for aid, ltx, _ in ens_arms:
            note = "Final unified model" if aid == "unified_ens" else ("No adapter" if aid != "baseline_ens" else "2-model baseline")
            tex1.append(f"{ltx} & " + " & ".join(fmt1(aid, gk, R) for gk in ("scc_7_8", "pairs_7_8", "scc_9_10", "9p3")) + f" & \\multicolumn{{2}}{{c}}{{{note}}} \\\\")
        if R == 0:
            tex1.append("\\midrule")
    tex1 += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (RES_DIR / "table1_main_benchmarks.tex").write_text("\n".join(tex1) + "\n")
    print(f"wrote {RES_DIR / 'table1_main_benchmarks.csv'} and .tex", flush=True)

    # 2. Table 2: Zero-Shot Biological Transfer (84 Real GRNs + Gap Genes + RACIPE)
    with open(REPO / "logs/real/ensemble_r0/summary.csv", newline="") as fh:
        rrows = list(csv.DictReader(fh))
    bio_arms = [
        ("baseline", "Baseline (Root+Forced, $n\\le 6$)", "Baseline (Root+Forced, n<=6)"),
        ("root_only", "Drop ForcedNet (Root-Only, $n\\le 6$)", "Drop ForcedNet (Root-Only, n<=6)"),
        ("active_n8", "+ Active Scaling ($n\\le 8$) \\& Calib", "+ Active Scaling (n<=8) & Calib"),
        ("ours", "Unified Method (Ours)", "Unified Method (Ours)"),
    ]
    r_grps = [
        ("all", "All 84 GRNs", [r["name"] for r in rrows]),
        ("scc_2_6", "GRN SCC 2-6 (57)", [r["name"] for r in rrows if 2 <= int(r["max_scc"]) <= 6]),
        ("scc_7_10", "GRN SCC 7-10 (27)", [r["name"] for r in rrows if 7 <= int(r["max_scc"]) <= 10]),
        ("scc_9_10", "GRN SCC 9-10* (15)", [r["name"] for r in rrows if int(r["max_scc"]) in (9, 10)]),
    ]
    rows2 = []
    for R in (0, 15):
        for atag, _, disp in bio_arms:
            for gk, gl, nms in r_grps:
                da = load_real_arrays(atag, R, nms)
                db = load_real_arrays("baseline", R, nms)
                st = boot_real(da)
                pd = boot_real(da, db) if atag != "baseline" else None
                rows2.append({
                    "suite": "Real GRNs", "benchmark": gl, "R": R, "method": disp,
                    "metric1": f"{st['count'][0]:.4f}", "metric2": f"{st['fp_hd'][0]:.4f}", "metric3": f"{st['stab_acc'][0]:.4f}",
                    "sig_vs_base": "".join(str(int(pd[k][1] > 0)) for k in ("count", "fp_hd", "stab_acc")) if pd else "000",
                })
            for sub, nets, gl in (
                ("all", ["krumsiek2011", "shin2025"], "RACIPE Pooled All (4,000)"),
                ("all", ["krumsiek2011"], "RACIPE Krumsiek All (2,000)"),
                ("all", ["shin2025"], "RACIPE Shin All (2,000)"),
                ("matched", ["krumsiek2011"], "RACIPE Krumsiek Matched"),
                ("matched", ["shin2025"], "RACIPE Shin Matched"),
            ):
                da = load_racipe_arrays(atag, sub, R, nets)
                db = load_racipe_arrays("baseline", sub, R, nets)
                st = boot_racipe(da, db)
                rows2.append({
                    "suite": "RACIPE", "benchmark": gl, "R": R, "method": disp,
                    "metric1": f"{st['count']['val']:.4f}", "metric2": f"{st['recall']['val']:.4f}",
                    "metric3": f"{st['stable_recall']['val']:.4f}",
                    "sig_vs_base": "".join(str(int(st[k]["ci_lo"] > 0)) for k in ("count", "recall", "stable_recall")) if atag != "baseline" else "000",
                })
    with open(RES_DIR / "table2_biological_transfer.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows2[0].keys()))
        w.writeheader()
        w.writerows(rows2)

    def fmt_real(atag, R, nms):
        da = load_real_arrays(atag, R, nms)
        st = boot_real(da)
        pd = boot_real(da, load_real_arrays("baseline", R, nms)) if atag != "baseline" else None
        out = []
        for mk, _ in METRICS:
            s = f"{st[mk][0]:.3f}"
            if pd and pd[mk][1] > 0.0:
                s = f"{s}$^*$"
            out.append(s)
        return "/".join(out)

    def fmt_rac(atag, sub, R, nets):
        da = load_racipe_arrays(atag, sub, R, nets)
        st = boot_racipe(da, load_racipe_arrays("baseline", sub, R, nets))
        out = []
        for mk in ("count", "recall", "stable_recall"):
            s = f"{st[mk]['val']:.3f}"
            if atag != "baseline" and st[mk]["ci_lo"] > 0.0:
                s = f"{s}$^*$"
            out.append(s)
        return "/".join(out)

    tex2 = [
        "% Auto-generated by paper/figures.py. Zero biological training data used.",
        "\\begin{table*}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{3.0pt}",
        "\\caption{Zero-shot transfer of 3-seed ensembles to 84 published biological GRNs (Count / FP-HD / Stability) and 4{,}000 certified RACIPE cell-fate circuits (Count / FP Recall / Stable Recall). Sizes marked $^*$ ($n=9,10$) are strictly unseen. $^*$: 95\\% paired bootstrap CI $>0$ vs.\\ Baseline.}",
        "\\label{tab:biological_transfer}",
        "\\begin{tabular}{@{}lccccccc@{}}", "\\toprule",
        "Method (3-seed) & GRN All (84) & GRN $2\\text{--}6$ & GRN $7\\text{--}10$ & GRN $9\\text{--}10^*$ & RACIPE Pooled & Krumsiek Match & Shin Match \\\\", "\\midrule",
    ]
    nm_map = {gk: nms for gk, _, nms in r_grps}
    for R in (0, 15):
        tex2.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{$R = {R}${' (Pure ML)' if R == 0 else ' (Newton-Polished)'}}}}} \\\\")
        for atag, ltx, _ in bio_arms:
            cols = [
                fmt_real(atag, R, nm_map["all"]),
                fmt_real(atag, R, nm_map["scc_2_6"]),
                fmt_real(atag, R, nm_map["scc_7_10"]),
                fmt_real(atag, R, nm_map["scc_9_10"]),
                fmt_rac(atag, "all", R, ["krumsiek2011", "shin2025"]),
                fmt_rac(atag, "matched", R, ["krumsiek2011"]),
                fmt_rac(atag, "matched", R, ["shin2025"]),
            ]
            tex2.append(f"{ltx} & " + " & ".join(cols) + " \\\\")
        if R == 0:
            tex2.append("\\midrule")
    tex2 += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (RES_DIR / "table2_biological_transfer.tex").write_text("\n".join(tex2) + "\n")
    print(f"wrote {RES_DIR / 'table2_biological_transfer.csv'} and .tex", flush=True)

    # 3. Table S1: Isolated Single-Seed (seed=0) Ablations
    abl_sections = [
        ("Ablation 1: Frozen Adapter vs. Unfrozen Forced-Frame RootNet", [
            ("baseline_seed0", "Baseline (Root+Forced, n<=6)", "2.45M", "240,000", "—"),
            ("root_only_seed0", "Drop ForcedNet (Root-Only, n<=6)", "2.31M", "120,000", "—"),
            ("forced_random_seed0", "ForcedNet + Random (4+4..6+6)", "66k pairs", f"{tim['forced_random_seed0']['total_steps']:,}", f"{tim['forced_random_seed0']['elapsed_s']/60:.1f}m"),
            ("forced_active_seed0", "ForcedNet + Active (4+4..6+6)", "66k pairs", f"{tim['forced_active_seed0']['total_steps']:,}", f"{tim['forced_active_seed0']['elapsed_s']/60:.1f}m"),
            ("forced_active_infobatch_seed0", "ForcedNet + Active + InfoBatch", "66k pairs", f"{tim['forced_active_infobatch_seed0']['total_steps']:,}", f"{tim['forced_active_infobatch_seed0']['elapsed_s']/60:.1f}m"),
            ("root_ft_active_infobatch_n6_seed0", "Unfrozen RootNet FT + Active + InfoBatch (n<=6)", "+400k", f"{tim['root_ft_active_infobatch_n6_seed0']['total_steps']:,}", f"{tim['root_ft_active_infobatch_n6_seed0']['elapsed_s']/60:.1f}m"),
        ]),
        ("Ablation 2: Uniform Random vs. Power-SBAL Active (Matched Budget)", [
            ("root_ft_random_n6_seed0", "RootNet FT + Random (400k, n<=6, Standard)", "+400k", f"{tim['root_ft_random_n6_seed0']['total_steps']:,}", f"{tim['root_ft_random_n6_seed0']['elapsed_s']/60:.1f}m"),
            ("root_ft_active_n6_seed0", "RootNet FT + Active (400k, n<=6, Standard)", "+400k", f"{tim['root_ft_active_n6_seed0']['total_steps']:,}", f"{tim['root_ft_active_n6_seed0']['elapsed_s']/60:.1f}m"),
            ("root_ft_random_n8_seed0", "RootNet FT + Random (420k, n<=8, Standard)", "+420k", f"{tim['root_ft_random_n8_seed0']['total_steps']:,}", f"{tim['root_ft_random_n8_seed0']['elapsed_s']/60:.1f}m"),
            ("root_ft_active_infobatch_n8_seed0", "RootNet FT + Active + InfoBatch (420k, n<=8)", "+420k", f"{tim['root_ft_active_infobatch_n8_seed0']['total_steps']:,}", f"{tim['root_ft_active_infobatch_n8_seed0']['elapsed_s']/60:.1f}m"),
        ]),
        ("Ablation 3: Standard Sampler vs. Dynamic Pruning (InfoBatch, Identical Data)", [
            ("forced_active_seed0", "ForcedNet + Active (Standard Sampler)", "66k pairs", f"{tim['forced_active_seed0']['total_steps']:,}", f"{tim['forced_active_seed0']['elapsed_s']/60:.1f}m"),
            ("forced_active_infobatch_seed0", "ForcedNet + Active (InfoBatch, -28.8% steps)", "66k pairs", f"{tim['forced_active_infobatch_seed0']['total_steps']:,}", f"{tim['forced_active_infobatch_seed0']['elapsed_s']/60:.1f}m"),
            ("root_ft_active_n6_seed0", "RootNet FT + Active (n<=6, Standard)", "+400k", f"{tim['root_ft_active_n6_seed0']['total_steps']:,}", f"{tim['root_ft_active_n6_seed0']['elapsed_s']/60:.1f}m"),
            ("root_ft_active_infobatch_n6_seed0", "RootNet FT + Active (n<=6, InfoBatch, -20.6%)", "+400k", f"{tim['root_ft_active_infobatch_n6_seed0']['total_steps']:,}", f"{tim['root_ft_active_infobatch_n6_seed0']['elapsed_s']/60:.1f}m"),
        ]),
        ("Ablation 4: Standard Mean Loss vs. Worst-Gene (L_inf) & Relative-ODE Loss (Matched Data)", [
            ("mean_loss_n8_seed0", "Mean Loss (2-Rd Active n<=8 + InfoBatch + Calib)", "+410k", f"{tim['mean_loss_n8_seed0']['total_steps']:,}", f"{tim['mean_loss_n8_seed0']['elapsed_s']/60:.1f}m"),
            ("unified_seed0", "+ Worst-Gene (L_inf) & Relative-ODE Loss", "+410k", f"{tim['unified_seed0']['total_steps']:,}", f"{tim['unified_seed0']['elapsed_s']/60:.1f}m"),
        ]),
    ]
    rows_s1 = []
    tex_s1 = [
        "% Auto-generated by paper/figures.py. Single-seed (seed=0) isolated ablations at R = 0.",
        "\\begin{table*}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{3.0pt}",
        "\\caption{Isolated single-seed ($\\text{seed}=0$) ablations separating backbone unfreezing, Power-SBAL active generation, InfoBatch dynamic pruning, and Worst-Gene ($L_\\infty$) + Relative-ODE supervision ($R=0$, Count / FP-HD / Stability).}",
        "\\label{tab:isolated_ablations}",
        "\\begin{tabular}{@{}lrrccccc@{}}", "\\toprule",
        "Configuration (seed=0) & Steps & GPU Time & Train & 6+6 & Unseen Pairs & Multi-SCC DAGs & SCC $9\\text{--}10^*$ \\\\", "\\midrule",
    ]
    for si, (sec, entries) in enumerate(abl_sections):
        if si > 0:
            tex_s1.append("\\midrule")
        sec_tex = sec.replace("&", "\\&").replace("L_inf", "$L_\\infty$")
        tex_s1.append(f"\\multicolumn{{8}}{{l}}{{\\textbf{{{sec_tex}}}}} \\\\")
        for aid, disp, bud_s, steps_s, wall_s in entries:
            cells = []
            rec = {"section": sec, "method": disp, "budget": bud_s, "steps": steps_s, "gpu_time": wall_s}
            for gk in ("train", "6p6", "unseen", "dags", "scc_9_10"):
                if gk == "scc_9_10" and ARM_PATHS[aid][1] is None:
                    cells.append("—")
                    rec[gk] = ""
                else:
                    st = eval_single(aid, gk, 0)
                    s = f"{st['count'][0]:.3f}/{st['fp_hd'][0]:.3f}/{st['stab_acc'][0]:.3f}"
                    cells.append(s)
                    rec[gk] = s
            rows_s1.append(rec)
            ltx = disp.replace("&", "\\&").replace("<=", "$\\le$").replace("L_inf", "$L_\\infty$").replace("%", "\\%")
            tex_s1.append(f"{ltx} & {steps_s} & {wall_s} & " + " & ".join(cells) + " \\\\")
    tex_s1 += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    with open(RES_DIR / "tableS1_isolated_ablations.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_s1[0].keys()))
        w.writeheader()
        w.writerows(rows_s1)
    (RES_DIR / "tableS1_isolated_ablations.tex").write_text("\n".join(tex_s1) + "\n")
    print(f"wrote {RES_DIR / 'tableS1_isolated_ablations.csv'} and .tex", flush=True)

    # 4. Table S2: From-Scratch 0.25x Data Efficiency
    rep_fs = json.loads((EVAL_FINAL / "metadata/from_scratch_bootstrap.json").read_text())
    bud = load_from_scratch_budget()
    fs_arms = [
        ("baseline_seed0", "Baseline (1.0x Data, Root+Forced)", "Baseline (1.0$\\times$ Data, Root+Forced)",
         bud["n_ad"], "240,000", "—"),
        ("root_only_seed0", "Drop ForcedNet (1.0x Data, Root-Only)", "Drop ForcedNet (1.0$\\times$ Data, Root-Only)",
         bud["n_a"], "120,000", "—"),
        ("from_scratch_random_025x_seed0", "From-Scratch Random (0.25x Data, n<=8)", "From-Scratch Random (0.25$\\times$ Data, $n\\le 8$)",
         bud["n_rnd"], f"{bud['rnd_steps']:,}", f"{bud['rnd_train_s']/60:.1f}m"),
        ("from_scratch_active_025x_seed0", "From-Scratch Active + InfoBatch (0.25x, n<=8)", "From-Scratch Active + InfoBatch (0.25$\\times$, $n\\le 8$)",
         bud["n_act"], f"{bud['act_steps']:,} (+30k)", f"{bud['act_train_s']/60:.1f}m"),
        ("unified_seed0", "Fine-Tuned Full Recipe (1.18x Data, Ref.)", "Fine-Tuned Full Recipe (1.18$\\times$ Data, Ref.)",
         bud["n_ft"], f"{bud['ft_steps']:,}", f"{bud['ft_train_s']/60:.1f}m FT"),
    ]
    rows_s2 = []
    for R in (0, 15):
        rk = str(R)
        for aid, disp, _, n_sys, steps, wall in fs_arms:
            for dom, src, gks, mks in (
                ("Synthetic", "synthetic", ["train", "6p6", "unseen", "dags", "pairs_7_8", "scc_9_10", "9p3"], ("count", "fp_hd", "stab_acc")),
                ("Real GRNs", "real_grn", ["real_all", "real_scc_2_6", "real_scc_7_10", "real_scc_9_10"], ("count", "fp_hd", "stab_acc")),
                ("RACIPE", "racipe", ["pooled_all", "krumsiek2011", "shin2025"], ("count", "recall", "stable_recall")),
            ):
                for gk in gks:
                    m = rep_fs[src][rk][gk][aid]
                    rows_s2.append({
                        "domain": dom, "benchmark": gk, "R": R, "method": disp,
                        "train_systems": n_sys, "steps": steps, "gpu_time": wall,
                        "m1": f"{m[mks[0]]['val']:.4f}", "m2": f"{m[mks[1]]['val']:.4f}", "m3": f"{m[mks[2]]['val']:.4f}",
                    })
    with open(RES_DIR / "tableS2_from_scratch_efficiency.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_s2[0].keys()))
        w.writeheader()
        w.writerows(rows_s2)

    comp4 = [a[0] for a in fs_arms[:4]]
    def fmt_fs(src, psrc, R, gk, aid, mks):
        rk = str(R)
        best = {mk: max(rep_fs[src][rk][gk][a][mk]["val"] for a in comp4) for mk in mks}
        parts = []
        for mk in mks:
            v = rep_fs[src][rk][gk][aid][mk]["val"]
            s = f"{v:.3f}"
            if aid in comp4 and s == f"{best[mk]:.3f}":
                s = f"\\textbf{{{s}}}"
            if aid == "from_scratch_active_025x_seed0":
                sg = _fs_sig(rep_fs[psrc][rk][gk]["active_vs_baseline"],
                             rep_fs[psrc][rk][gk]["active_vs_random"], mk)
                if sg:
                    sg_tex = sg.replace("†", "\\dagger")
                    s = f"{s}$^{{{sg_tex}}}$"
            parts.append(s)
        return "/".join(parts)

    tex_s2 = [
        "% Auto-generated by paper/figures.py. Single-seed (seed=0) 0.25x from-scratch efficiency study.",
        "\\begin{table*}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{2.8pt}",
        "\\caption{From-scratch $4\\times$ data-efficiency study ($\\text{seed}=0$). Strictly random initialization on $568{,}490$ systems ($0.246\\times$ Corpus~A; $4.31\\times$ fewer than Corpus~A+D) with $87{,}659$ final optimizer steps ($-27.0\\%$ vs.\\ matched Random). $^*$: 95\\% CI $>0$ vs.\\ Baseline ($1.0\\times$); $^\\dagger$: 95\\% CI $>0$ vs.\\ Random ($0.25\\times$).}",
        "\\label{tab:from_scratch}",
        "\\begin{tabular}{@{}lrrcccccc@{}}", "\\toprule",
        "\\multicolumn{9}{l}{\\textbf{Panel A: Synthetic Benchmarks} (Count / FP-HD / Stability, $R=0$ and $R=15$)} \\\\", "\\midrule",
        "Method (seed=0) & Systems & Steps & Train & 6+6 & Unseen & DAGs & Pairs ($n{=}7,8$) & SCC $9\\text{--}10^*$ \\\\", "\\midrule",
    ]
    for R in (0, 15):
        tex_s2.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{$R = {R}$}}}} \\\\")
        for idx, (aid, _, ltx, n_sys, steps, _) in enumerate(fs_arms):
            if idx == 4:
                tex_s2.append("\\cmidrule(lr){1-9}")
            cols = [fmt_fs("synthetic", "paired_synthetic", R, gk, aid, ("count", "fp_hd", "stab_acc"))
                    for gk in ("train", "6p6", "unseen", "dags", "pairs_7_8", "scc_9_10")]
            tex_s2.append(f"{ltx} & {n_sys:,} & {steps} & " + " & ".join(cols) + " \\\\")
        if R == 0:
            tex_s2.append("\\midrule")
    tex_s2 += [
        "\\midrule",
        "\\multicolumn{9}{l}{\\textbf{Panel B: Zero-Shot Biological Transfer} (Real GRNs: Count/FP-HD/Stab; RACIPE: Count/Recall/Stable Recall, $R=0$)} \\\\", "\\midrule",
        "Method (seed=0) & Systems & GPU Time & GRN All & GRN $2\\text{--}6$ & GRN $7\\text{--}10$ & GRN $9\\text{--}10^*$ & RACIPE Pooled & RACIPE Shin \\\\", "\\midrule",
    ]
    for idx, (aid, _, ltx, n_sys, _, wall) in enumerate(fs_arms):
        if idx == 4:
            tex_s2.append("\\cmidrule(lr){1-9}")
        cg = [fmt_fs("real_grn", "paired_real_grn", 0, gk, aid, ("count", "fp_hd", "stab_acc"))
              for gk in ("real_all", "real_scc_2_6", "real_scc_7_10", "real_scc_9_10")]
        cr = [fmt_fs("racipe", "paired_racipe", 0, gk, aid, ("count", "recall", "stable_recall"))
              for gk in ("pooled_all", "shin2025")]
        tex_s2.append(f"{ltx} & {n_sys:,} & {wall} & " + " & ".join(cg + cr) + " \\\\")
    tex_s2 += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (RES_DIR / "tableS2_from_scratch_efficiency.tex").write_text("\n".join(tex_s2) + "\n")
    print(f"wrote {RES_DIR / 'tableS2_from_scratch_efficiency.csv'} and .tex", flush=True)

    # 5. Table S3: Latency Speedups & Learn-then-Test Selective Deferral
    lat = json.loads((EVAL_FINAL / "bio_ops/latency/latency_summary.json").read_text())
    sel = json.loads((EVAL_FINAL / "bio_ops/select/select_ltt.json").read_text())
    rows_s3 = []
    for dev in ("cuda", "cpu"):
        for s in ("test_3p3", "test_4p4", "test_5p5", "test_6p6", "test_dag_diamond3333"):
            st = lat["stats"][s][dev]
            for R in (0, 15):
                bm = st[f"baseline_r{R}"]["median_ms"]
                om = st[f"ours_r{R}"]["median_ms"]
                sm = st["solver_dag"]["median_ms"] if "solver_dag" in st else float("nan")
                rows_s3.append({
                    "section": "latency", "device": dev.upper(), "benchmark": s, "R": R,
                    "baseline_ms": f"{bm:.2f}", "ours_ms": f"{om:.2f}",
                    "speedup_vs_base": f"{bm/om:.2f}x", "solver_dag_ms": f"{sm:.2f}",
                })
    with open(RES_DIR / "tableS3_latency_deferral.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_s3[0].keys()))
        w.writeheader()
        w.writerows(rows_s3)

    tex_s3 = [
        "% Auto-generated by paper/figures.py. Single-case latency and Learn-then-Test selective deferral.",
        "\\begin{table*}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{4.0pt}",
        "\\caption{Operational efficiency of the unified 3-seed ensemble: interleaved single-case GPU/CPU latency speedup from eliminating \\texttt{ForcedNet} (top) and Learn-then-Test selective deferral coverage, empirical risk, and AURC at $\\delta=0.10$ (bottom).}",
        "\\label{tab:latency_deferral}",
        "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
        "\\multicolumn{7}{l}{\\textbf{Panel A: Median Per-Case Inference Latency (ms) \\& Speedup vs.\\ Baseline (Root+Forced)}} \\\\", "\\midrule",
        "Benchmark & GPU Base ($R{=}0$) & GPU Ours ($R{=}0$) & Speedup & GPU Ours ($R{=}15$) & CPU Ours ($R{=}0$) & GPU DAG Solver \\\\", "\\midrule",
    ]
    for s, sl in (("test_3p3", "3+3 (6g)"), ("test_4p4", "4+4 (8g)"), ("test_5p5", "5+5 (10g)"),
                  ("test_6p6", "6+6 (12g)"), ("test_dag_diamond3333", "Diamond DAG (12g)")):
        gc = lat["stats"][s]["cuda"]
        cc = lat["stats"][s]["cpu"]
        sp = gc["baseline_r0"]["median_ms"] / gc["ours_r0"]["median_ms"]
        tex_s3.append(
            f"{sl} & {gc['baseline_r0']['median_ms']:.1f} & \\textbf{{{gc['ours_r0']['median_ms']:.1f}}} & "
            f"\\textbf{{{sp:.2f}$\\times$}} & {gc['ours_r15']['median_ms']:.1f} & "
            f"{cc['ours_r0']['median_ms']:.1f} & {gc['solver_dag']['median_ms']:.1f} \\\\"
        )
    tex_s3 += [
        "\\midrule",
        "\\multicolumn{7}{l}{\\textbf{Panel B: Learn-then-Test Selective Deferral ($R=0$, $\\delta=0.10$; Coverage / Empirical Risk)}} \\\\", "\\midrule",
        "Method (3-seed) & $\\alpha=0.05$ (Unseen) & $\\alpha=0.10$ (Unseen) & $\\alpha=0.15$ (Unseen) & $\\alpha=0.20$ (Unseen) & AURC (Train) & AURC (Unseen) \\\\", "\\midrule",
    ]
    for ak, ltx in (("baseline", "Baseline (Root+Forced, $n\\le 6$)"), ("ours", "Unified Method (Ours)")):
        cols = []
        for a in ("0.05", "0.10", "0.15", "0.20"):
            p = sel["ltt"][ak]["0"][a]["pool_unseen"]
            cols.append(f"{p['cov']:.3f} / {p['risk']:.3f}")
        au_t = sel["aurc"][ak]["0"]["train"]["aurc"]
        au_u = sel["aurc"][ak]["0"]["unseen"]["aurc"]
        tex_s3.append(f"{ltx} & " + " & ".join(cols) + f" & {au_t:.4f} & {au_u:.4f} \\\\")
    tex_s3 += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (RES_DIR / "tableS3_latency_deferral.tex").write_text("\n".join(tex_s3) + "\n")
    print(f"wrote {RES_DIR / 'tableS3_latency_deferral.csv'} and .tex", flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    set_style()
    tasks = {
        "fig2": plot_fig2,
        "fig3": plot_fig3,
        "fig4": plot_fig4,
        "fig5": plot_fig5,
        "figS1": plot_figS1,
        "figS2": plot_figS2,
        "figS3": plot_figS3,
        "figS4": plot_figS4,
        "tables": build_all_tables,
    }
    wanted = args.only if args.only else list(tasks.keys())
    for k in wanted:
        tasks[k]()
    print("All requested PNAS figures and tables generated successfully.", flush=True)


if __name__ == "__main__":
    main()
