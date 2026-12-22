"""Unified PNAS figure and LaTeX table generator.

Reads strictly from verified evaluation logs under logs/eval_final/ and logs/homotopy/
(plus exact sample counts from work/full/corpusA/cache), computing 10,000-resample paired
bootstrap 95% CIs (seed=0) directly from per-case CSVs.

Organization:
  - Main figures (fig2, fig3, fig5) showcase diverse external baselines (Compositional MLP,
    Whole-Network GNN, ODE Time-Integration 32-IC, Random Log-Newton Whole/DAG 16- & 64-seed)
    against Ours (Pure ML, R=0) and Ours (Brouwer-Verified, R=15).
  - All internal method progressions and component ablations live in fig4 (Ablations)
    and SI Appendix (figS1, figS2).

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
import argparse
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

FIG_DIR = REPO / "paper" / "figures"
RES_DIR = REPO / "paper" / "results"
EVAL_FINAL = REPO / "logs" / "eval_final"
R15_DIR = EVAL_FINAL / "r15_verified"
EXT_DIR = EVAL_FINAL / "external"

MM = 1.0 / 25.4
FULL = 183.0 * MM

# Unified Okabe-Ito / Tol colorblind-safe palette (shared with paper/schematics.py)
INK = "#1A1A1A"
INK2 = "#4D4D4D"
GRID = "#EBEBEB"
SHADE = "#EFF3F8"
RULE = "#BDBDBD"

# External baselines (neutral / warm tones) vs. Ours (cool blue & emerald teal)
C_MLP = "#A6A6A6"        # Light slate gray: Compositional MLP
C_WHOLE = "#4D4D4D"      # Charcoal gray: Whole-Network GNN
C_ODE = "#E69F00"        # Amber/gold: ODE Time-Integration (32-IC)
C_RN_W = "#CC79A7"       # Muted rose: Random Log-Newton Whole (16-seed, R=15)
C_RN_D16 = "#D55E00"     # Vermilion: Random Log-Newton DAG (16-seed, R=15)
C_RN_D64 = "#7570B3"     # Purple: Random Log-Newton DAG (64-seed, R=15)
C_OURS_R0 = "#0072B2"    # Deep blue: Ours (Pure ML, R=0)
C_OURS_R15 = "#009E73"   # Emerald teal: Ours (Brouwer-Verified, R=15)

# Internal ablation palette (fig4, figS1, figS2)
C_NOCNT = "#CC79A7"      # Ours w/o Count Head
C_UNIF = "#56B4E9"       # Ours (Uniform, n<=6)
C_ACT6 = "#0072B2"       # Ours (+ Active & InfoBatch, n<=6)
C_ACT8 = "#7570B3"       # Ours (+ Active n<=8 & Calib)
C_FULL = "#009E73"       # Ours (Full: + L_inf & Rel-ODE)
C_FS = "#1B7837"         # Ours (From-Scratch 0.25x, 3-seed)
C_RAND = "#E69F00"       # Matched Random / 0.25x Random
C_SOLV = "#D55E00"       # Reference solver / risk ceiling

N_BOOT = 10000
BOOT_SEED = 0

METRICS = [
    ("count", "Count Exact"),
    ("fp_hd", "Position Recall (FP ≤ 0.5 dec)"),
    ("stab_acc", "Stability Accuracy"),
]

# Benchmark group definitions: (dir_kind, set_list)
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

# Directory maps: (pairs_dags_dir, unseen_scc_dir)
ARM_PATHS_R0 = {
    "whole_gnn": (EVAL_FINAL / "pairs_dags/whole_gnn", EVAL_FINAL / "unseen_scc/whole_gnn"),
    "compositional_mlp": (EVAL_FINAL / "pairs_dags/compositional_mlp", EXT_DIR / "unseen_scc/compositional_mlp"),
    "ode_32ic": (EXT_DIR / "pairs_dags/ode_32ic", EXT_DIR / "unseen_scc/ode_32ic"),
    "ours_no_count_head_ens": (EVAL_FINAL / "pairs_dags/ours_no_count_head_ens", None),
    "ours_uniform_n6_ens": (EVAL_FINAL / "pairs_dags/ours_uniform_n6_ens",
                            EVAL_FINAL / "unseen_scc/ours_uniform_n6_ens"),
    "ours_random_n6_ens": (EVAL_FINAL / "pairs_dags/ours_random_n6_ens",
                           EVAL_FINAL / "unseen_scc/ours_random_n6_ens"),
    "ours_active_n6_ens": (EVAL_FINAL / "pairs_dags/ours_active_n6_ens",
                           EVAL_FINAL / "unseen_scc/ours_active_n6_ens"),
    "ours_active_ib_n6_ens": (EVAL_FINAL / "pairs_dags/ours_active_ib_n6_ens",
                              EVAL_FINAL / "unseen_scc/ours_active_ib_n6_ens"),
    "ours_random_n8_ens": (EVAL_FINAL / "pairs_dags/ours_random_n8_ens",
                           EVAL_FINAL / "unseen_scc/ours_random_n8_ens"),
    "ours_active_n8_ens": (EVAL_FINAL / "pairs_dags/ours_active_n8_ens",
                           EVAL_FINAL / "unseen_scc/ours_active_n8_ens"),
    "ours_active_ib_n8_ens": (EVAL_FINAL / "pairs_dags/ours_active_ib_n8_ens",
                              EVAL_FINAL / "unseen_scc/ours_active_ib_n8_ens"),
    "ours_active_n8_calib_ens": (EVAL_FINAL / "pairs_dags/ours_active_n8_calib_ens",
                                 EVAL_FINAL / "unseen_scc/ours_active_n8_calib_ens"),
    "ours_full_ens": (EVAL_FINAL / "pairs_dags/ours_full_ens",
                      EVAL_FINAL / "unseen_scc/ours_full_ens"),
    "from_scratch_active_025x_ens": (EVAL_FINAL / "pairs_dags/from_scratch_active_025x_ens",
                                     EVAL_FINAL / "unseen_scc/from_scratch_active_025x_ens"),
    "from_scratch_random_025x_ens": (EVAL_FINAL / "pairs_dags/from_scratch_random_025x_ens",
                                     EVAL_FINAL / "unseen_scc/from_scratch_random_025x_ens"),
    "ours_uniform_n6_seed0": (EVAL_FINAL / "pairs_dags/ours_uniform_n6_seed0",
                              EVAL_FINAL / "unseen_scc/ours_uniform_n6_seed0"),
    "ours_full_seed0": (EVAL_FINAL / "pairs_dags/ours_full_seed0",
                        EVAL_FINAL / "unseen_scc/ours_full_seed0"),
    "from_scratch_random_025x_seed0": (EVAL_FINAL / "pairs_dags/from_scratch_random_025x_seed0",
                                       EVAL_FINAL / "unseen_scc/from_scratch_random_025x_seed0"),
    "from_scratch_active_025x_seed0": (EVAL_FINAL / "pairs_dags/from_scratch_active_025x_seed0",
                                       EVAL_FINAL / "unseen_scc/from_scratch_active_025x_seed0"),
}

ARM_PATHS_R15 = {
    "whole_gnn": (R15_DIR / "pairs_dags/whole_gnn", R15_DIR / "unseen_scc/whole_gnn"),
    "log_newton_whole_16": (EXT_DIR / "pairs_dags/log_newton_whole_16", EXT_DIR / "unseen_scc/log_newton_whole_16"),
    "log_newton_dag_16": (EXT_DIR / "pairs_dags/log_newton_dag_16", EXT_DIR / "unseen_scc/log_newton_dag_16"),
    "log_newton_dag_16_s30": (EXT_DIR / "pairs_dags/log_newton_dag_16_s30", EXT_DIR / "unseen_scc/log_newton_dag_16_s30"),
    "log_newton_dag_16_s60": (EXT_DIR / "pairs_dags/log_newton_dag_16_s60", EXT_DIR / "unseen_scc/log_newton_dag_16_s60"),
    "log_newton_dag_16_s200": (EXT_DIR / "pairs_dags/log_newton_dag_16_s200", EXT_DIR / "unseen_scc/log_newton_dag_16_s200"),
    "log_newton_dag_64": (EXT_DIR / "pairs_dags/log_newton_dag_64", EXT_DIR / "unseen_scc/log_newton_dag_64"),
    "log_newton_dag_64_s30": (EXT_DIR / "pairs_dags/log_newton_dag_64_s30", EXT_DIR / "unseen_scc/log_newton_dag_64_s30"),
    "log_newton_dag_64_s60": (EXT_DIR / "pairs_dags/log_newton_dag_64_s60", EXT_DIR / "unseen_scc/log_newton_dag_64_s60"),
    "log_newton_dag_64_s200": (EXT_DIR / "pairs_dags/log_newton_dag_64_s200", EXT_DIR / "unseen_scc/log_newton_dag_64_s200"),
    "ours_uniform_n6_ens": (R15_DIR / "pairs_dags/ours_uniform_n6_ens",
                            R15_DIR / "unseen_scc/ours_uniform_n6_ens"),
    "ours_full_ens": (R15_DIR / "pairs_dags/ours_full_ens",
                      R15_DIR / "unseen_scc/ours_full_ens"),
    "from_scratch_active_025x_ens": (R15_DIR / "pairs_dags/from_scratch_active_025x_ens",
                                     R15_DIR / "unseen_scc/from_scratch_active_025x_ens"),
    "from_scratch_random_025x_ens": (R15_DIR / "pairs_dags/from_scratch_random_025x_ens",
                                     R15_DIR / "unseen_scc/from_scratch_random_025x_ens"),
    "ours_uniform_n6_seed0": (R15_DIR / "pairs_dags/ours_uniform_n6_seed0",
                              R15_DIR / "unseen_scc/ours_uniform_n6_seed0"),
    "ours_full_seed0": (R15_DIR / "pairs_dags/ours_full_seed0",
                        R15_DIR / "unseen_scc/ours_full_seed0"),
    "from_scratch_random_025x_seed0": (R15_DIR / "pairs_dags/from_scratch_random_025x_seed0",
                                       R15_DIR / "unseen_scc/from_scratch_random_025x_seed0"),
    "from_scratch_active_025x_seed0": (R15_DIR / "pairs_dags/from_scratch_active_025x_seed0",
                                       R15_DIR / "unseen_scc/from_scratch_active_025x_seed0"),
}


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 6.4,
        "axes.titlesize": 6.8,
        "axes.labelsize": 6.2,
        "xtick.labelsize": 5.5,
        "ytick.labelsize": 5.5,
        "legend.fontsize": 5.4,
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
        "legend.columnspacing": 0.9,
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


def load_synth_arrays(arm_id, gkey, R, k3_only=False):
    ck = (arm_id, gkey, R, k3_only)
    if ck not in _ARR_CACHE:
        kind, sets = GROUPS[gkey]
        pmap = ARM_PATHS_R15 if R > 0 else ARM_PATHS_R0
        assert arm_id in pmap, f"{arm_id} not available at R={R}"
        dpath = pmap[arm_id][0 if kind == "pairs_dags" else 1]
        assert dpath is not None, f"{arm_id} has no {kind} logs at R={R}"
        arr = analysis.load_group(str(dpath.parent), dpath.name, sets, R)
        if k3_only:
            mask = arr["n_gt"] >= 3
            arr = {k: v[mask] for k, v in arr.items()}
        _ARR_CACHE[ck] = arr
    return _ARR_CACHE[ck]


def eval_single(arm_id, gkey, R, k3_only=False):
    ck = (arm_id, gkey, R, k3_only)
    if ck not in _SINGLE_CACHE:
        arr = load_synth_arrays(arm_id, gkey, R, k3_only=k3_only)
        pts, reps = analysis.bootstrap([arr], N_BOOT, np.random.default_rng(BOOT_SEED))
        out = {"n": int(arr["n_gt"].size), "majority": float(pts[0]["majority"])}
        for mk in ("count", "set_exact", "fp_hd", "stab_acc"):
            lo, hi = np.percentile(reps[0][mk], [2.5, 97.5])
            out[mk] = (float(pts[0][mk]), float(lo), float(hi))
        _SINGLE_CACHE[ck] = out
    return _SINGLE_CACHE[ck]


def eval_paired(arm_a, R_a, arm_b, R_b, gkey, k3_only=False):
    ck = (arm_a, R_a, arm_b, R_b, gkey, k3_only)
    if ck not in _PAIRED_CACHE:
        da = load_synth_arrays(arm_a, gkey, R_a, k3_only=k3_only)
        db = load_synth_arrays(arm_b, gkey, R_b, k3_only=k3_only)
        assert np.array_equal(da["n_gt"], db["n_gt"]), f"GT mismatch {arm_a} vs {arm_b} on {gkey}"
        pts, reps = analysis.bootstrap([da, db], N_BOOT, np.random.default_rng(BOOT_SEED))
        out = {}
        for mk in ("count", "set_exact", "fp_hd", "stab_acc"):
            d = reps[0][mk] - reps[1][mk]
            lo, hi = np.percentile(d, [2.5, 97.5])
            out[mk] = (float(pts[0][mk] - pts[1][mk]), float(lo), float(hi))
        _PAIRED_CACHE[ck] = out
    return _PAIRED_CACHE[ck]


def _real_dir(arm_tag, R):
    if arm_tag in ("compositional_mlp", "ode_32ic") or arm_tag.startswith("log_newton_dag_"):
        return EXT_DIR / f"real_grn/{arm_tag}_r{R}"
    base = R15_DIR if R > 0 else EVAL_FINAL
    return base / f"bio_ops/real_grn/{arm_tag}_r{R}"


def load_real_arrays(arm_tag, R, names):
    cols = analysis.BOOT_FIELDS
    d = _real_dir(arm_tag, R)
    out = {k: [] for k in cols}
    for nm in names:
        with open(d / f"{nm}.csv", newline="") as fh:
            for r in csv.DictReader(fh):
                for k in cols:
                    out[k].append(float(r[k]))
    return {k: np.array(v, dtype=np.float64) for k, v in out.items()}


def boot_real(da, db=None):
    mks = ("count", "set_exact", "fp_hd", "stab_acc")
    if db is None:
        pts, reps = analysis.bootstrap([da], N_BOOT, np.random.default_rng(BOOT_SEED))
        return {mk: (float(pts[0][mk]), *map(float, np.percentile(reps[0][mk], [2.5, 97.5]))) for mk in mks}
    assert np.array_equal(da["n_gt"], db["n_gt"])
    pts, reps = analysis.bootstrap([da, db], N_BOOT, np.random.default_rng(BOOT_SEED))
    return {mk: (float(pts[0][mk] - pts[1][mk]), *map(float, np.percentile(reps[0][mk] - reps[1][mk], [2.5, 97.5])))
            for mk in mks}


def _racipe_dir(arm_tag, subset, R):
    if arm_tag in ("compositional_mlp", "ode_32ic") or arm_tag.startswith("log_newton_dag_"):
        return EXT_DIR / f"racipe/{arm_tag}_{subset}_r{R}"
    base = R15_DIR if R > 0 else EVAL_FINAL
    return base / f"bio_ops/racipe/{arm_tag}_{subset}_r{R}"


def load_racipe_arrays(arm_tag, subset, R, nets):
    d_root = _racipe_dir(arm_tag, subset, R)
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
        "set_exact": d["set_exact"][idx].mean(1),
        "recall": d["fp_hits"][idx].sum(1) / ngt,
        "precision": d["fp_hits"][idx].sum(1) / npred,
        "stable_recall": d["stable_hits"][idx].sum(1) / sgt,
        "pattern_recall": d["pattern_hits"][idx].sum(1) / pats,
    }


def boot_racipe(da, db=None):
    n = da["n_gt"].size
    rng = np.random.default_rng(BOOT_SEED)
    ar = np.arange(n)[None]
    pa = {k: float(v[0]) for k, v in _racipe_stats(da, ar).items()}
    pb = {k: float(v[0]) for k, v in _racipe_stats(db, ar).items()} if db is not None else None
    if db is not None:
        assert np.array_equal(da["n_gt"], db["n_gt"])
    ra = {k: [] for k in pa}
    rd = {k: [] for k in pa} if db is not None else None
    for s in range(0, N_BOOT, 1000):
        idx = rng.integers(0, n, (min(1000, N_BOOT - s), n))
        ma = _racipe_stats(da, idx)
        for k in pa:
            ra[k].append(ma[k])
        if db is not None:
            mb = _racipe_stats(db, idx)
            for k in pa:
                rd[k].append(ma[k] - mb[k])
    out = {}
    for k in pa:
        alo, ahi = np.percentile(np.concatenate(ra[k]), [2.5, 97.5])
        rec = {"val": pa[k], "lo": float(alo), "hi": float(ahi)}
        if db is not None:
            dlo, dhi = np.percentile(np.concatenate(rd[k]), [2.5, 97.5])
            rec.update(ref=pb[k], delta=float(pa[k] - pb[k]), ci_lo=float(dlo), ci_hi=float(dhi))
        out[k] = rec
    return out


# ---------------------------------------------------------------------------
# Figure 2: Standard Synthetic Pairs (3+3..6+6) & Multi-SCC DAGs [External Baselines vs. Ours]
# ---------------------------------------------------------------------------
def plot_fig2():
    sel = json.loads((R15_DIR / "select_ltt_full.json").read_text())
    fig = plt.figure(figsize=(FULL, 174.0 * MM))
    gs = GridSpec(
        3, 3, figure=fig,
        height_ratios=[1.08, 1.08, 0.96],
        hspace=0.50, wspace=0.26,
        left=0.068, right=0.985, top=0.875, bottom=0.065,
    )

    methods = [
        ("compositional_mlp", 0, "Compositional MLP", C_MLP, "s", ":"),
        ("whole_gnn", 0, "Whole-Network GNN (R=0)", C_WHOLE, "^", "--"),
        ("ode_32ic", 0, "ODE Integration (32-IC)", C_ODE, "v", "-."),
        ("log_newton_whole_16", 15, "Rnd Log-Newton Whole (16s, R=15)", C_RN_W, "P", "--"),
        ("log_newton_dag_16", 15, "Rnd Log-Newton DAG (16s, R=15)", C_RN_D16, "D", "-"),
        ("ours_full_ens", 0, "Ours (Pure ML, R=0)", C_OURS_R0, "o", "-"),
        ("ours_full_ens", 15, "Ours (Brouwer-Verified, R=15)", C_OURS_R15, "o", "-"),
    ]

    # Row 1 (Panel a): Scaling across pair sizes (Train 6g -> 4+4 -> 5+5 -> 6+6)
    size_grps = [("train", "Train\n(6g)"), ("4p4", "4+4\n(8g)"), ("5p5", "5+5\n(10g)"), ("6p6", "6+6\n(12g)")]
    xs = np.arange(len(size_grps))
    for c_idx, (mk, mtitle) in enumerate(METRICS):
        ax = fig.add_subplot(gs[0, c_idx])
        ax.axvspan(-0.42, 0.42, color="#F3F5F7", zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=1)
        ax.set_axisbelow(True)

        if mk == "count":
            maj_y = [eval_single("ours_full_ens", gk, 0)["majority"] for gk, _ in size_grps]
            ax.plot(xs, maj_y, color=INK2, lw=0.85, ls=":", zorder=2)
            ax.text(2.96, maj_y[-1] - 0.035, "Always-1", fontsize=4.4, color=INK2, style="italic", ha="right",
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88), zorder=5)

        for aid, R, lbl, col, mkr, ls in methods:
            vals, elo, ehi = [], [], []
            for gk, _ in size_grps:
                v, lo, hi = eval_single(aid, gk, R)[mk]
                vals.append(v)
                elo.append(max(0.0, v - lo))
                ehi.append(max(0.0, hi - v))
            lw = 1.45 if aid == "ours_full_ens" else 0.95
            ms = 3.9 if aid == "ours_full_ens" else 3.1
            z = 6 if aid == "ours_full_ens" else 4
            ax.errorbar(xs, vals, yerr=[elo, ehi], color=col, marker=mkr, linestyle=ls,
                        markersize=ms, lw=lw, capsize=1.4, elinewidth=0.55,
                        markeredgecolor="white", markeredgewidth=0.35, zorder=z)

        ax.set_xticks(xs)
        ax.set_xticklabels([gl for _, gl in size_grps], fontsize=5.3)
        ax.set_xlim(-0.48, len(size_grps) - 0.52)
        ax.set_ylim(-0.04, 1.06)
        ax.set_title(mtitle, fontweight="bold", pad=4)
        if c_idx == 0:
            ax.set_ylabel("Pair Size Scaling", fontweight="bold")
            panel_label(ax, "a", x=-0.24, y=1.15)
            ax.annotate("Whole-GNN\ncollapses ≥10g", xy=(2.0, 0.02), xytext=(1.55, 0.14),
                        fontsize=4.4, color=C_WHOLE, fontweight="bold", ha="center",
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
                        arrowprops=dict(arrowstyle="->", color=C_WHOLE, lw=0.65))
        if c_idx == 1:
            ax.annotate("MLP loses\ncoordinates", xy=(2.0, 0.025), xytext=(1.65, 0.17),
                        fontsize=4.5, color=INK2, fontweight="bold", ha="center",
                        arrowprops=dict(arrowstyle="->", color=C_MLP, lw=0.65))

    # Row 2 (Panel b): Grouped summary bars on Unseen Pairs (7-12g) & Multi-SCC DAGs (9-12g)
    sum_grps = [("unseen", "Unseen Pairs\n(7–12g, 4k)"), ("dags", "Multi-SCC DAGs\n(9–12g, 3k)")]
    xb = np.arange(len(sum_grps))
    bw = 0.112
    center = 0.5 * (len(methods) - 1)
    for c_idx, (mk, mtitle) in enumerate(METRICS):
        ax = fig.add_subplot(gs[1, c_idx])
        ax.axvspan(0.54, 1.46, color=SHADE, zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=1)
        ax.set_axisbelow(True)

        if mk == "count":
            for gi, (gk, _) in enumerate(sum_grps):
                mv = eval_single("ours_full_ens", gk, 0)["majority"]
                ax.plot([gi - 0.43, gi + 0.43], [mv, mv], color=INK2, lw=0.85, ls=":", zorder=5)
            mv_u = eval_single("ours_full_ens", "unseen", 0)["majority"]
            ax.text(-0.11, mv_u + 0.028,
                    f"Always-1 ({mv_u:.2f})", fontsize=4.2, color=INK2, style="italic", ha="center",
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.92), zorder=7)

        for mi, (aid, R, _, col, _, _) in enumerate(methods):
            offs = (mi - center) * bw
            vals, elo, ehi = [], [], []
            for gk, _ in sum_grps:
                v, lo, hi = eval_single(aid, gk, R)[mk]
                vals.append(v)
                elo.append(max(0.0, v - lo))
                ehi.append(max(0.0, hi - v))
            hatch = "///" if (aid == "ours_full_ens" and R == 0) else None
            ax.bar(xb + offs, vals, width=bw, color=col, edgecolor="white", lw=0.35, hatch=hatch, zorder=3)
            ax.errorbar(xb + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=INK,
                        elinewidth=0.45, capsize=1.0, capthick=0.45, zorder=4)

        # Significance star: Ours (R=15) vs matched 16-seed Random Log-Newton DAG (R=15)
        star_off = (len(methods) - 1 - center) * bw
        for gi, (gk, _) in enumerate(sum_grps):
            _, dlo, _ = eval_paired("ours_full_ens", 15, "log_newton_dag_16", 15, gk)[mk]
            if dlo > 0.0:
                hi_y = eval_single("ours_full_ens", gk, 15)[mk][2]
                ax.text(gi + star_off, min(hi_y + 0.015, 1.02), "*", ha="center", va="bottom",
                        fontsize=6.2, fontweight="bold", color=C_OURS_R15)

        ax.set_xticks(xb)
        ax.set_xticklabels([gl for _, gl in sum_grps], fontsize=5.3)
        ax.set_xlim(-0.50, len(sum_grps) - 0.50)
        ax.set_ylim(0.0, 1.08)
        if c_idx == 0:
            ax.set_ylabel("Pooled Accuracy", fontweight="bold")
            panel_label(ax, "b", x=-0.24, y=1.15)

    # Row 3 (Panel c): Learn-then-Test Selective Deferral (Ours R=0 vs. Ours R=15)
    gs_bot = gs[2, :].subgridspec(1, 2, wspace=0.28)
    ax_rc = fig.add_subplot(gs_bot[0, 0])
    ax_ltt = fig.add_subplot(gs_bot[0, 1])

    for rk, lbl, col, ls in (
        ("0", "Ours (Pure ML, R=0)", C_OURS_R0, "--"),
        ("15", "Ours (Brouwer-Verified, R=15)", C_OURS_R15, "-"),
    ):
        rc = sel["rc_curves"]["ours_full"][rk]["unseen"]
        au = sel["aurc"]["ours_full"][rk]["unseen"]["aurc"]
        ax_rc.plot(rc["cov"], rc["risk"], color=col, ls=ls, lw=1.45, label=f"{lbl} (AURC {au:.3f})")
        pt = sel["ltt"]["ours_full"][rk]["0.10"]["pool_unseen"]
        ax_rc.scatter([pt["cov"]], [pt["risk"]], color=col, edgecolor="white", s=30, zorder=6)

    ax_rc.axhline(0.10, color=C_SOLV, lw=0.75, ls=":", zorder=2)
    ax_rc.text(0.06, 0.107, "Target risk α = 0.10", fontsize=4.9, color=C_SOLV, fontweight="bold")
    p15 = sel["ltt"]["ours_full"]["15"]["0.10"]["pool_unseen"]
    p0 = sel["ltt"]["ours_full"]["0"]["0.10"]["pool_unseen"]
    ax_rc.annotate(
        f"R=15: {p15['cov']*100:.1f}% cov. (risk {p15['risk']:.3f})\n+{(p15['cov']-p0['cov'])*100:.1f} pp vs. R=0",
        xy=(p15["cov"], p15["risk"]), xytext=(0.56, 0.018), ha="center",
        fontsize=4.7, fontweight="bold", color=C_OURS_R15,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=C_OURS_R15, lw=0.75),
    )
    ax_rc.set_xlim(0.04, 1.01)
    ax_rc.set_ylim(0.0, 0.23)
    ax_rc.set_xlabel("Accepted coverage (fraction solved without fallback)")
    ax_rc.set_ylabel("Empirical count error on accepted")
    ax_rc.set_title("Unseen Pairs (7–12g): Risk–Coverage Curves", fontweight="bold", pad=4)
    ax_rc.grid(color=GRID, lw=0.5)
    ax_rc.legend(loc="upper left", fontsize=4.9)
    panel_label(ax_rc, "c", x=-0.15, y=1.15)

    alphas = ["0.05", "0.10", "0.15", "0.20"]
    xa = np.arange(len(alphas))
    w = 0.30
    for ci, (rk, lbl, col) in enumerate((
        ("0", "Ours (Pure ML, R=0)", C_OURS_R0),
        ("15", "Ours (Brouwer-Verified, R=15)", C_OURS_R15),
    )):
        offs = (ci - 0.5) * w
        vals = [sel["ltt"]["ours_full"][rk][a]["pool_unseen"]["cov"] for a in alphas]
        ax_ltt.bar(xa + offs, vals, width=w, color=col, edgecolor="white", lw=0.4, label=lbl, zorder=3)
        for xi, v in zip(xa, vals):
            ax_ltt.text(xi + offs, v + 0.018, f"{v*100:.0f}%", ha="center", va="bottom",
                        fontsize=4.6, fontweight="bold", color=col)
    ax_ltt.set_xticks(xa)
    ax_ltt.set_xticklabels([f"α = {a}" for a in alphas], fontsize=5.5)
    ax_ltt.set_ylim(0.0, 1.15)
    ax_ltt.set_ylabel("Certified unseen coverage (risk ≤ α)")
    ax_ltt.set_title("Learn-then-Test Certified Coverage (δ = 0.10)", fontweight="bold", pad=4)
    ax_ltt.grid(axis="y", color=GRID, lw=0.5)
    ax_ltt.set_axisbelow(True)
    ax_ltt.legend(loc="upper left", fontsize=4.9)

    leg_h = [Line2D([0], [0], color=INK2, ls=":", lw=0.95, label="Always-1 Prior")] + [
        Line2D([0], [0], color=col, marker=mkr, ls=ls, markersize=4.0, lw=(1.4 if aid == "ours_full_ens" else 1.0),
               markeredgecolor="white", markeredgewidth=0.35, label=lbl)
        for aid, _, lbl, col, mkr, ls in methods
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.52, 0.992), ncol=4, fontsize=5.0)
    fig.text(0.50, 0.008,
             "External baselines vs. Ours (3-seed). Error bars: 95% bootstrap CIs (10,000 resamples). Random Log-Newton uses identical make_seeds, float64 log-Newton (R=15), and exact λ(J). * p < 0.05 vs. Rnd Log-Newton DAG (16s).",
             ha="center", va="bottom", fontsize=4.65, color=INK2)
    save_fig(fig, FIG_DIR / "fig2_compositional_generalization")


# ---------------------------------------------------------------------------
# Figure 3: Large (n=7,8) & Strictly Unseen (n=9*,10*) SCC Scaling + k>=3 Multistable
# ---------------------------------------------------------------------------
def plot_fig3():
    fig = plt.figure(figsize=(FULL, 134.0 * MM))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.12, 1.0], hspace=0.48, wspace=0.25,
                  left=0.068, right=0.985, top=0.885, bottom=0.075)

    methods = [
        ("compositional_mlp", 0, "Compositional MLP", C_MLP, "s", ":"),
        ("ode_32ic", 0, "ODE Integration (32-IC)", C_ODE, "v", "-."),
        ("log_newton_dag_16", 15, "Rnd Log-Newton DAG (16s, R=15)", C_RN_D16, "D", "--"),
        ("log_newton_dag_64", 15, "Rnd Log-Newton DAG (64s, R=15)", C_RN_D64, "^", "--"),
        ("ours_full_ens", 0, "Ours (Pure ML, R=0)", C_OURS_R0, "o", "-"),
        ("ours_full_ens", 15, "Ours (Brouwer-Verified, R=15)", C_OURS_R15, "o", "-"),
    ]

    # Row 1 (Panel a): All cases across SCC 7..10* and composed pairs
    grps = [
        ("scc7", "SCC\n7"), ("scc8", "SCC\n8"), ("scc9", "SCC\n9*"), ("scc10", "SCC\n10*"),
        ("pairs_7_8", "Pairs\n(7,8)"), ("forced_7_8", "3+7 &\n4+8"), ("9p3", "9+3*"),
    ]
    xg = np.arange(len(grps))
    for c_idx, (mk, mtitle) in enumerate(METRICS):
        ax = fig.add_subplot(gs[0, c_idx])
        ax.axvspan(1.52, 3.48, color=SHADE, zorder=0)
        ax.axvspan(5.52, 6.48, color=SHADE, zorder=0)
        ax.axvline(3.5, color=RULE, lw=0.7, ls="--", zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=1)
        ax.set_axisbelow(True)

        for aid, R, _, col, mkr, ls in methods:
            vals, elo, ehi = [], [], []
            for gk, _ in grps:
                v, lo, hi = eval_single(aid, gk, R)[mk]
                vals.append(v)
                elo.append(max(0.0, v - lo))
                ehi.append(max(0.0, hi - v))
            lw = 1.4 if aid == "ours_full_ens" else 0.95
            ms = 3.6 if aid == "ours_full_ens" else 3.0
            z = 6 if aid == "ours_full_ens" else 4
            # Plot single SCCs (0..3) and composed pairs (4..6) as two clean segments
            ax.errorbar(xg[:4], vals[:4], yerr=[elo[:4], ehi[:4]], color=col, marker=mkr, ls=ls,
                        markersize=ms, lw=lw, capsize=1.3, elinewidth=0.5,
                        markeredgecolor="white", markeredgewidth=0.35, zorder=z)
            ax.errorbar(xg[4:], vals[4:], yerr=[elo[4:], ehi[4:]], color=col, marker=mkr, ls=ls,
                        markersize=ms, lw=lw, capsize=1.3, elinewidth=0.5,
                        markeredgecolor="white", markeredgewidth=0.35, zorder=z)

        ax.set_xticks(xg)
        ax.set_xticklabels([gl for _, gl in grps], fontsize=4.95)
        ax.set_xlim(-0.45, len(grps) - 0.55)
        ax.set_ylim(-0.04, 1.07)
        ax.set_title(mtitle, fontweight="bold", pad=4)
        ax.text(2.5, 1.03, "Strictly Unseen\n(0 train graphs)", ha="center", va="top",
                fontsize=4.35, color=INK2, style="italic")
        if c_idx == 0:
            ax.set_ylabel("All Test Cases", fontweight="bold")
            panel_label(ax, "a", x=-0.24, y=1.15)
            ax.text(6.0, 1.03, "Unseen", ha="center", va="top", fontsize=4.35, color=INK2, style="italic")

    # Row 2 (Panel b): Multistable (k >= 3) Subset — learned basin proposals vs. random starts
    k3_grps = [
        ("scc_7_8", "SCC 7–8\n(k≥3)"),
        ("scc_9_10", "SCC 9–10*\n(k≥3)"),
        ("pairs_7_8", "Pairs (7,8)\n(k≥3)"),
        ("9p3", "9+3*\n(k≥3)"),
    ]
    xk = np.arange(len(k3_grps))
    bw = 0.13
    center = 0.5 * (len(methods) - 1)
    for c_idx, (mk, mtitle) in enumerate(METRICS):
        ax = fig.add_subplot(gs[1, c_idx])
        ax.axvspan(0.52, 1.48, color=SHADE, zorder=0)
        ax.axvspan(2.52, 3.48, color=SHADE, zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=1)
        ax.set_axisbelow(True)

        for mi, (aid, R, _, col, _, _) in enumerate(methods):
            offs = (mi - center) * bw
            vals, elo, ehi = [], [], []
            for gk, _ in k3_grps:
                v, lo, hi = eval_single(aid, gk, R, k3_only=True)[mk]
                vals.append(v)
                elo.append(max(0.0, v - lo))
                ehi.append(max(0.0, hi - v))
            hatch = "///" if (aid == "ours_full_ens" and R == 0) else None
            ax.bar(xk + offs, vals, width=bw, color=col, edgecolor="white", lw=0.3, hatch=hatch, zorder=3)
            ax.errorbar(xk + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=INK,
                        elinewidth=0.45, capsize=0.9, capthick=0.45, zorder=4)

        star_off = (len(methods) - 1 - center) * bw
        for gi, (gk, _) in enumerate(k3_grps):
            _, dlo, _ = eval_paired("ours_full_ens", 15, "log_newton_dag_64", 15, gk, k3_only=True)[mk]
            if dlo > 0.0:
                hi_y = eval_single("ours_full_ens", gk, 15, k3_only=True)[mk][2]
                ax.text(gi + star_off, min(hi_y + 0.018, 1.02), "*", ha="center", va="bottom",
                        fontsize=6.0, fontweight="bold", color=C_OURS_R15)

        ax.set_xticks(xk)
        ax.set_xticklabels([gl for _, gl in k3_grps], fontsize=5.0)
        ax.set_xlim(-0.52, len(k3_grps) - 0.48)
        ax.set_ylim(0.0, 1.05)
        if c_idx == 0:
            ax.set_ylabel("Multistable (k ≥ 3)", fontweight="bold")
            panel_label(ax, "b", x=-0.24, y=1.15)
            v_o = eval_single("ours_full_ens", "scc_9_10", 15, k3_only=True)["count"][0]
            v_16 = eval_single("log_newton_dag_16", "scc_9_10", 15, k3_only=True)["count"][0]
            ax.annotate(f"{v_o/max(v_16,1e-4):.0f}× vs 16s\n({v_o:.2f} vs {v_16:.2f})",
                        xy=(1 + star_off, v_o), xytext=(1.10, 0.92), ha="center",
                        fontsize=4.4, fontweight="bold", color=C_OURS_R15,
                        bbox=dict(boxstyle="round,pad=0.14", fc="#E8F7F2", ec=C_OURS_R15, lw=0.4),
                        arrowprops=dict(arrowstyle="->", color=C_OURS_R15, lw=0.65))

    leg_h = [
        Line2D([0], [0], color=col, marker=mkr, ls=ls, markersize=4.0, lw=(1.4 if aid == "ours_full_ens" else 1.0),
               markeredgecolor="white", markeredgewidth=0.35, label=lbl)
        for aid, _, lbl, col, mkr, ls in methods
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.52, 0.992), ncol=3, fontsize=5.2)
    fig.text(0.50, 0.008,
             "Shaded (*): strictly unseen SCC sizes (n = 9, 10; 0 training graphs). Panel (b): multistable subset (k ≥ 3), where learned proposals strongly outperform random starts. * p < 0.05 vs. Rnd Log-Newton DAG (64s).",
             ha="center", va="bottom", fontsize=4.7, color=INK2)
    save_fig(fig, FIG_DIR / "fig3_unseen_scc_scaling")


# ---------------------------------------------------------------------------
# Figure 4: Isolated Method & Component Ablations (ALL Internal Comparisons Here)
# ---------------------------------------------------------------------------
def plot_fig4():
    tim = json.loads((EVAL_FINAL / "metadata/training_timings.json").read_text())
    yld = json.loads((EVAL_FINAL / "metadata/active_yield_stats.json").read_text())
    dec = json.loads((R15_DIR / "decoding_ablation/decoding_ablation_summary.json").read_text())

    fig = plt.figure(figsize=(FULL, 158.0 * MM))
    gs = GridSpec(2, 2, figure=fig, hspace=0.50, wspace=0.28,
                  left=0.068, right=0.985, top=0.94, bottom=0.072)

    # --- Panel (a): Step-by-Step Method Progression (R=0) across 3 regimes ---
    gs_a = gs[0, 0].subgridspec(1, 2, wspace=0.22)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1])
    prog_arms = [
        ("ours_no_count_head_ens", "w/o Count Head", C_NOCNT),
        ("ours_uniform_n6_ens", "Uniform (n≤6)", C_UNIF),
        ("ours_active_ib_n6_ens", "+ Active & IB (n≤6)", C_ACT6),
        ("ours_active_n8_calib_ens", "+ Active n≤8 & Calib", C_ACT8),
        ("ours_full_ens", "Ours Full (+L∞ & Rel-ODE)", C_FULL),
    ]
    a_grps = [("unseen", "Unseen\nPairs"), ("dags", "Multi-SCC\nDAGs"), ("scc_9_10", "SCC\n9–10*")]
    xa = np.arange(len(a_grps))
    bw_a = 0.15
    for ax_sub, mk, sub_t in ((ax_a1, "count", "Count Exact (R = 0)"), (ax_a2, "fp_hd", "Position FP-HD (R = 0)")):
        ax_sub.axvspan(1.52, 2.48, color=SHADE, zorder=0)
        ax_sub.grid(axis="y", color=GRID, lw=0.5, zorder=1)
        ax_sub.set_axisbelow(True)
        for ai, (aid, lbl, col) in enumerate(prog_arms):
            offs = (ai - 2.0) * bw_a
            px, vals, elo, ehi = [], [], [], []
            for gi, (gk, _) in enumerate(a_grps):
                if aid == "ours_no_count_head_ens" and gk == "scc_9_10":
                    continue
                v, lo, hi = eval_single(aid, gk, 0)[mk]
                px.append(gi + offs)
                vals.append(v)
                elo.append(max(0.0, v - lo))
                ehi.append(max(0.0, hi - v))
            ax_sub.bar(px, vals, width=bw_a, color=col, edgecolor="white", lw=0.3,
                       label=(lbl if mk == "count" else None), zorder=3)
            ax_sub.errorbar(px, vals, yerr=[elo, ehi], fmt="none", ecolor=INK,
                            elinewidth=0.4, capsize=0.8, zorder=4)
        ax_sub.set_xticks(xa)
        ax_sub.set_xticklabels([gl for _, gl in a_grps], fontsize=4.8)
        ax_sub.set_xlim(-0.52, 2.52)
        ax_sub.set_ylim(0.42, 1.00)
        ax_sub.set_title(sub_t, fontweight="bold", pad=4)
    ax_a1.set_ylabel("Internal Progression (3-seed)")
    panel_label(ax_a1, "a", x=-0.34, y=1.14)
    leg_a = [Patch(facecolor=col, edgecolor="white", label=lbl) for _, lbl, col in prog_arms]
    ax_a2.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.50, 1.01), ncol=1,
                 fontsize=4.15, handlelength=0.9, handletextpad=0.35, labelspacing=0.22)

    # --- Panel (b): Power-SBAL Active vs. Matched-Budget Uniform Random (3-seed ensembles) ---
    ax_b = fig.add_subplot(gs[0, 1])
    b_rows = [
        ("n≤6: Unseen Pairs", "ours_active_n6_ens", "ours_random_n6_ens", "unseen"),
        ("n≤6: Multi-SCC DAGs", "ours_active_n6_ens", "ours_random_n6_ens", "dags"),
        ("n≤8: Pairs (7,8)", "ours_active_n8_ens", "ours_random_n8_ens", "pairs_7_8"),
        ("n≤8: SCC 9–10*", "ours_active_n8_ens", "ours_random_n8_ens", "scc_9_10"),
        ("0.25×: Unseen Pairs", "from_scratch_active_025x_ens", "from_scratch_random_025x_ens", "unseen"),
        ("0.25×: SCC 9–10*", "from_scratch_active_025x_ens", "from_scratch_random_025x_ens", "scc_9_10"),
    ]
    yb = np.arange(len(b_rows))
    ax_b.axvline(0.0, color=INK2, lw=0.75, ls="--", zorder=1)
    ax_b.axhline(1.5, color=RULE, lw=0.55, ls=":", zorder=1)
    ax_b.axhline(3.5, color=RULE, lw=0.55, ls=":", zorder=1)
    ax_b.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    mk_styles = [
        ("count", "Count", C_ACT6, "o", -0.20),
        ("fp_hd", "PosRec", C_FULL, "s", 0.0),
        ("stab_acc", "Stability", C_ACT8, "^", 0.20),
    ]
    for mk, mlbl, col, mkr, dy in mk_styles:
        ds_v, elo, ehi = [], [], []
        for _, aa, ab, gk in b_rows:
            d, lo, hi = eval_paired(aa, 0, ab, 0, gk)[mk]
            ds_v.append(100.0 * d)
            elo.append(max(0.0, 100.0 * (d - lo)))
            ehi.append(max(0.0, 100.0 * (hi - d)))
        ax_b.errorbar(ds_v, yb + dy, xerr=[elo, ehi], fmt=mkr, color=col, markersize=3.2,
                      lw=0.8, capsize=1.4, markeredgecolor="white", markeredgewidth=0.3, label=mlbl, zorder=4)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in b_rows], fontsize=5.1)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-3.2, 6.8)
    ax_b.set_xlabel("Paired Δ (Power-SBAL Active − Random, pp, R = 0)")
    ax_b.set_title("Active Sampling (Power-SBAL) vs. Matched Random", fontweight="bold", pad=4)
    ax_b.legend(loc="upper left", fontsize=4.75, handlelength=1.0)
    k3_n6 = yld["n6_active_400k"]["by_n"]["6"]["frac_k_ge_3"] / yld["n6_random_400k"]["by_n"]["6"]["frac_k_ge_3"]
    k3_n8 = yld["n8_active_matched"]["by_n"]["8"]["frac_k_ge_3"] / yld["n8_random_matched"]["by_n"]["8"]["frac_k_ge_3"]
    k3_fs = yld["from_scratch_active_025x"]["by_n"]["8"]["frac_k_ge_3"] / yld["from_scratch_random_025x"]["by_n"]["8"]["frac_k_ge_3"]
    ax_b.text(0.98, 0.97, f"k≥3 yield: {k3_n6:.1f}× (n=6), {k3_n8:.1f}× (n=8), {k3_fs:.1f}× (0.25×)",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=4.4,
              color=C_FULL, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.18", fc="#E8F7F2", ec=C_FULL, lw=0.4))
    panel_label(ax_b, "b", x=-0.22, y=1.14)

    # --- Panel (c): InfoBatch Dynamic Pruning Compute Savings vs. Lossless Accuracy (3-seed ensembles) ---
    gs_c = gs[1, 0].subgridspec(1, 2, width_ratios=[0.96, 1.12], wspace=0.28)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])

    st_a6, t_a6 = timing_stats(tim, [f"ours_active_n6_seed{s}" for s in (0, 1, 2)])
    st_ib6, t_ib6 = timing_stats(tim, [f"ours_active_ib_n6_seed{s}" for s in (0, 1, 2)])
    st_a8, t_a8 = timing_stats(tim, [f"ours_active_n8_seed{s}" for s in (0, 1, 2)])
    st_ib8, t_ib8 = timing_stats(tim, [f"ours_active_ib_n8_seed{s}" for s in (0, 1, 2)])
    regimes = [
        ("FT\n(n≤6, 3s)", st_ib6 / st_a6, t_ib6 / t_a6),
        ("FT\n(n≤8, 3s)", st_ib8 / st_a8, t_ib8 / t_a8),
    ]
    xr = np.arange(len(regimes))
    ax_c1.axhline(100.0, color=C_WHOLE, lw=0.75, ls="--", zorder=1)
    s_pct = [100.0 * r[1] for r in regimes]
    t_pct = [100.0 * r[2] for r in regimes]
    ax_c1.bar(xr - 0.19, s_pct, width=0.35, color=C_FULL, edgecolor="white", lw=0.35, label="Steps", zorder=3)
    ax_c1.bar(xr + 0.19, t_pct, width=0.35, color=C_UNIF, edgecolor="white", lw=0.35, label="GPU Time", zorder=3)
    for i, sv in enumerate(s_pct):
        ax_c1.text(i - 0.19, sv + 2.0, f"−{100-sv:.0f}%", ha="center", va="bottom",
                   fontsize=4.6, fontweight="bold", color=C_FULL)
    ax_c1.set_xticks(xr)
    ax_c1.set_xticklabels([r[0] for r in regimes], fontsize=4.8)
    ax_c1.set_ylim(0, 128)
    ax_c1.set_ylabel("% of Standard Sampler")
    ax_c1.set_title("InfoBatch Compute Savings", fontweight="bold", pad=4)
    ax_c1.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_c1.set_axisbelow(True)
    ax_c1.legend(loc="upper center", ncol=2, fontsize=4.5, handlelength=0.9, columnspacing=0.6)
    panel_label(ax_c1, "c", x=-0.34, y=1.14)

    c2_rows = [
        ("n≤6:\nUnseen", "ours_active_ib_n6_ens", "ours_active_n6_ens", "unseen"),
        ("n≤6:\nDAGs", "ours_active_ib_n6_ens", "ours_active_n6_ens", "dags"),
        ("n≤8:\nPairs 7–8", "ours_active_ib_n8_ens", "ours_active_n8_ens", "pairs_7_8"),
        ("n≤8:\nSCC 9–10*", "ours_active_ib_n8_ens", "ours_active_n8_ens", "scc_9_10"),
    ]
    yc2 = np.arange(len(c2_rows))
    ax_c2.axvline(0.0, color=INK2, lw=0.75, ls="--", zorder=1)
    ax_c2.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    for mk, _, col, mkr, dy in mk_styles:
        ds_v, elo, ehi = [], [], []
        for _, aa, ab, gk in c2_rows:
            d, lo, hi = eval_paired(aa, 0, ab, 0, gk)[mk]
            ds_v.append(100.0 * d)
            elo.append(max(0.0, 100.0 * (d - lo)))
            ehi.append(max(0.0, 100.0 * (hi - d)))
        ax_c2.errorbar(ds_v, yc2 + dy, xerr=[elo, ehi], fmt=mkr, color=col, markersize=2.9,
                       lw=0.75, capsize=1.2, markeredgecolor="white", markeredgewidth=0.3, zorder=4)
    ax_c2.set_yticks(yc2)
    ax_c2.set_yticklabels([r[0] for r in c2_rows], fontsize=4.7)
    ax_c2.invert_yaxis()
    ax_c2.set_xlim(-3.2, 2.8)
    ax_c2.set_xlabel("Δ Acc (pp, same data)")
    ax_c2.set_title("Lossless Pruning (R = 0)", fontweight="bold", pad=4)

    # --- Panel (d): Physics Loss (+L_inf & Rel-ODE) & Zero-Retraining Brouwer Decoding ---
    gs_d = gs[1, 1].subgridspec(1, 2, width_ratios=[1.0, 1.22], wspace=0.28)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])

    d1_grps = [("6p6", "6+6"), ("unseen", "Unseen"), ("pairs_7_8", "Pairs 7–8"), ("scc_9_10", "SCC 9–10*"), ("9p3", "9+3*")]
    yd1 = np.arange(len(d1_grps))
    ax_d1.axvline(0.0, color=INK2, lw=0.75, ls="--", zorder=1)
    ax_d1.axhspan(2.55, 4.45, color=SHADE, zorder=0)
    ax_d1.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    for mk, mlbl, col, mkr, dy in (("fp_hd", "PosRec", C_FULL, "s", -0.18), ("stab_acc", "Stab", C_ACT8, "^", 0.18)):
        ds_v, elo, ehi = [], [], []
        for gk, _ in d1_grps:
            d, lo, hi = eval_paired("ours_full_ens", 0, "ours_active_n8_calib_ens", 0, gk)[mk]
            ds_v.append(100.0 * d)
            elo.append(max(0.0, 100.0 * (d - lo)))
            ehi.append(max(0.0, 100.0 * (hi - d)))
        ax_d1.errorbar(ds_v, yd1 + dy, xerr=[elo, ehi], fmt=mkr, color=col, markersize=3.0,
                       lw=0.8, capsize=1.2, markeredgecolor="white", markeredgewidth=0.3, label=mlbl, zorder=4)
    ax_d1.set_yticks(yd1)
    ax_d1.set_yticklabels([gl for _, gl in d1_grps], fontsize=4.8)
    ax_d1.invert_yaxis()
    ax_d1.set_xlim(-2.5, 9.5)
    ax_d1.set_xlabel("Δ vs Mean Loss (pp)")
    ax_d1.set_title("+L∞ & Rel-ODE (R=0)", fontweight="bold", pad=4)
    ax_d1.legend(loc="lower left", fontsize=4.5, handlelength=0.9)
    panel_label(ax_d1, "d", x=-0.38, y=1.14)

    # Zero-retraining 5-rung decoding ladder (identical Ours Full 3-seed weights)
    dec_stages = [
        ("pure_ml_r0", "Pure ML (R=0)", C_OURS_R0),
        ("update_x_r15", "Linear Newton", C_MLP),
        ("log_newton_exact_stab_r15", "Log-Newt+λ(J)", C_RAND),
        ("log_newton_keep_converged_r15", "All Conv (no idx)", C_ACT8),
        ("brouwer_verified_r15", "+Brouwer (Ours)", C_OURS_R15),
    ]
    dec_sets = [("test_6p6", "6+6\nPosRec"), ("test_scc10", "SCC 10*\nPosRec"), ("racipe_shin", "RACIPE\nShin Rec")]
    xd2 = np.arange(len(dec_sets))
    bw_d = 0.155
    ax_d2.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_d2.set_axisbelow(True)
    for si, (dk, dlbl, col) in enumerate(dec_stages):
        offs = (si - 2.0) * bw_d
        vals = [dec[sk][dk]["fp_hd"] for sk, _ in dec_sets]
        ax_d2.bar(xd2 + offs, vals, width=bw_d, color=col, edgecolor="white", lw=0.3, label=dlbl, zorder=3)
    ax_d2.set_xticks(xd2)
    ax_d2.set_xticklabels([lb for _, lb in dec_sets], fontsize=4.65)
    ax_d2.set_ylim(0.35, 1.09)
    ax_d2.set_ylabel("Position Recall")
    ax_d2.set_title("Zero-Retrain Decoding (R=15)", fontweight="bold", pad=4)
    ax_d2.legend(loc="upper center", ncol=2, fontsize=3.75, handlelength=0.8, columnspacing=0.4)

    fig.text(0.50, 0.008,
             "All internal method progressions & component ablations compare 3-seed ensembles with 95% paired bootstrap CIs (10,000 resamples). Panel (d-right): 5-rung zero-retraining decoding ladder on identical Ours (Full, 3-seed) weights.",
             ha="center", va="bottom", fontsize=4.65, color=INK2)
    save_fig(fig, FIG_DIR / "fig4_method_ablations")


# ---------------------------------------------------------------------------
# Figure 5: Zero-Shot Biological Transfer [External Baselines vs. Ours]
# ---------------------------------------------------------------------------
def plot_fig5():
    with open(EVAL_FINAL / "bio_ops/real_grn/ours_full_r0/summary.csv", newline="") as fh:
        rrows = list(csv.DictReader(fh))
    real_grps = [
        ("All 84\nGRNs", [r["name"] for r in rrows]),
        ("SCC 2–6\n(57)", [r["name"] for r in rrows if 2 <= int(r["max_scc"]) <= 6]),
        ("SCC 7–10\n(27)", [r["name"] for r in rrows if 7 <= int(r["max_scc"]) <= 10]),
        ("SCC 9–10*\n(15)", [r["name"] for r in rrows if int(r["max_scc"]) in (9, 10)]),
    ]
    methods = [
        ("compositional_mlp", 0, "Compositional MLP", C_MLP),
        ("ode_32ic", 0, "ODE Integration (32-IC)", C_ODE),
        ("log_newton_dag_16", 15, "Rnd Log-Newton DAG (16s, R=15)", C_RN_D16),
        ("log_newton_dag_64", 15, "Rnd Log-Newton DAG (64s, R=15)", C_RN_D64),
        ("ours_full", 0, "Ours (Pure ML, R=0)", C_OURS_R0),
        ("ours_full", 15, "Ours (Brouwer-Verified, R=15)", C_OURS_R15),
    ]

    fig = plt.figure(figsize=(FULL, 152.0 * MM))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.05, 1.05],
                  hspace=0.48, wspace=0.25,
                  left=0.068, right=0.985, top=0.895, bottom=0.068)

    xr = np.arange(len(real_grps))
    bw = 0.13
    center = 0.5 * (len(methods) - 1)
    for c_idx, (mk, mtitle) in enumerate(METRICS):
        ax = fig.add_subplot(gs[0, c_idx])
        ax.axvspan(2.52, 3.48, color=SHADE, zorder=0)
        ax.axvline(0.5, color=RULE, lw=0.6, ls=":", zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=1)
        ax.set_axisbelow(True)

        for mi, (atag, R, _, col) in enumerate(methods):
            offs = (mi - center) * bw
            vals, elo, ehi = [], [], []
            for _, nms in real_grps:
                b = boot_real(load_real_arrays(atag, R, nms))[mk]
                vals.append(b[0])
                elo.append(max(0.0, b[0] - b[1]))
                ehi.append(max(0.0, b[2] - b[0]))
            hatch = "///" if (atag == "ours_full" and R == 0) else None
            ax.bar(xr + offs, vals, width=bw, color=col, edgecolor="white", lw=0.3, hatch=hatch, zorder=3)
            ax.errorbar(xr + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=INK,
                        elinewidth=0.45, capsize=0.9, capthick=0.45, zorder=4)

        star_off = (len(methods) - 1 - center) * bw
        for gi, (_, nms) in enumerate(real_grps):
            da = load_real_arrays("ours_full", 15, nms)
            db = load_real_arrays("log_newton_dag_64", 15, nms)
            if boot_real(da, db)[mk][1] > 0.0:
                hi_y = boot_real(da)[mk][2]
                ax.text(gi + star_off, min(hi_y + 0.015, 1.02), "*", ha="center", va="bottom",
                        fontsize=6.0, fontweight="bold", color=C_OURS_R15)

        ax.set_xticks(xr)
        ax.set_xticklabels([gl for gl, _ in real_grps], fontsize=5.0)
        ax.set_xlim(-0.52, len(real_grps) - 0.48)
        ax.set_ylim(0.0, 1.12)
        ax.set_title(mtitle, fontweight="bold", pad=4)
        if c_idx == 0:
            ax.set_ylabel("84 Real GRNs (4,200 draws)", fontweight="bold")
            panel_label(ax, "a", x=-0.24, y=1.14)
        if c_idx == 1:
            gap_r15 = json.loads((R15_DIR / "bio_ops/gap_gene/ours_full_r15.json").read_text())["models"]
            gb_cnt = gap_r15["B"]["summary"]["count_exact"]
            ga_cnt = gap_r15["A"]["summary"]["count_exact"]
            ga_hd = gap_r15["A"]["summary"]["fp_hd"]
            ax.text(2.45, 1.07, f"Gap-Gene B: {gb_cnt:.3f} exact\nModel A: {ga_cnt:.2f} cnt / {ga_hd:.2f} pos",
                    ha="center", va="top", fontsize=4.35, color=C_OURS_R15, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.16", fc="#E8F7F2", ec=C_OURS_R15, lw=0.4))
        if c_idx == 2:
            ax.text(3.0, 1.08, "Unseen\n(0 train)", ha="center", va="top",
                    fontsize=4.35, color=INK2, style="italic")

    # Panel (b): 4,000 Certified RACIPE Cell-Fate Circuits
    rac_specs = [
        ("all", ["krumsiek2011"], "Krumsiek\nAll (2k)"),
        ("all", ["shin2025"], "Shin\nAll (2k)"),
        ("matched", ["krumsiek2011"], "Krumsiek\nMatch"),
        ("matched", ["shin2025"], "Shin\nMatch"),
    ]
    rac_metrics = [
        ("count", "Count Exact"),
        ("recall", "Total Fixed-Point Recall"),
        ("stable_recall", "Stable Attractor Recall (StabRec)"),
    ]
    xrc = np.arange(len(rac_specs))
    for c_idx, (mk, mtitle) in enumerate(rac_metrics):
        ax = fig.add_subplot(gs[1, c_idx])
        ax.axvspan(1.52, 3.48, color=SHADE, zorder=0)
        ax.axvline(1.5, color=RULE, lw=0.65, ls="--", zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=1)
        ax.set_axisbelow(True)

        for mi, (atag, R, _, col) in enumerate(methods):
            offs = (mi - center) * bw
            vals, elo, ehi = [], [], []
            for sub, nets, _ in rac_specs:
                st = boot_racipe(load_racipe_arrays(atag, sub, R, nets))[mk]
                vals.append(st["val"])
                elo.append(max(0.0, st["val"] - st["lo"]))
                ehi.append(max(0.0, st["hi"] - st["val"]))
            hatch = "///" if (atag == "ours_full" and R == 0) else None
            ax.bar(xrc + offs, vals, width=bw, color=col, edgecolor="white", lw=0.3, hatch=hatch, zorder=3)
            ax.errorbar(xrc + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=INK,
                        elinewidth=0.45, capsize=0.9, capthick=0.45, zorder=4)

        star_off = (len(methods) - 1 - center) * bw
        for gi, (sub, nets, _) in enumerate(rac_specs):
            da = load_racipe_arrays("ours_full", sub, 15, nets)
            db = load_racipe_arrays("log_newton_dag_64", sub, 15, nets)
            st = boot_racipe(da, db)[mk]
            if st["ci_lo"] > 0.0:
                ax.text(gi + star_off, min(st["hi"] + 0.015, 1.03), "*", ha="center", va="bottom",
                        fontsize=6.0, fontweight="bold", color=C_OURS_R15)

        ax.set_xticks(xrc)
        ax.set_xticklabels([sp[2] for sp in rac_specs], fontsize=5.0)
        ax.set_xlim(-0.52, len(rac_specs) - 0.48)
        ax.set_ylim(0.0, 1.16)
        ax.set_title(mtitle, fontweight="bold", pad=4)
        if c_idx == 0:
            ax.set_ylabel("RACIPE Circuits (4,000 models)", fontweight="bold")
            panel_label(ax, "b", x=-0.24, y=1.14)
        if c_idx == 2:
            ax.text(2.5, 1.13, "Phenotype-Matched", ha="center", va="top",
                    fontsize=4.35, color=INK2, style="italic")

    handles = [
        Patch(facecolor=col, edgecolor="white", hatch=("///" if (aid == "ours_full" and R == 0) else None), label=lbl)
        for aid, R, lbl, col in methods
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.992), ncol=3, fontsize=5.1)
    fig.text(0.50, 0.008,
             "Zero biological training data. ODE 32-IC finds stable attractors (high StabRec) but misses unstable saddles (low Count & Total Recall). * p < 0.05 for Ours (R=15) vs. Rnd Log-Newton DAG (64s).",
             ha="center", va="bottom", fontsize=4.7, color=INK2)
    save_fig(fig, FIG_DIR / "fig5_biological_transfer")


# ---------------------------------------------------------------------------
# SI Figure S1: Full 3-Seed 0.25x From-Scratch Ensemble Data Efficiency
# ---------------------------------------------------------------------------
def timing_stats(tim, keys):
    steps = float(np.mean([tim[k]["total_steps"] for k in keys]))
    walls = [tim[k].get("elapsed_s") for k in keys]
    wall = None if any(w is None for w in walls) else float(np.mean(walls))
    return steps, wall


def load_from_scratch_budget():
    g_sp = np.load(REPO / "work/full/corpusA/cache/g_split.npy")
    s_g = np.load(REPO / "work/full/corpusA/cache/s_graph.npy")
    n_a = int((g_sp[s_g] == 1).sum())
    yld = json.loads((EVAL_FINAL / "metadata/active_yield_stats.json").read_text())
    tim = json.loads((EVAL_FINAL / "metadata/training_timings.json").read_text())
    unif_steps = [tim[f"ours_uniform_n6_seed{s}"]["total_steps"] for s in (0, 1, 2)]
    fs_steps = [tim[f"from_scratch_active_025x_seed{s}"]["total_steps"] for s in (0, 1, 2)]
    fs_wall = [tim[f"from_scratch_active_025x_seed{s}"]["elapsed_s"] for s in (0, 1, 2)]
    rnd_steps = [tim[f"from_scratch_random_025x_seed{s}"]["total_steps"] for s in (0, 1, 2)]
    rnd_wall = [tim[f"from_scratch_random_025x_seed{s}"]["elapsed_s"] for s in (0, 1, 2)]
    ft_steps = [tim[f"unified_seed{s}"]["total_steps"] for s in (0, 1, 2)]
    ft_wall = [tim[f"unified_seed{s}"]["elapsed_s"] for s in (0, 1, 2)]
    return {
        "n_a": n_a,
        "n_act": yld["from_scratch_active_025x"]["n_train"],
        "n_rnd": yld["from_scratch_random_025x"]["n_train"],
        "n_ft": n_a + yld["n8_active_round1"]["n_train"] + yld["n8_active_round2"]["n_train"],
        "act_meta": yld["from_scratch_active_025x"],
        "rnd_meta": yld["from_scratch_random_025x"],
        "unif_steps_mean": float(np.mean(unif_steps)),
        "act_steps_all": fs_steps,
        "act_steps_mean": float(np.mean(fs_steps)),
        "act_train_s_all": fs_wall,
        "act_train_s_mean": float(np.mean(fs_wall)),
        "rnd_steps_all": rnd_steps,
        "rnd_steps_mean": float(np.mean(rnd_steps)),
        "rnd_train_s_all": rnd_wall,
        "rnd_train_s_mean": float(np.mean(rnd_wall)),
        "scorer_steps": tim["from_scratch_scorer_round0"]["total_steps"] + tim["from_scratch_scorer_round1"]["total_steps"],
        "ft_steps_mean": float(np.mean(ft_steps)),
        "ft_total_steps_mean": float(np.mean(unif_steps) + np.mean(ft_steps)),
        "ft_train_s_mean": float(np.mean(ft_wall)),
    }


def _fs_sig(p_u, p_r, mk):
    su = p_u[mk]["ci_lo"] > 0.0
    sr = (p_r is not None) and (p_r[mk]["ci_lo"] > 0.0)
    if su and sr:
        return "*†"
    if su:
        return "*"
    if sr:
        return "†"
    return ""


def plot_figS1():
    rep = json.loads((R15_DIR / "from_scratch_3seed_bootstrap.json").read_text())
    bud = load_from_scratch_budget()

    fig = plt.figure(figsize=(FULL, 212.0 * MM))
    gs = GridSpec(4, 3, figure=fig, height_ratios=[0.90, 1.15, 1.15, 1.05],
                  hspace=0.47, wspace=0.28, left=0.068, right=0.985, top=0.92, bottom=0.055)

    # Row 1: Budget & Yield
    ax_a1, ax_a2, ax_a3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    y_lbls = ["Ours (Uniform\n1.0×, n≤6, 3s)", "From-Scratch\n0.25× Random+IB\n(3-seed ens)", "From-Scratch\n0.25× Active+IB\n(3-seed ens)"]
    yp = np.arange(3)
    cols = [C_UNIF, C_RAND, C_FS]

    sys_v = [bud["n_a"] / 1e6, bud["n_rnd"] / 1e6, bud["n_act"] / 1e6]
    ax_a1.barh(yp, sys_v, height=0.56, color=cols, edgecolor="white", lw=0.4)
    ax_a1.set_yticks(yp)
    ax_a1.set_yticklabels(y_lbls, fontsize=4.9)
    ax_a1.invert_yaxis()
    ax_a1.set_xlim(0, 3.15)
    ax_a1.set_xlabel("Solved training systems (×10⁶)")
    ax_a1.set_title("Training Data Budget", fontweight="bold", pad=4)
    ax_a1.grid(axis="x", color=GRID, lw=0.5)
    ax_a1.set_axisbelow(True)
    for i, v in enumerate(sys_v):
        extra = f" ({bud['n_a']/bud['n_act']:.1f}× less)" if i == 2 else ""
        ax_a1.text(v + 0.05, i, f"{v:.2f}M{extra}", va="center", ha="left",
                   fontsize=5.0, fontweight=("bold" if i == 2 else "normal"),
                   color=(C_FS if i == 2 else INK))
    panel_label(ax_a1, "a", x=-0.32, y=1.18)

    st_v = [bud["unif_steps_mean"] / 1e3, bud["rnd_steps_mean"] / 1e3, bud["act_steps_mean"] / 1e3]
    sc_k = bud["scorer_steps"] / 1e3
    ax_a2.barh(yp, st_v, height=0.56, color=cols, edgecolor="white", lw=0.4)
    ax_a2.barh([2], [sc_k], left=[st_v[2]], height=0.56, color="#A8DDB5", edgecolor=C_FS, lw=0.5, hatch="////")
    ax_a2.set_yticks(yp)
    ax_a2.set_yticklabels(["", "", ""])
    ax_a2.invert_yaxis()
    ax_a2.set_xlim(0, max(238.0, (st_v[2] + sc_k) * 1.9))
    ax_a2.set_xlabel("Optimizer steps / seed (×10³)")
    ax_a2.set_title("Compute Budget (Seeds 0–2)", fontweight="bold", pad=4)
    ax_a2.grid(axis="x", color=GRID, lw=0.5)
    ax_a2.set_axisbelow(True)
    notes = [
        f"{st_v[0]:.0f}k/seed (Standard)",
        f"{st_v[1]:.1f}k/seed ({bud['rnd_train_s_mean']/60:.0f}m)",
        f"{st_v[2]:.1f}k/seed (+{sc_k:.0f}k sc.)\nmean {bud['act_train_s_mean']/60:.0f}m",
    ]
    for i, nt in enumerate(notes):
        xt = (st_v[i] + sc_k + 4.0) if i == 2 else (st_v[i] + 4.0)
        ax_a2.text(xt, i, nt, va="center", ha="left", fontsize=4.75,
                   fontweight=("bold" if i == 2 else "normal"), color=(C_FS if i == 2 else INK))

    ns = [2, 3, 4, 5, 6, 7, 8]
    xn = np.arange(len(ns))
    rk3 = [100.0 * bud["rnd_meta"]["by_n"][str(n)]["frac_k_ge_3"] for n in ns]
    ak3 = [100.0 * bud["act_meta"]["by_n"][str(n)]["frac_k_ge_3"] for n in ns]
    ax_a3.bar(xn - 0.18, rk3, width=0.36, color=C_RAND, edgecolor="white", lw=0.4)
    ax_a3.bar(xn + 0.18, ak3, width=0.36, color=C_FS, edgecolor="white", lw=0.4)
    ax_a3.set_xticks(xn)
    ax_a3.set_xticklabels([f"n={n}" for n in ns], fontsize=5.2)
    ax_a3.set_ylim(0, 58)
    ax_a3.set_ylabel("Multistable share, k ≥ 3 (%)")
    ax_a3.set_title("From-Scratch Active Yield (n = 2–8)", fontweight="bold", pad=4)
    ax_a3.grid(axis="y", color=GRID, lw=0.5)
    ax_a3.set_axisbelow(True)
    for i, (rv, av) in enumerate(zip(rk3, ak3)):
        ax_a3.text(i + 0.18, av + 1.0, f"{av/rv:.1f}×", ha="center", va="bottom",
                   fontsize=4.7, fontweight="bold", color=C_FS)

    # Rows 2 & 3: Synthetic Generalization (R=0, R=15) — Full 3-Seed 0.25x Ensembles
    s_grps = [("train", "Train\n(6g)"), ("6p6", "6+6\n(12g)"), ("unseen", "Unseen\nPairs"),
              ("dags", "Multi-SCC\nDAGs"), ("pairs_7_8", "Pairs\n(n=7,8)"), ("scc_9_10", "SCC\n9–10*")]
    bar_arms = [
        ("ours_uniform_n6_ens", C_UNIF),
        ("from_scratch_random_025x_ens", C_RAND),
        ("from_scratch_active_025x_ens", C_FS),
    ]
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
                ax.errorbar(xg + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=INK, elinewidth=0.5, capsize=1.1, zorder=4)
            ref_v = [rep["synthetic"][rk][gk]["ours_full_ens"][mk]["val"] for gk, _ in s_grps]
            ax.plot(xg + bw, ref_v, ls="none", marker="D", markersize=2.7,
                    markerfacecolor="white", markeredgecolor=C_ACT8, markeredgewidth=0.85, zorder=5)
            for gi, (gk, _) in enumerate(s_grps):
                sg = _fs_sig(rep["paired_synthetic"][rk][gk]["ens025_vs_uniform1x_ens"],
                             rep["paired_synthetic"][rk][gk]["ens025_vs_random025_ens"], mk)
                if sg:
                    ty = max(rep["synthetic"][rk][gk]["from_scratch_active_025x_ens"][mk]["hi"], ref_v[gi])
                    ax.text(gi + bw, min(ty + 0.018, 1.02), sg, ha="center", va="bottom",
                            fontsize=5.0, fontweight="bold", color=C_FS)
            ax.set_xticks(xg)
            ax.set_xticklabels([gl for _, gl in s_grps], fontsize=5.0)
            ax.set_xlim(-0.55, len(s_grps) - 0.45)
            ax.set_ylim(0.38 if R == 0 else 0.65, 1.08)
            if r_idx == 0:
                ax.set_title(mtitle, fontweight="bold", pad=4)
            if c_idx == 0:
                ax.set_ylabel("R = 0 (Pure ML)" if R == 0 else "R = 15 (Brouwer-Verified)", fontweight="bold")
            if r_idx == 0 and c_idx == 0:
                panel_label(ax, "b", x=-0.22, y=1.15)
            if r_idx == 0 and c_idx == 2:
                ax.text(len(s_grps) - 1, 1.02, "Unseen\n0 train", ha="center", va="top",
                        fontsize=4.5, color=INK2, style="italic")

    # Row 4: Zero-Shot Biological Transfer (R=0 bars + R=15 open circles)
    bio_p = [
        ("real_grn", "real_scc_2_6", "84 Real GRNs: SCC 2–6 (57)",
         [("count", "Count\nExact"), ("fp_hd", "Position\nRecall"), ("stab_acc", "Stability\nAcc")], False),
        ("real_grn", "real_scc_7_10", "84 Real GRNs: SCC 7–10 (27)",
         [("count", "Count\nExact"), ("fp_hd", "Position\nRecall"), ("stab_acc", "Stability\nAcc")], True),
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
            ax.errorbar(xm + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=INK, elinewidth=0.5, capsize=1.1, zorder=4)
            v15 = [rep[src]["15"][gkey][aid][mk]["val"] for mk, _ in mlist]
            ax.scatter(xm + offs, v15, marker="o", s=11, facecolor="white", edgecolor=col, linewidth=0.8, zorder=5)
        ref_v = [rep[src]["0"][gkey]["ours_full_ens"][mk]["val"] for mk, _ in mlist]
        ax.plot(xm + 0.24, ref_v, ls="none", marker="D", markersize=2.8,
                markerfacecolor="white", markeredgecolor=C_ACT8, markeredgewidth=0.9, zorder=6)
        for mi, (mk, _) in enumerate(mlist):
            sg = _fs_sig(rep["paired_" + src]["0"][gkey]["ens025_vs_uniform1x_ens"],
                         rep["paired_" + src]["0"][gkey]["ens025_vs_random025_ens"], mk)
            ty = max(rep[src]["15"][gkey]["from_scratch_active_025x_ens"][mk]["val"],
                     rep[src]["0"][gkey]["from_scratch_active_025x_ens"][mk]["hi"], ref_v[mi])
            if sg:
                ax.text(mi + 0.24, min(ty + 0.02, 1.03), sg, ha="center", va="bottom",
                        fontsize=5.2, fontweight="bold", color=C_FS)
        ax.set_xticks(xm)
        ax.set_xticklabels([ml for _, ml in mlist], fontsize=5.3)
        ax.set_xlim(-0.52, len(mlist) - 0.48)
        ax.set_ylim(0.15, 1.12)
        ax.set_title(title, fontweight="bold", pad=4)
        if ci == 0:
            ax.set_ylabel("Zero-Shot (R=0 / R=15)", fontweight="bold")
            panel_label(ax, "c", x=-0.22, y=1.16)

    handles = [
        Patch(facecolor=C_UNIF, edgecolor="white", label="Ours (Uniform 1.0× Data, n≤6, 3-seed)"),
        Patch(facecolor=C_RAND, edgecolor="white", label="From-Scratch 0.25× Random+IB (n≤8, 3-seed)"),
        Patch(facecolor=C_FS, edgecolor="white", label="Ours (From-Scratch 0.25× Active+IB, 3-seed)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor=C_ACT8, markeredgewidth=0.9, markersize=3.8, label="Ours (Full, 1.18×, 3-seed Ref.)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=INK2, markeredgewidth=0.85, markersize=3.6, label="Open circle (panel c): R = 15"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.992), ncol=3, fontsize=5.0)
    fig.text(0.50, 0.008,
             f"3-seed 0.25× From-Scratch ensemble (seeds 0–2; {bud['n_act']:,} systems, {bud['act_steps_mean']/1e3:.1f}k steps/seed + {sc_k:.0f}k scorer steps). * p < 0.05 vs. Uniform 1.0× (3-seed); † p < 0.05 vs. 0.25× Random+IB (3-seed).",
             ha="center", va="bottom", fontsize=4.75, color=INK2)
    save_fig(fig, FIG_DIR / "figS1_from_scratch_efficiency")


# ---------------------------------------------------------------------------
# SI Figure S2: Complete Internal Progression Ladder (Synthetic + Biological)
# ---------------------------------------------------------------------------
def plot_figS2():
    with open(EVAL_FINAL / "bio_ops/real_grn/ours_full_r0/summary.csv", newline="") as fh:
        rrows = list(csv.DictReader(fh))
    real_grps = [
        ("All 84", [r["name"] for r in rrows]),
        ("GRN 2–6", [r["name"] for r in rrows if 2 <= int(r["max_scc"]) <= 6]),
        ("GRN 7–10", [r["name"] for r in rrows if 7 <= int(r["max_scc"]) <= 10]),
        ("GRN 9–10*", [r["name"] for r in rrows if int(r["max_scc"]) in (9, 10)]),
    ]
    rac_grps = [
        ("RACIPE 4k", "all", ["krumsiek2011", "shin2025"]),
        ("Krum. M", "matched", ["krumsiek2011"]),
        ("Shin M", "matched", ["shin2025"]),
    ]

    fig = plt.figure(figsize=(FULL, 134.0 * MM))
    gs = GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.25,
                  left=0.068, right=0.985, top=0.875, bottom=0.075)

    synth_arms = [
        ("ours_uniform_n6_ens", "Ours (Uniform, n≤6)", C_UNIF),
        ("ours_active_ib_n6_ens", "Ours (+ Active & IB, n≤6)", C_ACT6),
        ("ours_active_n8_calib_ens", "Ours (+ Active n≤8 & Calib)", C_ACT8),
        ("ours_full_ens", "Ours (Full: + L∞ & Rel-ODE)", C_FULL),
        ("from_scratch_active_025x_ens", "Ours (From-Scratch 0.25×, 3-seed)", C_FS),
    ]
    s_grps = [("train", "Train"), ("6p6", "6+6"), ("unseen", "Unseen\nPairs"),
              ("dags", "DAGs"), ("pairs_7_8", "Pairs\n(7,8)"), ("scc_9_10", "SCC\n9–10*")]
    xg = np.arange(len(s_grps))
    bw = 0.155
    for c_idx, (mk, mtitle) in enumerate(METRICS):
        ax = fig.add_subplot(gs[0, c_idx])
        ax.axvspan(4.52, 5.48, color=SHADE, zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=1)
        ax.set_axisbelow(True)
        for ai, (aid, _, col) in enumerate(synth_arms):
            offs = (ai - 2.0) * bw
            vals = [eval_single(aid, gk, 0)[mk][0] for gk, _ in s_grps]
            elo = [max(0.0, eval_single(aid, gk, 0)[mk][0] - eval_single(aid, gk, 0)[mk][1]) for gk, _ in s_grps]
            ehi = [max(0.0, eval_single(aid, gk, 0)[mk][2] - eval_single(aid, gk, 0)[mk][0]) for gk, _ in s_grps]
            ax.bar(xg + offs, vals, width=bw, color=col, edgecolor="white", lw=0.25, zorder=3)
            ax.errorbar(xg + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=INK, elinewidth=0.4, capsize=0.7, zorder=4)
            if aid in ARM_PATHS_R15:
                v15 = [eval_single(aid, gk, 15)[mk][0] for gk, _ in s_grps]
                ax.scatter(xg + offs, v15, marker="D", s=9, facecolor="white", edgecolor=col, linewidth=0.7, zorder=5)
        ax.set_xticks(xg)
        ax.set_xticklabels([gl for _, gl in s_grps], fontsize=4.9)
        ax.set_xlim(-0.55, len(s_grps) - 0.45)
        ax.set_ylim(0.40, 1.05)
        ax.set_title(mtitle, fontweight="bold", pad=4)
        if c_idx == 0:
            ax.set_ylabel("Synthetic Benchmarks", fontweight="bold")
            panel_label(ax, "a", x=-0.24, y=1.15)

    # Row 2: Biological groups (4 bio-evaluated internal ensembles)
    bio_arms = [
        ("ours_uniform_n6", C_UNIF, True),
        ("ours_active_n8_calib", C_ACT8, False),
        ("ours_full", C_FULL, True),
        ("from_scratch_active_025x_ens", C_FS, True),
    ]
    xb = np.arange(len(real_grps) + len(rac_grps))
    bw_b = 0.19
    b_metrics = [
        ("count", "count", "Count Exact"),
        ("fp_hd", "recall", "FP-HD / FP Recall"),
        ("stab_acc", "stable_recall", "StabAcc / Stable Recall"),
    ]
    for c_idx, (mk_r, mk_c, mtitle) in enumerate(b_metrics):
        ax = fig.add_subplot(gs[1, c_idx])
        ax.axvspan(2.52, 3.48, color=SHADE, zorder=0)
        ax.axvline(3.5, color=RULE, lw=0.65, ls="--", zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=1)
        ax.set_axisbelow(True)
        for ai, (atag, col, has15) in enumerate(bio_arms):
            offs = (ai - 1.5) * bw_b
            vals, elo, ehi, v15 = [], [], [], []
            for _, nms in real_grps:
                b0 = boot_real(load_real_arrays(atag, 0, nms))[mk_r]
                vals.append(b0[0])
                elo.append(max(0.0, b0[0] - b0[1]))
                ehi.append(max(0.0, b0[2] - b0[0]))
                if has15:
                    v15.append(boot_real(load_real_arrays(atag, 15, nms))[mk_r][0])
            for _, sub, nets in rac_grps:
                st0 = boot_racipe(load_racipe_arrays(atag, sub, 0, nets))[mk_c]
                vals.append(st0["val"])
                elo.append(max(0.0, st0["val"] - st0["lo"]))
                ehi.append(max(0.0, st0["hi"] - st0["val"]))
                if has15:
                    v15.append(boot_racipe(load_racipe_arrays(atag, sub, 15, nets))[mk_c]["val"])
            ax.bar(xb + offs, vals, width=bw_b, color=col, edgecolor="white", lw=0.25, zorder=3)
            ax.errorbar(xb + offs, vals, yerr=[elo, ehi], fmt="none", ecolor=INK, elinewidth=0.4, capsize=0.7, zorder=4)
            if has15:
                ax.scatter(xb + offs, v15, marker="D", s=9, facecolor="white", edgecolor=col, linewidth=0.7, zorder=5)
        ax.set_xticks(xb)
        ax.set_xticklabels([g[0] for g in real_grps] + [g[0] for g in rac_grps], fontsize=4.5, rotation=18, ha="right")
        ax.set_xlim(-0.55, len(xb) - 0.45)
        ax.set_ylim(0.15, 1.05)
        ax.set_title(mtitle, fontweight="bold", pad=4)
        if c_idx == 0:
            ax.set_ylabel("Zero-Shot Biological", fontweight="bold")
            panel_label(ax, "b", x=-0.24, y=1.15)

    handles = [Patch(facecolor=col, edgecolor="white", label=lbl) for _, lbl, col in synth_arms] + [
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor=INK2, markeredgewidth=0.8, markersize=3.8, label="Open diamond: Brouwer-Verified R = 15"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.992), ncol=3, fontsize=5.0)
    fig.text(0.50, 0.008,
             "Complete internal progression across 3-seed unified SCCNet ensembles. Bars: Pure ML R = 0 (95% bootstrap CIs); open diamonds: Brouwer-Verified Log-Newton R = 15.",
             ha="center", va="bottom", fontsize=4.75, color=INK2)
    save_fig(fig, FIG_DIR / "figS2_method_ladder_full")


# ---------------------------------------------------------------------------
# SI Figure S3: Accuracy vs. Latency Pareto Frontier & Full Selective Deferral
# ---------------------------------------------------------------------------
def plot_figS3():
    par = json.loads((EXT_DIR / "latency_pareto.json").read_text())["stats"]
    sel = json.loads((R15_DIR / "select_ltt_full.json").read_text())
    hc_vals = {}
    with open(REPO / "logs/homotopy/summary.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            hc_vals.setdefault(r["set"], []).append(float(r["projected_seconds"]))
    hc_6p6_s = float(np.median(hc_vals["test_6p6"]))

    fig = plt.figure(figsize=(FULL, 150.0 * MM))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.12, 1.0], hspace=0.44,
                  left=0.068, right=0.985, top=0.885, bottom=0.095)
    gs_top = gs[0].subgridspec(1, 3, wspace=0.25)
    gs_bot = gs[1].subgridspec(1, 2, wspace=0.28)

    # Panel (a): Accuracy vs. Wall-Clock Latency (ms, log x) Pareto Frontier
    pareto_methods = [
        ("ours_1s_r0", "Ours 1-seed (R=0)", C_ACT6, "o", 30, True),
        ("ours_1s_r15", "Ours 1-seed (R=15)", C_OURS_R15, "o", 38, True),
        ("ours_3s_r0", "Ours 3-seed (R=0)", C_UNIF, "s", 26, True),
        ("ours_3s_r15", "Ours 3-seed (R=15)", C_FS, "s", 34, True),
        ("log_newton_whole_16", "Rnd Log-Newton Whole (16s)", C_RN_W, "P", 30, False),
        ("log_newton_dag_16", "Rnd Log-Newton DAG (16s)", C_RN_D16, "D", 30, False),
        ("log_newton_dag_64", "Rnd Log-Newton DAG (64s)", C_RN_D64, "^", 32, False),
        ("ode_32ic", "ODE Integration (32-IC)", C_ODE, "v", 30, False),
        ("gpu_newton_dag_full", "GPU Newton (DAG, Full)", C_WHOLE, "*", 52, False),
    ]
    targets = [
        ("test_6p6", "6+6 (12g)", "count_exact", "Count Exact"),
        ("test_dag_diamond3333", "Diamond DAG (12g)", "count_exact", "Count Exact"),
        ("racipe_shin", "RACIPE Shin (15g)", "count_exact", "Count Exact"),
    ]
    for ci, (tkey, title, yk, ylbl) in enumerate(targets):
        ax = fig.add_subplot(gs_top[0, ci])
        st = par[tkey]
        ax.grid(color=GRID, lw=0.5, which="major")
        ax.set_axisbelow(True)

        # Compute & draw exact Pareto frontier across primary + step-sweep arms
        sweep_chains = (
            (["log_newton_dag_16", "log_newton_dag_16_s30", "log_newton_dag_16_s60", "log_newton_dag_16_s200"], C_RN_D16, "D"),
            (["log_newton_dag_64", "log_newton_dag_64_s30", "log_newton_dag_64_s60", "log_newton_dag_64_s200"], C_RN_D64, "^"),
        )
        all_keys = [m for m, *_ in pareto_methods] + [k for ch, _, _ in sweep_chains for k in ch[1:] if k in st]
        pts = [(st[m]["median_ms"], st[m][yk], m) for m in all_keys]
        pts.sort(key=lambda t: t[0])
        front_x, front_y = [], []
        best_y = -1.0
        for px, py, _ in pts:
            if py > best_y + 1e-9:
                front_x.append(px)
                front_y.append(py)
                best_y = py
        ax.plot(front_x, front_y, color=C_OURS_R15, lw=1.1, ls="--", alpha=0.65, zorder=2)

        for ch, col, mkr in sweep_chains:
            present = [k for k in ch if k in st]
            if len(present) > 1:
                ax.plot([st[k]["median_ms"] for k in present], [st[k][yk] for k in present],
                        color=col, lw=0.75, ls=":", alpha=0.8, zorder=3)
                ax.scatter([st[k]["median_ms"] for k in present[1:]], [st[k][yk] for k in present[1:]],
                           facecolor="white", edgecolor=col, marker=mkr, s=20, linewidth=0.75, zorder=4)

        for mk, lbl, col, mkr, sz, is_ours in pareto_methods:
            x = st[mk]["median_ms"]
            y = st[mk][yk]
            ec = INK if is_ours else "white"
            ew = 0.55 if is_ours else 0.35
            ax.scatter([x], [y], color=col, marker=mkr, s=sz, edgecolor=ec, linewidth=ew, zorder=5 if is_ours else 4)

        o1 = st["ours_1s_r15"]
        fg = st["gpu_newton_dag_full"]
        spd = fg["median_ms"] / max(o1["median_ms"], 1e-9)
        if tkey == "test_6p6":
            ax.annotate(f"Ours 1s R=15\n({o1['median_ms']:.1f}ms, {o1[yk]:.2f})",
                        xy=(o1["median_ms"], o1[yk]), xytext=(15.5, 0.96),
                        ha="center", fontsize=4.3, fontweight="bold", color=C_OURS_R15,
                        arrowprops=dict(arrowstyle="->", color=C_OURS_R15, lw=0.6))
            ax.text(0.97, 0.06, f"HomotopyCont.jl:\n{hc_6p6_s/1000:.0f}ks CPU\n(~{hc_6p6_s/(o1['median_ms']*1e-3):.0e}× slower)",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=4.2, color=INK2,
                    bbox=dict(boxstyle="round,pad=0.18", fc="#F5F5F7", ec=RULE, lw=0.45))
        elif tkey == "test_dag_diamond3333":
            ax.annotate(f"Ours 1s R=15\n({o1['median_ms']:.1f}ms, {o1[yk]:.2f})\n{spd:.1f}× vs Full DAG",
                        xy=(o1["median_ms"], o1[yk]), xytext=(24.0, 0.94),
                        ha="center", fontsize=4.2, fontweight="bold", color=C_OURS_R15,
                        arrowprops=dict(arrowstyle="->", color=C_OURS_R15, lw=0.6))
        else:
            ax.annotate(f"Ours 1s R=15\n({o1['median_ms']:.1f}ms, {o1[yk]:.2f})\n{spd:.1f}× vs Full DAG",
                        xy=(o1["median_ms"], o1[yk]), xytext=(24.0, 0.54),
                        ha="center", fontsize=4.2, fontweight="bold", color=C_OURS_R15,
                        arrowprops=dict(arrowstyle="->", color=C_OURS_R15, lw=0.6))

        xmax = max(900.0, 1.45 * max(st[m]["median_ms"] for m in all_keys))
        ax.set_xscale("log")
        ax.set_xlim(5.0, xmax)
        ax.set_ylim(-0.04, 1.07 if tkey != "racipe_shin" else 0.72)
        ax.set_xlabel("Median GPU latency (ms / case, log)")
        ax.set_title(title, fontweight="bold", pad=4)
        if ci == 0:
            ax.set_ylabel(ylbl, fontweight="bold")
            panel_label(ax, "a", x=-0.24, y=1.15)

    # Panel (b): Full Learn-then-Test Selective Deferral (including 3-seed From-Scratch 0.25x)
    ax_rc = fig.add_subplot(gs_bot[0, 0])
    ax_rk = fig.add_subplot(gs_bot[0, 1])

    rc_specs = [
        ("ours_uniform_n6", "0", "Uniform 1.0× (R=0)", C_UNIF, ":"),
        ("from_scratch_active_025x_ens", "0", "From-Scratch 0.25× 3s (R=0)", C_FS, "--"),
        ("ours_full", "0", "Ours Full 3s (R=0)", C_OURS_R0, "-"),
        ("from_scratch_active_025x_ens", "15", "From-Scratch 0.25× 3s (R=15)", C_RAND, "--"),
        ("ours_full", "15", "Ours Full 3s (R=15)", C_OURS_R15, "-"),
    ]
    for ak, rk, lbl, col, ls in rc_specs:
        rc = sel["rc_curves"][ak][rk]["unseen"]
        au = sel["aurc"][ak][rk]["unseen"]["aurc"]
        ax_rc.plot(rc["cov"], rc["risk"], color=col, ls=ls, lw=1.25, label=f"{lbl} ({au:.3f})")
    ax_rc.set_xlim(0.05, 1.01)
    ax_rc.set_ylim(0.0, 0.24)
    ax_rc.set_xlabel("Accepted coverage (Unseen Pairs 7–12g)")
    ax_rc.set_ylabel("Empirical count error")
    ax_rc.set_title("Risk–Coverage Curves & AURC (in legend)", fontweight="bold", pad=4)
    ax_rc.grid(color=GRID, lw=0.5)
    ax_rc.legend(loc="upper left", fontsize=4.65)
    panel_label(ax_rc, "b", x=-0.16, y=1.15)

    alphas = ["0.05", "0.10", "0.15", "0.20"]
    af = np.array([float(a) for a in alphas])
    ax_rk.plot([0.03, 0.22], [0.03, 0.22], color=C_SOLV, lw=0.85, ls=":", label="Risk ceiling (risk = α)")
    for ak, rk_key, lbl, col, mkr in (
        ("ours_uniform_n6", "0", "Uniform 1.0× (R=0)", C_UNIF, "s"),
        ("from_scratch_active_025x_ens", "0", "From-Scratch 0.25× 3s (R=0)", C_FS, "^"),
        ("ours_full", "0", "Ours Full 3s (R=0)", C_OURS_R0, "o"),
        ("from_scratch_active_025x_ens", "15", "From-Scratch 0.25× 3s (R=15)", C_RAND, "v"),
        ("ours_full", "15", "Ours Full 3s (R=15)", C_OURS_R15, "D"),
    ):
        emp = [sel["ltt"][ak][rk_key][a]["pool_unseen"]["risk"] for a in alphas]
        ax_rk.plot(af, emp, color=col, marker=mkr, markersize=3.8, lw=1.1, label=lbl)
    ax_rk.set_xlim(0.035, 0.215)
    ax_rk.set_ylim(0.0, 0.22)
    ax_rk.set_xticks(af)
    ax_rk.set_xticklabels([f"{a}" for a in alphas], fontsize=5.3)
    ax_rk.set_xlabel("Target risk level α (δ = 0.10)")
    ax_rk.set_ylabel("Empirical risk on accepted test cases")
    ax_rk.set_title("Learn-then-Test Empirical Risk Control", fontweight="bold", pad=4)
    ax_rk.grid(color=GRID, lw=0.5)
    ax_rk.legend(loc="upper left", fontsize=4.6)

    leg_h = [
        Line2D([0], [0], marker=mkr, color="none", markerfacecolor=col,
               markeredgecolor=(INK if is_o else "white"), markeredgewidth=0.5,
               markersize=(5.5 if mkr == "*" else 4.3), label=lbl)
        for _, lbl, col, mkr, _, is_o in pareto_methods
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.51, 0.992), ncol=3, fontsize=4.85)
    fig.text(0.50, 0.008,
             "Panel (a): interleaved single-case idle RTX 4090 latencies (100 cases/shape); dashed green curve marks the Pareto frontier. Panel (b): Bonferroni Learn-then-Test selective deferral (δ = 0.10).",
             ha="center", va="bottom", fontsize=4.7, color=INK2)
    save_fig(fig, FIG_DIR / "figS3_operational_latency_deferral")


# ---------------------------------------------------------------------------
# SI Figure S4: Error Diagnosis (OFF-Gene & Density) + Architectural Boundaries
# ---------------------------------------------------------------------------
def plot_figS4():
    diag = json.loads((EVAL_FINAL / "metadata/coord_error_diagnosis.json").read_text())
    v12_u = json.loads((EVAL_FINAL / "bio_ops/validation_12/ours_uniform_n6_r0/summary.json").read_text())
    v12_f = json.loads((EVAL_FINAL / "bio_ops/validation_12/ours_r0/summary.json").read_text())

    fig = plt.figure(figsize=(FULL, 134.0 * MM))
    gs = GridSpec(2, 2, figure=fig, hspace=0.46, wspace=0.28,
                  left=0.075, right=0.985, top=0.945, bottom=0.07)

    # (a) ON vs OFF Repressed Gene Median Error (decades) before L_inf + Rel-ODE
    ax_a = fig.add_subplot(gs[0, 0])
    dsets = [("test_6p6", "6+6"), ("test_scc7", "SCC 7"), ("test_scc8", "SCC 8"),
             ("test_scc9", "SCC 9*"), ("test_scc10", "SCC 10*")]
    xd = np.arange(len(dsets))
    bw = 0.25
    bins = [("OFF (<1e-2)", r"Repressed OFF ($<10^{-2}$)", C_SOLV),
            ("Mid (1e-2..1e-1)", r"Mid ($10^{-2}$–$10^{-1}$)", C_RAND),
            ("ON (>1e-1)", r"Active ON ($>10^{-1}$)", C_ACT6)]
    for bi, (bk, blbl, col) in enumerate(bins):
        offs = (bi - 1) * bw
        vals = [diag["test_ens"][sk]["by_box_bin"][bk]["median_dec"] for sk, _ in dsets]
        ax_a.bar(xd + offs, vals, width=bw, color=col, edgecolor="white", lw=0.35, label=blbl, zorder=3)
    for si, (sk, _) in enumerate(dsets):
        ratio = (diag["test_ens"][sk]["by_box_bin"]["OFF (<1e-2)"]["median_dec"]
                 / max(diag["test_ens"][sk]["by_box_bin"]["ON (>1e-1)"]["median_dec"], 1e-6))
        yv = diag["test_ens"][sk]["by_box_bin"]["OFF (<1e-2)"]["median_dec"]
        ax_a.text(si - bw, yv + 0.006, f"{ratio:.0f}×", ha="center", va="bottom",
                  fontsize=4.8, fontweight="bold", color=C_SOLV)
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
    tcols = [C_FULL, C_RAND, C_SOLV]
    for ti in range(3):
        offs = (ti - 1) * bw
        vals = [list(diag["test_ens"][sk]["by_density"].values())[ti]["matched_hd_pass"] for sk, _ in dsets]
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

    # (c) 12 Published-Logic Circuits: 16-Slot Ceiling Boundary
    ax_c = fig.add_subplot(gs[1, 0])
    u_map = {r["name"]: r for r in v12_u["networks"]}
    f_map = {r["name"]: r for r in v12_f["networks"]}
    fps = [u_map[n]["mean_fixed_points"] for n in u_map]
    rec_u = [u_map[n]["recall"] for n in u_map]
    rec_f = [f_map[n]["recall"] for n in u_map]
    ax_c.axvspan(16.0, 70.0, color="#FDEEE5", zorder=0)
    ax_c.axvline(16.0, color=C_SOLV, lw=0.9, ls="--", zorder=2)
    ax_c.text(17.5, 0.72, "16-slot ceiling\n(>16 FPs unrepresentable)", fontsize=4.8,
              color=C_SOLV, fontweight="bold", va="top")
    ax_c.scatter(fps, rec_u, color=C_UNIF, marker="s", s=20, label="Ours (Uniform, n≤6)", zorder=4)
    ax_c.scatter(fps, rec_f, color=C_FULL, marker="o", s=22, label="Ours (Full: + L∞ & Rel-ODE)", zorder=5)
    for x, yu_, yf_ in zip(fps, rec_u, rec_f):
        ax_c.plot([x, x], [yu_, yf_], color=C_FULL if yf_ >= yu_ else C_UNIF, lw=0.7, alpha=0.7, zorder=3)
    ax_c.set_xscale("log")
    ax_c.set_xlim(2.6, 72.0)
    ax_c.set_xticks([4, 8, 16, 32, 64])
    ax_c.set_xticklabels(["4", "8", "16", "32", "64"], fontsize=5.2)
    ax_c.xaxis.set_minor_formatter(plt.NullFormatter())
    ax_c.set_ylim(-0.02, 0.85)
    ax_c.set_xlabel("Mean fixed points per circuit (log scale)")
    ax_c.set_ylabel("Fixed-point recall (R = 0)")
    ax_c.set_title("12 Published-Logic Circuits: 16-Slot Boundary", fontweight="bold", pad=4)
    ax_c.grid(color=GRID, lw=0.5)
    ax_c.legend(loc="upper right", fontsize=4.8)
    panel_label(ax_c, "c", x=-0.18, y=1.13)

    # (d) Biodivine Repository Scope (284 Biological Networks, max SCC size)
    ax_d = fig.add_subplot(gs[1, 1])
    sc_lbls = ["2–6", "7–10", "11–15", "16–20", "21–30", "31–50", "51–100", "101–200"]
    sc_cnts = [61, 32, 35, 20, 37, 49, 29, 21]
    sc_cols = [C_ACT6, C_FULL] + ["#C8CDD4"] * 6
    xsc = np.arange(len(sc_lbls))
    ax_d.bar(xsc, sc_cnts, width=0.66, color=sc_cols, edgecolor="white", lw=0.4, zorder=3)
    for i, c in enumerate(sc_cnts):
        ax_d.text(i, c + 1.2, f"{c}", ha="center", va="bottom", fontsize=5.0,
                  fontweight=("bold" if i < 2 else "normal"), color=(INK if i < 2 else INK2))
    ax_d.axvline(1.5, color=C_FULL, lw=0.9, ls="--", zorder=4)
    ax_d.text(0.45, 74.0, "In scope (n≤10):\n93 / 284 (32.7%)", ha="center", va="top",
              fontsize=4.75, fontweight="bold", color=C_FULL,
              bbox=dict(boxstyle="round,pad=0.22", fc="#E8F7F2", ec=C_FULL, lw=0.45))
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
    bud = load_from_scratch_budget()

    # 1. Table 1: External Baselines vs. Ours (Standard Pairs/DAGs + Unseen SCC Sizes)
    t1_arms = [
        ("compositional_mlp", 0, "Compositional MLP ($R{=}0$)", "Compositional MLP (R=0)"),
        ("whole_gnn", 0, "Whole-Network GNN ($R{=}0$)", "Whole-Network GNN (R=0)"),
        ("whole_gnn", 15, "Whole-Network GNN ($R{=}15$)", "Whole-Network GNN (R=15)"),
        ("ode_32ic", 0, "ODE Time-Integration (32-IC)", "ODE Integration (32-IC)"),
        ("log_newton_whole_16", 15, "Rnd Log-Newton Whole (16-seed, $R{=}15$)", "Rnd Log-Newton Whole (16s, R=15)"),
        ("log_newton_dag_16", 15, "Rnd Log-Newton DAG (16-seed, $R{=}15$)", "Rnd Log-Newton DAG (16s, R=15)"),
        ("log_newton_dag_64", 15, "Rnd Log-Newton DAG (64-seed, $R{=}15$)", "Rnd Log-Newton DAG (64s, R=15)"),
        ("ours_full_ens", 0, "Ours (Full, Pure ML, $R{=}0$, 3-seed)", "Ours (Full, R=0, 3-seed)"),
        ("from_scratch_active_025x_ens", 0, "Ours (From-Scratch $0.25\\times$, $R{=}0$, 3-seed)", "Ours (From-Scratch 0.25x, R=0, 3-seed)"),
        ("from_scratch_active_025x_ens", 15, "Ours (From-Scratch $0.25\\times$, $R{=}15$, 3-seed)", "Ours (From-Scratch 0.25x, R=15, 3-seed)"),
        ("ours_full_ens", 15, "\\textbf{Ours (Full, Brouwer-Verified, $R{=}15$, 3-seed)}", "Ours (Full, R=15, 3-seed)"),
    ]
    g_a = [("train", "Train"), ("4p4", "4+4"), ("5p5", "5+5"), ("6p6", "6+6"), ("unseen", "Unseen Pairs"), ("dags", "Multi-SCC DAGs")]
    g_b = [("scc_7_8", "SCC 7--8"), ("pairs_7_8", "Pairs ($n{=}7,8$)"), ("scc_9_10", "SCC 9--10$^*$"), ("9p3", "9+3$^*$")]
    t1_mks = ("count", "set_exact", "fp_hd", "stab_acc")

    rows1 = []
    for aid, R, _, disp in t1_arms:
        for gk, gl in g_a + g_b:
            st = eval_single(aid, gk, R)
            st3 = eval_single(aid, gk, R, k3_only=True)
            row = {"method": disp, "R": R, "benchmark": gl.replace("$^*$", "*").replace("$n{=}7,8$", "n=7,8").replace("--", "-"),
                   "N": st["n"], "N_k3": st3["n"], "majority": f"{st['majority']:.4f}"}
            for mk in t1_mks:
                v, lo, hi = st[mk]
                row[mk], row[f"{mk}_lo"], row[f"{mk}_hi"] = f"{v:.4f}", f"{lo:.4f}", f"{hi:.4f}"
                row[f"{mk}_k3"] = f"{st3[mk][0]:.4f}"
            rows1.append(row)
    with open(RES_DIR / "table1_main_benchmarks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows1[0].keys()))
        w.writeheader()
        w.writerows(rows1)

    def fmt_t1(aid, R, gk, bests, ref_arm=("log_newton_dag_16", 15)):
        st = eval_single(aid, gk, R)
        parts = []
        for mk in t1_mks:
            v = st[mk][0]
            s = f"{v:.3f}"
            if s == f"{bests[(gk, mk)]:.3f}":
                s = f"\\textbf{{{s}}}"
            if aid in ("ours_full_ens", "from_scratch_active_025x_ens"):
                if eval_paired(aid, R, ref_arm[0], ref_arm[1], gk)[mk][1] > 0.0:
                    s = f"{s}$^*$"
            parts.append(s)
        return "/".join(parts)

    best_a = {(gk, mk): max(eval_single(a, gk, R)[mk][0] for a, R, _, _ in t1_arms) for gk, _ in g_a for mk in t1_mks}
    best_b = {(gk, mk): max(eval_single(a, gk, R)[mk][0] for a, R, _, _ in t1_arms) for gk, _ in g_b for mk in t1_mks}
    maj_u = eval_single("ours_full_ens", "unseen", 0)["majority"]
    maj_d = eval_single("ours_full_ens", "dags", 0)["majority"]

    tex1 = [
        "% Auto-generated by paper/figures.py. External baselines vs. Ours (Count / Set / PosRec / Stability).",
        "\\begin{table*}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{2.4pt}",
        f"\\caption{{External baselines vs.\\ CoFix-GRN (Ours) on standard SCC pairs and multi-SCC DAGs (Panel~A) and large/strictly unseen SCC sizes (Panel~B). Entries report Count Exact / Set Exact / Position Recall (0.5 decades) / Stability Accuracy (and Count / Set / Position Recall for $k\\ge 3$). Every numerical baseline uses identical \\texttt{{make\\_seeds}}, float64 damped log-space relative Newton ($R=15$), and exact Jacobian eigenvalues. Sizes marked $^*$ ($n=9,10$) never appear in training. Bold: best per column; $^*$: 95\\% paired CI $>0$ vs.\\ matched-budget Rnd Log-Newton DAG (16-seed, $R=15$). Always-1 Prior count exact: {maj_u:.3f} on Unseen Pairs, {maj_d:.3f} on DAGs.}}",
        "\\label{tab:main_benchmarks}",
        "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
        "\\multicolumn{7}{l}{\\textbf{Panel A: Standard Synthetic Pairs \\& Multi-SCC DAGs}} \\\\", "\\midrule",
        "Method & Train & 4+4 & 5+5 & 6+6 & Unseen Pairs & Multi-SCC DAGs \\\\", "\\midrule",
    ]
    for idx, (aid, R, ltx, _) in enumerate(t1_arms):
        if idx == 7:
            tex1.append("\\cmidrule(lr){1-7}")
        tex1.append(f"{ltx} & " + " & ".join(fmt_t1(aid, R, gk, best_a) for gk, _ in g_a) + " \\\\")
    tex1 += [
        "\\midrule",
        "\\multicolumn{7}{l}{\\textbf{Panel B: Large ($n=7,8$) \\& Strictly Unseen ($n=9^*,10^*$) SCC Benchmarks (with $k\\ge 3$ Multistable)}} \\\\", "\\midrule",
        "Method & SCC 7--8 & Pairs ($n{=}7,8$) & SCC 9--10$^*$ & 9+3$^*$ & SCC 9--10$^*$ ($k{\\ge}3$) & 9+3$^*$ ($k{\\ge}3$) \\\\", "\\midrule",
    ]
    for idx, (aid, R, ltx, _) in enumerate(t1_arms):
        if idx == 7:
            tex1.append("\\cmidrule(lr){1-7}")
        c_main = [fmt_t1(aid, R, gk, best_b) for gk, _ in g_b]
        k3_910 = eval_single(aid, "scc_9_10", R, k3_only=True)
        k3_9p3 = eval_single(aid, "9p3", R, k3_only=True)
        c_k3 = [
            f"{k3_910['count'][0]:.3f}/{k3_910['set_exact'][0]:.3f}/{k3_910['fp_hd'][0]:.3f}",
            f"{k3_9p3['count'][0]:.3f}/{k3_9p3['set_exact'][0]:.3f}/{k3_9p3['fp_hd'][0]:.3f}",
        ]
        tex1.append(f"{ltx} & " + " & ".join(c_main + c_k3) + " \\\\")
    tex1 += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (RES_DIR / "table1_main_benchmarks.tex").write_text("\n".join(tex1) + "\n")
    print(f"wrote {RES_DIR / 'table1_main_benchmarks.csv'} and .tex", flush=True)

    # 2. Table 2: Zero-Shot Biological Transfer (External Baselines vs. Ours)
    with open(EVAL_FINAL / "bio_ops/real_grn/ours_full_r0/summary.csv", newline="") as fh:
        rrows = list(csv.DictReader(fh))
    bio_arms = [
        ("compositional_mlp", 0, "Compositional MLP ($R{=}0$)", "Compositional MLP (R=0)"),
        ("ode_32ic", 0, "ODE Time-Integration (32-IC)", "ODE Integration (32-IC)"),
        ("log_newton_dag_16", 15, "Rnd Log-Newton DAG (16-seed, $R{=}15$)", "Rnd Log-Newton DAG (16s, R=15)"),
        ("log_newton_dag_64", 15, "Rnd Log-Newton DAG (64-seed, $R{=}15$)", "Rnd Log-Newton DAG (64s, R=15)"),
        ("ours_full", 0, "Ours (Full, Pure ML, $R{=}0$, 3-seed)", "Ours (Full, R=0, 3-seed)"),
        ("from_scratch_active_025x_ens", 0, "Ours (From-Scratch $0.25\\times$, $R{=}0$, 3-seed)", "Ours (From-Scratch 0.25x, R=0, 3-seed)"),
        ("from_scratch_active_025x_ens", 15, "Ours (From-Scratch $0.25\\times$, $R{=}15$, 3-seed)", "Ours (From-Scratch 0.25x, R=15, 3-seed)"),
        ("ours_full", 15, "\\textbf{Ours (Full, Brouwer-Verified, $R{=}15$, 3-seed)}", "Ours (Full, R=15, 3-seed)"),
    ]
    r_grps = [
        ("all", "All 84 GRNs", [r["name"] for r in rrows]),
        ("scc_2_6", "GRN SCC 2-6 (57)", [r["name"] for r in rrows if 2 <= int(r["max_scc"]) <= 6]),
        ("scc_7_10", "GRN SCC 7-10 (27)", [r["name"] for r in rrows if 7 <= int(r["max_scc"]) <= 10]),
        ("scc_9_10", "GRN SCC 9-10* (15)", [r["name"] for r in rrows if int(r["max_scc"]) in (9, 10)]),
    ]
    rac_bench_specs = (
        ("all", ["krumsiek2011", "shin2025"], "RACIPE Pooled All (4,000)"),
        ("all", ["krumsiek2011"], "RACIPE Krumsiek All (2,000)"),
        ("all", ["shin2025"], "RACIPE Shin All (2,000)"),
        ("matched", ["krumsiek2011"], "RACIPE Krumsiek Matched"),
        ("matched", ["shin2025"], "RACIPE Shin Matched"),
    )
    rows2 = []
    for atag, R, _, disp in bio_arms:
        for gk, gl, nms in r_grps:
            da = load_real_arrays(atag, R, nms)
            dref = load_real_arrays("log_newton_dag_16", 15, nms)
            st = boot_real(da)
            pd = boot_real(da, dref) if atag in ("ours_full", "from_scratch_active_025x_ens") else None
            rows2.append({
                "suite": "Real GRNs", "benchmark": gl, "R": R, "method": disp,
                "metric1": f"{st['count'][0]:.4f}", "set_exact": f"{st['set_exact'][0]:.4f}",
                "metric2": f"{st['fp_hd'][0]:.4f}", "metric3": f"{st['stab_acc'][0]:.4f}",
                "sig_vs_d16": "".join(str(int(pd[k][1] > 0)) for k in ("count", "fp_hd", "stab_acc")) if pd else "000",
            })
        for sub, nets, gl in rac_bench_specs:
            da = load_racipe_arrays(atag, sub, R, nets)
            dref = load_racipe_arrays("log_newton_dag_16", sub, 15, nets)
            st = boot_racipe(da, dref)
            rows2.append({
                "suite": "RACIPE", "benchmark": gl, "R": R, "method": disp,
                "metric1": f"{st['count']['val']:.4f}", "set_exact": f"{st['set_exact']['val']:.4f}",
                "metric2": f"{st['recall']['val']:.4f}", "metric3": f"{st['stable_recall']['val']:.4f}",
                "sig_vs_d16": "".join(str(int(st[k]["ci_lo"] > 0)) for k in ("count", "recall", "stable_recall"))
                if atag in ("ours_full", "from_scratch_active_025x_ens") else "000",
            })
    with open(RES_DIR / "table2_biological_transfer.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows2[0].keys()))
        w.writeheader()
        w.writerows(rows2)

    # Step-sweep CSV for Random Log-Newton DAG (16 and 64 seeds at 15, 30, 60, 200 steps)
    rows_sw = []
    for B in (16, 64):
        for steps in (15, 30, 60, 200):
            arm = f"log_newton_dag_{B}" if steps == 15 else f"log_newton_dag_{B}_s{steps}"
            for gk, gl in g_a + g_b:
                st = eval_single(arm, gk, steps)
                st3 = eval_single(arm, gk, steps, k3_only=True)
                rows_sw.append({
                    "domain": "Synthetic", "budget": B, "steps": steps,
                    "benchmark": gl.replace("$^*$", "*").replace("$n{=}7,8$", "n=7,8").replace("--", "-"),
                    "N": st["n"], "N_k3": st3["n"],
                    "count": f"{st['count'][0]:.4f}", "set_exact": f"{st['set_exact'][0]:.4f}",
                    "pos_recall": f"{st['fp_hd'][0]:.4f}", "stab": f"{st['stab_acc'][0]:.4f}",
                    "count_k3": f"{st3['count'][0]:.4f}", "set_exact_k3": f"{st3['set_exact'][0]:.4f}",
                    "pos_recall_k3": f"{st3['fp_hd'][0]:.4f}", "stab_k3": f"{st3['stab_acc'][0]:.4f}",
                })
            for _, gl, nms in r_grps:
                da = load_real_arrays(arm, steps, nms)
                st = boot_real(da)
                rows_sw.append({
                    "domain": "Real GRNs", "budget": B, "steps": steps, "benchmark": gl,
                    "N": int(da["n_gt"].size), "N_k3": "",
                    "count": f"{st['count'][0]:.4f}", "set_exact": f"{st['set_exact'][0]:.4f}",
                    "pos_recall": f"{st['fp_hd'][0]:.4f}", "stab": f"{st['stab_acc'][0]:.4f}",
                    "count_k3": "", "set_exact_k3": "", "pos_recall_k3": "", "stab_k3": "",
                })
            for sub, nets, gl in rac_bench_specs:
                da = load_racipe_arrays(arm, sub, steps, nets)
                st = boot_racipe(da)
                rows_sw.append({
                    "domain": "RACIPE", "budget": B, "steps": steps, "benchmark": gl,
                    "N": int(da["n_gt"].size), "N_k3": "",
                    "count": f"{st['count']['val']:.4f}", "set_exact": f"{st['set_exact']['val']:.4f}",
                    "pos_recall": f"{st['recall']['val']:.4f}", "stab": f"{st['stable_recall']['val']:.4f}",
                    "count_k3": "", "set_exact_k3": "", "pos_recall_k3": "", "stab_k3": "",
                })
    with open(RES_DIR / "step_sweep.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_sw[0].keys()))
        w.writeheader()
        w.writerows(rows_sw)
    print(f"wrote {RES_DIR / 'step_sweep.csv'}", flush=True)

    idx2 = {(r["benchmark"], r["R"], r["method"]): r for r in rows2}
    col_specs = [
        ("All 84 GRNs", "All 84 GRNs"), ("GRN SCC 2-6 (57)", "GRN 2--6"),
        ("GRN SCC 7-10 (27)", "GRN 7--10"), ("GRN SCC 9-10* (15)", "GRN 9--10$^*$"),
        ("RACIPE Pooled All (4,000)", "RACIPE 4k"), ("RACIPE Krumsiek Matched", "Krum. Match"),
        ("RACIPE Shin Matched", "Shin Match"),
    ]
    bests2 = {
        (bn, m): max(float(idx2[(bn, R, d)][m]) for _, R, _, d in bio_arms)
        for bn, _ in col_specs for m in ("metric1", "metric2", "metric3")
    }
    tex2 = [
        "% Auto-generated by paper/figures.py. Zero-shot biological transfer (External baselines vs. Ours).",
        "\\begin{table*}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{2.8pt}",
        "\\caption{Zero-shot transfer to 84 published biological GRNs (4,200 draws; Count / Position Recall / Stability) and 4,000 certified RACIPE cell-fate circuits (Count / Total FP Recall / Stable Attractor Recall). Zero biological networks appear in training. Bold: best per column; $^*$: 95\\% paired CI $>0$ vs.\\ matched-budget Rnd Log-Newton DAG (16-seed, $R=15$).}",
        "\\label{tab:bio_transfer}",
        "\\begin{tabular}{@{}lccccccc@{}}", "\\toprule",
        "Method & " + " & ".join(h for _, h in col_specs) + " \\\\", "\\midrule",
    ]
    for idx, (_, R, ltx, disp) in enumerate(bio_arms):
        if idx == 4:
            tex2.append("\\cmidrule(lr){1-8}")
        cols = []
        for bn, _ in col_specs:
            rec = idx2[(bn, R, disp)]
            parts = []
            for mi, mk in enumerate(("metric1", "metric2", "metric3")):
                v = float(rec[mk])
                s = f"{v:.3f}"
                if s == f"{bests2[(bn, mk)]:.3f}":
                    s = f"\\textbf{{{s}}}"
                if rec["sig_vs_d16"][mi] == "1":
                    s = f"{s}$^*$"
                parts.append(s)
            cols.append("/".join(parts))
        tex2.append(f"{ltx} & " + " & ".join(cols) + " \\\\")
    tex2 += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (RES_DIR / "table2_biological_transfer.tex").write_text("\n".join(tex2) + "\n")
    print(f"wrote {RES_DIR / 'table2_biological_transfer.csv'} and .tex", flush=True)

    # 3. Table S1: Isolated Component & Zero-Retraining Decoding Ablations (3-seed ensembles)
    def fmt_st(val):
        return f"{int(round(val)):,}"

    def fmt_wall(val):
        return "—" if val is None else f"{val/60.0:.1f}m"

    st_unif, t_unif = timing_stats(tim, [f"ours_uniform_n6_seed{s}" for s in (0, 1, 2)])
    st_r6, t_r6 = timing_stats(tim, [f"ours_random_n6_seed{s}" for s in (0, 1, 2)])
    st_a6, t_a6 = timing_stats(tim, [f"ours_active_n6_seed{s}" for s in (0, 1, 2)])
    st_ib6, t_ib6 = timing_stats(tim, [f"ours_active_ib_n6_seed{s}" for s in (0, 1, 2)])
    st_r8, t_r8 = timing_stats(tim, [f"ours_random_n8_seed{s}" for s in (0, 1, 2)])
    st_a8, t_a8 = timing_stats(tim, [f"ours_active_n8_seed{s}" for s in (0, 1, 2)])
    st_ib8, t_ib8 = timing_stats(tim, [f"ours_active_ib_n8_seed{s}" for s in (0, 1, 2)])
    st_cal8, t_cal8 = timing_stats(tim, [f"ours_active_n8_calib_seed{s}" for s in (0, 1, 2)])
    st_full, t_full = timing_stats(tim, [f"unified_seed{s}" for s in (0, 1, 2)])
    st_fsr, t_fsr = timing_stats(tim, [f"from_scratch_random_025x_seed{s}" for s in (0, 1, 2)])
    st_fsa, t_fsa = timing_stats(tim, [f"from_scratch_active_025x_seed{s}" for s in (0, 1, 2)])
    pct_ib6 = 100.0 * (st_ib6 - st_a6) / st_a6
    pct_ib8 = 100.0 * (st_ib8 - st_a8) / st_a8
    b_a = f"{bud['n_a']/1e6:.2f}M"
    b_r6 = f"+{yld['n6_random_400k']['n_train']//1000}k"
    b_a6 = f"+{yld['n6_active_400k']['n_train']//1000}k"
    b_r8 = f"+{yld['n8_random_matched']['n_train']//1000}k"
    b_a8 = f"+{yld['n8_active_matched']['n_train']//1000}k"
    b_fsr = f"{bud['n_rnd']//1000}k"
    b_fsa = f"{bud['n_act']//1000}k"
    sc_steps = int(bud["scorer_steps"])

    abl_sections = [
        ("Ablation 1: Step-by-Step Internal Progression (3-Seed Ensembles, R=0)", [
            ("ours_no_count_head_ens", "Ours w/o Count Head (threshold decoding, 3-seed)", b_a, fmt_st(st_unif), "0", fmt_wall(t_unif)),
            ("ours_uniform_n6_ens", "Ours (Uniform, n<=6, 3-seed)", b_a, fmt_st(st_unif), "0", fmt_wall(t_unif)),
            ("ours_active_ib_n6_ens", "Ours (+ Active & InfoBatch, n<=6, 3-seed)", b_a6, fmt_st(st_ib6), "0", fmt_wall(t_ib6)),
            ("ours_active_n8_calib_ens", "Ours (+ Active n<=8 & Calib, 3-seed)", b_a8, fmt_st(st_cal8), "0", fmt_wall(t_cal8)),
            ("ours_full_ens", "Ours (Full: + L_inf & Rel-ODE, 3-seed)", b_a8, fmt_st(st_full), "0", fmt_wall(t_full)),
        ]),
        ("Ablation 2: Uniform Random vs. Power-SBAL Active (Matched Budget, 3-seed)", [
            ("ours_random_n6_ens", "SCCNet FT + Random (n<=6, Standard, 3-seed)", b_r6, fmt_st(st_r6), "0", fmt_wall(t_r6)),
            ("ours_active_n6_ens", "SCCNet FT + Active (n<=6, Standard, 3-seed)", b_a6, fmt_st(st_a6), "0", fmt_wall(t_a6)),
            ("ours_random_n8_ens", "SCCNet FT + Random (n<=8, Standard, 3-seed)", b_r8, fmt_st(st_r8), "0", fmt_wall(t_r8)),
            ("ours_active_n8_ens", "SCCNet FT + Active (n<=8, Standard, 3-seed)", b_a8, fmt_st(st_a8), "0", fmt_wall(t_a8)),
            ("from_scratch_random_025x_ens", "From-Scratch 0.25x Random+IB (n<=8, 3-seed)", b_fsr, fmt_st(st_fsr), "0", fmt_wall(t_fsr)),
            ("from_scratch_active_025x_ens", "From-Scratch 0.25x Active+IB (n<=8, 3-seed)", b_fsa, fmt_st(st_fsa), f"{sc_steps:,}", fmt_wall(t_fsa)),
        ]),
        ("Ablation 3: Standard Sampler vs. Dynamic Pruning (InfoBatch, 3-seed)", [
            ("ours_active_n6_ens", "SCCNet FT + Active (n<=6, Standard, 3-seed)", b_a6, fmt_st(st_a6), "0", fmt_wall(t_a6)),
            ("ours_active_ib_n6_ens", f"SCCNet FT + Active (n<=6, InfoBatch, {pct_ib6:+.1f}% steps, 3-seed)", b_a6, fmt_st(st_ib6), "0", fmt_wall(t_ib6)),
            ("ours_active_n8_ens", "SCCNet FT + Active (n<=8, Standard, 3-seed)", b_a8, fmt_st(st_a8), "0", fmt_wall(t_a8)),
            ("ours_active_ib_n8_ens", f"SCCNet FT + Active (n<=8, InfoBatch, {pct_ib8:+.1f}% steps, 3-seed)", b_a8, fmt_st(st_ib8), "0", fmt_wall(t_ib8)),
        ]),
        ("Ablation 4: Standard Mean Loss vs. Worst-Gene (L_inf) & Relative-ODE Loss (Matched Data, 3-seed)", [
            ("ours_active_n8_calib_ens", "Mean Loss (2-Rd Active n<=8 + InfoBatch + Calib, 3-seed)", b_a8, fmt_st(st_cal8), "0", fmt_wall(t_cal8)),
            ("ours_full_ens", "+ Worst-Gene (L_inf) & Relative-ODE Loss (3-seed)", b_a8, fmt_st(st_full), "0", fmt_wall(t_full)),
        ]),
    ]
    rows_s1 = []
    tex_s1 = [
        "% Auto-generated by paper/figures.py. Isolated component & zero-retraining decoding ablations.",
        "\\begin{table*}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{3.0pt}",
        "\\caption{Isolated ablations separating internal method progression, Power-SBAL active generation, InfoBatch dynamic pruning, and Worst-Gene ($L_\\infty$) + Relative-ODE supervision ($R=0$, Panel~A, all 3-seed ensembles), plus zero-retraining inference decoding ($R=0 \\to R=15$, Panel~B, Ours Full 3-seed). Entries: Count / Position Recall / Stability (or Stable Recall).}",
        "\\label{tab:isolated_ablations}",
        "\\begin{tabular}{@{}lrrccccc@{}}", "\\toprule",
        "\\multicolumn{8}{l}{\\textbf{Panel A: Internal Progression, Data Selection, Pruning \\& Loss Ablations ($R=0$, 3-Seed)}} \\\\", "\\midrule",
        "Configuration & Steps/seed & GPU Time & Train & 6+6 & Unseen Pairs & Multi-SCC DAGs & SCC $9\\text{--}10^*$ \\\\", "\\midrule",
    ]
    for si, (sec, entries) in enumerate(abl_sections):
        if si > 0:
            tex_s1.append("\\midrule")
        sec_tex = sec.replace("&", "\\&").replace("L_inf", "$L_\\infty$")
        tex_s1.append(f"\\multicolumn{{8}}{{l}}{{\\textbf{{{sec_tex}}}}} \\\\")
        for aid, disp, bud_s, steps_s, sc_s, wall_s in entries:
            cells = []
            rec = {"section": sec, "method": disp, "budget": bud_s, "steps": steps_s,
                   "scorer_steps": sc_s, "gpu_time": wall_s}
            for gk in ("train", "6p6", "unseen", "dags", "scc_9_10"):
                if gk == "scc_9_10" and ARM_PATHS_R0[aid][1] is None:
                    cells.append("—")
                    rec[gk] = ""
                    rec[f"{gk}_set"] = ""
                else:
                    st = eval_single(aid, gk, 0)
                    s = f"{st['count'][0]:.3f}/{st['fp_hd'][0]:.3f}/{st['stab_acc'][0]:.3f}"
                    cells.append(s)
                    rec[gk] = s
                    rec[f"{gk}_set"] = f"{st['set_exact'][0]:.3f}"
            rows_s1.append(rec)
            ltx = (disp.replace("&", "\\&").replace("%", "\\%")
                       .replace("n<=6", "$n\\le 6$").replace("n<=8", "$n\\le 8$")
                       .replace("0.25x", "$0.25\\times$")
                       .replace("L_inf", "$L_\\infty$"))
            steps_tex = f"{steps_s} (+{sc_steps//1000}k)" if sc_s != "0" else steps_s
            tex_s1.append(f"{ltx} & {steps_tex} & {wall_s} & " + " & ".join(cells) + " \\\\")

    dec = json.loads((R15_DIR / "decoding_ablation/decoding_ablation_summary.json").read_text())
    dec_rows = [
        ("pure_ml_r0", "Pure ML ($R=0$, neural slots, stability \\& count)", "0", "—"),
        ("update_x_r15", "Linear Newton ($R=15$, neural count, exact $\\lambda(J)$)", "15", "—"),
        ("log_newton_exact_stab_r15", "Log-Space Relative Newton + Exact $\\lambda(J)$ (neural count)", "15", "—"),
        ("log_newton_keep_converged_r15", "All converged roots, no index check ($R=15$)", "15", "—"),
        ("brouwer_verified_r15", "+ Brouwer-Verified Slot Decoding (Ours $R=15$)", "15", "—"),
    ]
    tex_s1 += [
        "\\midrule",
        "\\multicolumn{8}{l}{\\textbf{Panel B: Zero-Retraining Decoding Ablation (Identical Weights: Ours Full, 3-Seed)}} \\\\", "\\midrule",
        "Decoder Variant & $R$ & Retrain & 6+6 (500) & SCC $10^*$ (500) & Krumsiek (2k) & Shin (2k) & Krum./Shin Prec. \\\\", "\\midrule",
    ]
    rows_dec = []
    for dk, dltx, r_s, rt_s in dec_rows:
        m6, m10, mk, ms = dec["test_6p6"][dk], dec["test_scc10"][dk], dec["racipe_krumsiek"][dk], dec["racipe_shin"][dk]
        p6 = f"{m6['count_exact']:.3f}/{m6['fp_hd']:.3f}/{m6['stable_acc']:.3f}"
        p10 = f"{m10['count_exact']:.3f}/{m10['fp_hd']:.3f}/{m10['stable_acc']:.3f}"
        pk = f"{mk['count_exact']:.3f}/{mk['fp_hd']:.3f}/{mk['stable_recall']:.3f}"
        ps = f"{ms['count_exact']:.3f}/{ms['fp_hd']:.3f}/{ms['stable_recall']:.3f}"
        pp = f"{mk['precision']:.3f}/{ms['precision']:.3f}"
        s6, s10, sk, ss, sp = (f"\\textbf{{{x}}}" for x in (p6, p10, pk, ps, pp)) if dk == "brouwer_verified_r15" else (p6, p10, pk, ps, pp)
        tex_s1.append(f"{dltx} & {r_s} & {rt_s} & {s6} & {s10} & {sk} & {ss} & {sp} \\\\")
        rows_dec.append({
            "method": dk, "R": r_s, "6p6": p6, "scc10": p10,
            "krumsiek2011": pk, "shin2025": ps, "precision": pp,
            "6p6_set": f"{m6['set_exact']:.3f}", "scc10_set": f"{m10['set_exact']:.3f}",
            "krumsiek2011_set": f"{mk['set_exact']:.3f}", "shin2025_set": f"{ms['set_exact']:.3f}",
        })
    tex_s1 += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    with open(RES_DIR / "tableS1_isolated_ablations.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_s1[0].keys()))
        w.writeheader()
        w.writerows(rows_s1)
    with open(RES_DIR / "tableS1_decoding_ablations.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_dec[0].keys()))
        w.writeheader()
        w.writerows(rows_dec)
    (RES_DIR / "tableS1_isolated_ablations.tex").write_text("\n".join(tex_s1) + "\n")
    print(f"wrote {RES_DIR / 'tableS1_isolated_ablations.csv'}, tableS1_decoding_ablations.csv and .tex", flush=True)

    # 4. Table S2: Full 3-Seed 0.25x From-Scratch Data Efficiency
    rep_fs = json.loads((R15_DIR / "from_scratch_3seed_bootstrap.json").read_text())
    sc_k_int = sc_steps // 1000
    fs_arms = [
        ("ours_uniform_n6_ens", "Ours (Uniform 1.0x Data, n<=6, 3-seed)", "Ours (Uniform $1.0\\times$, $n\\le 6$, 3-seed)",
         bud["n_a"], f"{int(round(bud['unif_steps_mean'])):,}/s", "—"),
        ("from_scratch_random_025x_ens", "From-Scratch 0.25x Random+IB (n<=8, 3-seed)", "From-Scratch $0.25\\times$ Random+IB ($n\\le 8$, 3-seed)",
         bud["n_rnd"], f"{int(round(bud['rnd_steps_mean'])):,}/s", f"{bud['rnd_train_s_mean']/60:.1f}m/s"),
        ("from_scratch_active_025x_seed0", "From-Scratch 0.25x Active+IB (n<=8, seed 0)", "From-Scratch $0.25\\times$ Active+IB ($n\\le 8$, s0)",
         bud["n_act"], f"{bud['act_steps_all'][0]:,} (+{sc_k_int}k)", f"{bud['act_train_s_all'][0]/60:.1f}m"),
        ("from_scratch_active_025x_ens", "Ours (From-Scratch 0.25x Active+IB, 3-seed)", "\\textbf{Ours (From-Scratch $0.25\\times$, 3-seed)}",
         bud["n_act"], f"{int(round(bud['act_steps_mean'])):,}/s (+{sc_k_int}k)", f"{bud['act_train_s_mean']/60:.1f}m/s"),
        ("ours_full_ens", "Ours (Full, 1.18x Data, 3-seed Ref.)", "Ours (Full, $1.18\\times$ Data, 3-seed Ref.)",
         bud["n_ft"], f"{int(round(bud['ft_total_steps_mean'])):,}/s", f"{bud['ft_train_s_mean']/60:.1f}m FT"),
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
                        "m1": f"{m[mks[0]]['val']:.4f}", "set_exact": f"{m['set_exact']['val']:.4f}",
                        "m2": f"{m[mks[1]]['val']:.4f}", "m3": f"{m[mks[2]]['val']:.4f}",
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
            if aid == "from_scratch_active_025x_ens":
                sg = _fs_sig(rep_fs[psrc][rk][gk]["ens025_vs_uniform1x_ens"],
                             rep_fs[psrc][rk][gk]["ens025_vs_random025_ens"], mk)
                if sg:
                    sg_tex = sg.replace("†", "\\dagger")
                    s = f"{s}$^{{{sg_tex}}}$"
            parts.append(s)
        return "/".join(parts)

    st_lo, st_hi = min(bud["act_steps_all"]), max(bud["act_steps_all"])
    tex_s2 = [
        "% Auto-generated by paper/figures.py. Full 3-seed 0.25x from-scratch efficiency study.",
        "\\begin{table*}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{2.6pt}",
        f"\\caption{{Full 3-seed from-scratch data-efficiency study (seeds~0, 1, 2). Strictly random initialization on ${bud['n_act']:,}$ systems (${bud['n_act']/bud['n_a']:.3f}\\times$ Corpus~A, ${bud['n_a']/bud['n_act']:.2f}\\times$ fewer solved systems) with ${st_lo:,}\\text{{--}}{st_hi:,}$ optimizer steps/seed plus ${sc_steps:,}$ shared active-scorer steps (matched 3-seed Random+IB uses InfoBatch and calibration tail: ${int(round(bud['rnd_steps_mean'])):,}$ steps/seed). $R=15$ applies identical Brouwer-Verified Log-Space Newton decoding to every arm. $^*$: 95\\% CI $>0$ vs.\\ Ours (Uniform $1.0\\times$, 3-seed); $^\\dagger$: 95\\% CI $>0$ vs.\\ $0.25\\times$ Random+IB (3-seed).}}",
        "\\label{tab:from_scratch}",
        "\\begin{tabular}{@{}lrrcccccc@{}}", "\\toprule",
        "\\multicolumn{9}{l}{\\textbf{Panel A: Synthetic Benchmarks} (Count / Position Recall / Stability, $R=0$ and $R=15$)} \\\\", "\\midrule",
        "Method & Systems & Steps & Train & 6+6 & Unseen & DAGs & Pairs ($n{=}7,8$) & SCC $9\\text{--}10^*$ \\\\", "\\midrule",
    ]
    for R in (0, 15):
        r_lbl = " (Pure ML)" if R == 0 else " (Brouwer-Verified Log-Newton)"
        tex_s2.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{$R = {R}${r_lbl}}}}} \\\\")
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
        "\\multicolumn{9}{l}{\\textbf{Panel B: Zero-Shot Biological Transfer} (Real GRNs: Count/PosRec/Stab; RACIPE: Count/Recall/Stable Recall, $R=0$ \\& $R=15$)} \\\\", "\\midrule",
        "Method & Systems & GPU Time & GRN All & GRN $2\\text{--}6$ & GRN $7\\text{--}10$ & GRN $9\\text{--}10^*$ & RACIPE Pooled & RACIPE Shin \\\\", "\\midrule",
    ]
    for R in (0, 15):
        r_lbl = " (Pure ML)" if R == 0 else " (Brouwer-Verified Log-Newton)"
        tex_s2.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{$R = {R}${r_lbl}}}}} \\\\")
        for idx, (aid, _, ltx, n_sys, _, wall) in enumerate(fs_arms):
            if idx == 4:
                tex_s2.append("\\cmidrule(lr){1-9}")
            cg = [fmt_fs("real_grn", "paired_real_grn", R, gk, aid, ("count", "fp_hd", "stab_acc"))
                  for gk in ("real_all", "real_scc_2_6", "real_scc_7_10", "real_scc_9_10")]
            cr = [fmt_fs("racipe", "paired_racipe", R, gk, aid, ("count", "recall", "stable_recall"))
                  for gk in ("pooled_all", "shin2025")]
            tex_s2.append(f"{ltx} & {n_sys:,} & {wall} & " + " & ".join(cg + cr) + " \\\\")
        if R == 0:
            tex_s2.append("\\midrule")
    tex_s2 += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (RES_DIR / "tableS2_from_scratch_efficiency.tex").write_text("\n".join(tex_s2) + "\n")
    print(f"wrote {RES_DIR / 'tableS2_from_scratch_efficiency.csv'} and .tex", flush=True)

    # 5. Table S3: Interleaved GPU Latency & Accuracy Pareto + Learn-then-Test Deferral
    par = json.loads((EXT_DIR / "latency_pareto.json").read_text())["stats"]
    sel = json.loads((R15_DIR / "select_ltt_full.json").read_text())
    m_order = [
        ("ours_1s_r0", "Ours (1-seed, R=0)", "Ours (1-seed, $R{=}0$)"),
        ("ours_1s_r15", "Ours (1-seed, R=15)", "Ours (1-seed, $R{=}15$)"),
        ("ours_3s_r0", "Ours (3-seed, R=0)", "Ours (3-seed, $R{=}0$)"),
        ("ours_3s_r15", "Ours (3-seed, R=15)", "Ours (3-seed, $R{=}15$)"),
        ("log_newton_whole_16", "Rnd Log-Newton Whole (16s)", "Rnd Log-Newton Whole (16s, 15st)"),
        ("log_newton_dag_16", "Rnd Log-Newton DAG (16s)", "Rnd Log-Newton DAG (16s, 15st)"),
        ("log_newton_dag_16_s30", "Rnd Log-Newton DAG (16s, 30st)", "Rnd Log-Newton DAG (16s, 30st)"),
        ("log_newton_dag_16_s60", "Rnd Log-Newton DAG (16s, 60st)", "Rnd Log-Newton DAG (16s, 60st)"),
        ("log_newton_dag_16_s200", "Rnd Log-Newton DAG (16s, 200st)", "Rnd Log-Newton DAG (16s, 200st)"),
        ("log_newton_dag_64", "Rnd Log-Newton DAG (64s)", "Rnd Log-Newton DAG (64s, 15st)"),
        ("log_newton_dag_64_s30", "Rnd Log-Newton DAG (64s, 30st)", "Rnd Log-Newton DAG (64s, 30st)"),
        ("log_newton_dag_64_s60", "Rnd Log-Newton DAG (64s, 60st)", "Rnd Log-Newton DAG (64s, 60st)"),
        ("log_newton_dag_64_s200", "Rnd Log-Newton DAG (64s, 200st)", "Rnd Log-Newton DAG (64s, 200st)"),
        ("ode_32ic", "ODE Integration (32-IC)", "ODE Integration (32-IC)"),
        ("gpu_newton_dag_full", "GPU Newton (DAG Full)", "GPU Newton (DAG Full)"),
    ]
    t_list = [
        ("test_3p3", "3+3"), ("test_4p4", "4+4"), ("test_5p5", "5+5"),
        ("test_6p6", "6+6"), ("test_dag_diamond3333", "Diamond"), ("racipe_shin", "RACIPE Shin"),
    ]
    rows_s3 = []
    for tk, tlbl in t_list:
        for mk, disp, _ in m_order:
            s = par[tk][mk]
            rows_s3.append({
                "benchmark": tlbl, "method": disp,
                "median_ms": f"{s['median_ms']:.2f}", "mean_ms": f"{s['mean_ms']:.2f}",
                "count_exact": f"{s['count_exact']:.3f}", "set_exact": f"{s['set_exact']:.3f}",
                "fp_hd": f"{s['fp_hd']:.3f}",
                "stable_acc": f"{s['stable_acc']:.3f}", "stable_recall": f"{s['stable_recall']:.3f}",
                "k3_count_exact": f"{s['k3_count_exact']:.3f}", "k3_set_exact": f"{s['k3_set_exact']:.3f}",
                "k3_fp_hd": f"{s['k3_fp_hd']:.3f}",
            })
    with open(RES_DIR / "tableS3_latency_deferral.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_s3[0].keys()))
        w.writeheader()
        w.writerows(rows_s3)

    tex_s3 = [
        "% Auto-generated by paper/figures.py. Interleaved GPU Pareto latency and Learn-then-Test selective deferral.",
        "\\begin{table*}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{3.0pt}",
        "\\caption{Interleaved single-case GPU latency (median~ms / Count Exact) on an idle RTX~4090 across 100 cases/shape (Panel~A, including 15--200-step Random Log-Newton DAG sweep) and Learn-then-Test selective deferral at $\\delta=0.10$ (Panel~B).}",
        "\\label{tab:latency_deferral}",
        "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
        "\\multicolumn{7}{l}{\\textbf{Panel A: Interleaved Single-Case GPU Latency (ms) / Count Exact (100 Cases per Shape)}} \\\\", "\\midrule",
        "Method & 3+3 (6g) & 4+4 (8g) & 5+5 (10g) & 6+6 (12g) & Diamond (12g) & RACIPE Shin (15g) \\\\", "\\midrule",
    ]
    for idx, (mk, _, ltx) in enumerate(m_order):
        if idx == 4:
            tex_s3.append("\\cmidrule(lr){1-7}")
        cells = [f"{par[tk][mk]['median_ms']:.1f} / {par[tk][mk]['count_exact']:.2f}" for tk, _ in t_list]
        tex_s3.append(f"{ltx} & " + " & ".join(cells) + " \\\\")
    tex_s3 += [
        "\\midrule",
        "\\multicolumn{7}{l}{\\textbf{Panel B: Learn-then-Test Selective Deferral ($\\delta=0.10$; Unseen Coverage / Empirical Risk)}} \\\\", "\\midrule",
        "Method (3-seed) & $R$ & $\\alpha=0.05$ & $\\alpha=0.10$ & $\\alpha=0.15$ & $\\alpha=0.20$ & AURC (Tr / Un) \\\\", "\\midrule",
    ]
    for rk in ("0", "15"):
        for ak, ltx in (
            ("ours_uniform_n6", "Ours (Uniform $1.0\\times$, $n\\le 6$)"),
            ("from_scratch_random_025x_ens", "From-Scratch $0.25\\times$ Random+IB"),
            ("from_scratch_active_025x_ens", "Ours (From-Scratch $0.25\\times$)"),
            ("ours_full", "Ours (Full: + $L_\\infty$ \\& Rel-ODE)"),
        ):
            cols = [f"{sel['ltt'][ak][rk][a]['pool_unseen']['cov']:.3f} / {sel['ltt'][ak][rk][a]['pool_unseen']['risk']:.3f}"
                    for a in ("0.05", "0.10", "0.15", "0.20")]
            au_t = sel["aurc"][ak][rk]["train"]["aurc"]
            au_u = sel["aurc"][ak][rk]["unseen"]["aurc"]
            tex_s3.append(f"{ltx} & {rk} & " + " & ".join(cols) + f" & {au_t:.4f} / {au_u:.4f} \\\\")
        if rk == "0":
            tex_s3.append("\\cmidrule(lr){1-7}")
    tex_s3 += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (RES_DIR / "tableS3_latency_deferral.tex").write_text("\n".join(tex_s3) + "\n")
    print(f"wrote {RES_DIR / 'tableS3_latency_deferral.csv'} and .tex", flush=True)


def main():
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
