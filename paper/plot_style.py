"""Shared Nature/Science publication style, color palette, model nomenclature, and cached data loaders.

Every standalone figure script (paper/fig2_compositional.py .. paper/figS5_ablations_ops_summary.py) imports this
module so font family, sizing, panel lettering (bold uppercase A, B, C...), color palette, line weights,
margins, and model display names remain 100% identical across the entire manuscript.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
for _p in (REPO / "src", REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analysis  # noqa: E402

FIG_DIR = REPO / "paper" / "figures"
RES_DIR = REPO / "paper" / "results"
EVAL_FINAL = REPO / "logs" / "eval_final"
R15_DIR = EVAL_FINAL / "r15_verified"
EXT_DIR = EVAL_FINAL / "external"
BIO_DIR = REPO / "logs" / "validation" / "bio_validation_full"

MM = 1.0 / 25.4
FULL_W = 180.0 * MM      # Standard Nature double-column figure width (180 mm)

# ---------------------------------------------------------------------------
# Unified Nature Editorial Palette (restraint-first, colorblind-safe, zero AI neon)
# ---------------------------------------------------------------------------
WHITE = "#FFFFFF"
INK = "#111827"           # Primary text & panel letters
INK2 = "#4B5563"          # Secondary text & muted labels
SPINE = "#262626"         # Axis lines & ticks
RULE = "#CBD5E1"          # Subtle divider / reference line
GRID = "#EFEFEF"          # Whisper-soft horizontal/vertical guide
SHADE = "#F3F5F8"         # Cool neutral band for strictly unseen sizes
SHADE_DEEP = "#E9EEF5"    # Slightly deeper band for beyond-Nmax (11*-14*)
MIST = "#F7F9FB"          # Ultra-light card / wash fill

# CoFix-GRN family (authoritative cool Oxford navy / steel-blue tonal progression)
C_COFIX = "#1F4E79"       # CoFix-GRN (primary: Deep Oxford Navy)
C_COFIX_LT = "#E6EFF7"    # Whisper-soft navy tint
C_COFIX_MD = "#5B8DB8"    # Mid steel-blue
C_NEURAL = "#6BA3D6"      # CoFix-GRN (neural only, R=0): Clean Steel Sky Blue
C_SCRATCH = "#3B7A8C"     # CoFix-GRN (0.25x data): Slate Petrol Blue
C_UNIF = "#8FB6D9"        # Uniform n<=6 baseline: Pale Slate Blue

# External baselines (refined desaturated editorial hues — zero neon green/orange)
C_RAND16 = "#B83A2D"      # Random Newton (DAG, 16 seeds) & unstable saddles: Muted Crimson
C_RAND16_LT = "#F9EAE8"   # Whisper-soft crimson tint
C_RAND16_MD = "#D67A70"   # Soft crimson accent
C_RAND64 = "#6D597A"      # Random Newton (DAG, 64 seeds): Muted Plum
C_RANDW = "#B57B84"       # Random Newton (whole, 16 seeds): Dusty Rose
C_ODE = "#B58938"         # ODE integration (32 ICs): Muted Bronze / Ochre
C_WHOLE = "#3F454F"       # Whole-network GNN: Dark Graphite
C_MLP = "#9CA3AF"         # Compositional MLP: Cool Mid-Gray
C_EXHAUST = "#111827"     # Multi-round Newton (DAG): Near-Black
C_KRAW = "#0F766E"        # Interval Krawczyk (DAG, 100% certified): Deep Pine Teal
C_RAND512 = "#4C1D95"     # Random Newton (DAG, 128-512s sweep): Deep Indigo Plum

# Secondary ablation tones (harmonized with the navy/plum/crimson family)
C_NOCNT = "#A07A8C"       # Without count head: Muted Mauve
C_ACT6 = "#3E6B99"        # + Active & InfoBatch (n<=6): Slate Navy
C_ACT8 = "#6D597A"        # + Active n<=8 & calib: Muted Plum
C_RAND_CTRL = "#B58938"   # Matched random control: Muted Bronze

# Clean, immediately intuitive display names
NAMES = {
    "cofix": "CoFix (NN + Newton)",
    "cofix_short": "CoFix",
    "cofix_r0": "CoFix (NN)",
    "cofix_025": "CoFix (25% data)",
    "cofix_025_r0": "CoFix (25% data, NN)",
    "cofix_1s": "CoFix (1-seed, All conv.)",
    "cofix_1s_par": "CoFix (1-seed, +parity)",
    "cofix_1s_r0": "CoFix (1-seed, NN)",
    "cofix_3s_ac": "CoFix (3-seed, All conv.)",
    "cofix_unif": "Base uniform (n ≤ 6)",
    "rand_025": "25% random data",
    "rand_dag16": "Random Newton (DAG, 16s)",
    "rand_dag64": "Random Newton (DAG, 64s)",
    "rand_dag64_200": "Random Newton (DAG, 64s, 200 st)",
    "rand_dag512": "Random Newton (DAG, 16–512s)",
    "rand_whole16": "Random Newton (whole, 16s)",
    "exhaustive": "Multi-round Newton (DAG)",
    "krawczyk": "Interval Krawczyk (DAG)",
    "whole_gnn": "Whole-net GNN (NN)",
    "whole_gnn_r15": "Whole-net GNN + Newton (32s)",
    "mlp": "Compositional MLP",
    "ode": "ODE solver (32 ICs)",
    "always1": "Always-1 prior",
}

METRICS = [
    ("count", "Exact count accuracy"),
    ("fp_hd", "Position recall"),
    ("stab_acc", "Stability accuracy"),
]

N_BOOT = 10000
BOOT_SEED = 0


def set_nature_style():
    """Apply uniform Nature/Science publication matplotlib defaults."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "mathtext.cal": "Liberation Sans:italic",
        "font.size": 6.5,
        "axes.titlesize": 6.8,
        "axes.titleweight": "normal",
        "axes.titlepad": 3.5,
        "axes.labelsize": 6.3,
        "axes.labelpad": 2.5,
        "xtick.labelsize": 5.6,
        "ytick.labelsize": 5.6,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "legend.fontsize": 5.5,
        "axes.linewidth": 0.55,
        "axes.edgecolor": SPINE,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": SPINE,
        "ytick.color": SPINE,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.minor.size": 1.4,
        "ytick.minor.size": 1.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 0.9,
        "legend.borderaxespad": 0.2,
    })


def style_ax(ax, grid_axis="y"):
    """Minimalist Nature axis styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.45, zorder=0)
    ax.set_axisbelow(True)


def panel_letter(ax, letter, x=-0.16, y=1.13, fontsize=8.5):
    """Place a crisp bold uppercase panel letter (A, B, C...) at top-left of an axes."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=fontsize,
            fontweight="bold", va="top", ha="left", color=INK)


def save_fig(fig, stem):
    """Save vector PDF and 300-DPI PNG with minimal whitespace padding."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / stem
    fig.savefig(f"{out}.pdf", bbox_inches="tight", pad_inches=0.025)
    fig.savefig(f"{out}.png", dpi=300, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(f"wrote {out}.pdf and .png", flush=True)


# ---------------------------------------------------------------------------
# Benchmark Groups & Directory Maps
# ---------------------------------------------------------------------------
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


_REAL_ARR_CACHE = {}
_REAL_BOOT_CACHE = {}
_RAC_ARR_CACHE = {}
_RAC_BOOT_CACHE = {}


def load_real_arrays(arm_tag, R, names):
    ck = (arm_tag, R, tuple(names))
    if ck not in _REAL_ARR_CACHE:
        cols = analysis.BOOT_FIELDS
        d = _real_dir(arm_tag, R)
        out = {k: [] for k in cols}
        for nm in names:
            with open(d / f"{nm}.csv", newline="") as fh:
                for r in csv.DictReader(fh):
                    for k in cols:
                        out[k].append(float(r[k]))
        _REAL_ARR_CACHE[ck] = {k: np.array(v, dtype=np.float64) for k, v in out.items()}
    return _REAL_ARR_CACHE[ck]


def boot_real(da, db=None):
    ck = (id(da), id(db) if db is not None else None)
    if ck in _REAL_BOOT_CACHE:
        return _REAL_BOOT_CACHE[ck]
    mks = ("count", "set_exact", "fp_hd", "stab_acc")
    if db is None:
        pts, reps = analysis.bootstrap([da], N_BOOT, np.random.default_rng(BOOT_SEED))
        res = {mk: (float(pts[0][mk]), *map(float, np.percentile(reps[0][mk], [2.5, 97.5]))) for mk in mks}
    else:
        assert np.array_equal(da["n_gt"], db["n_gt"])
        pts, reps = analysis.bootstrap([da, db], N_BOOT, np.random.default_rng(BOOT_SEED))
        res = {mk: (float(pts[0][mk] - pts[1][mk]), *map(float, np.percentile(reps[0][mk] - reps[1][mk], [2.5, 97.5])))
               for mk in mks}
    _REAL_BOOT_CACHE[ck] = res
    return res


def _racipe_dir(arm_tag, subset, R):
    if arm_tag in ("compositional_mlp", "ode_32ic") or arm_tag.startswith("log_newton_dag_"):
        return EXT_DIR / f"racipe/{arm_tag}_{subset}_r{R}"
    base = R15_DIR if R > 0 else EVAL_FINAL
    return base / f"bio_ops/racipe/{arm_tag}_{subset}_r{R}"


def load_racipe_arrays(arm_tag, subset, R, nets):
    ck = (arm_tag, subset, R, tuple(nets))
    if ck not in _RAC_ARR_CACHE:
        d_root = _racipe_dir(arm_tag, subset, R)
        cols = ("count_exact", "set_exact", "fp_hits", "n_gt", "n_pred",
                "stable_hits", "stable_gt", "stable_pred", "pattern_hits", "patterns")
        out = {k: [] for k in cols}
        for net in nets:
            with open(d_root / f"{net}.csv", newline="") as fh:
                for r in csv.DictReader(fh):
                    for k in cols:
                        out[k].append(float(r[k]))
        _RAC_ARR_CACHE[ck] = {k: np.array(v, dtype=np.float64) for k, v in out.items()}
    return _RAC_ARR_CACHE[ck]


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
    ck = (id(da), id(db) if db is not None else None)
    if ck in _RAC_BOOT_CACHE:
        return _RAC_BOOT_CACHE[ck]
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
    _RAC_BOOT_CACHE[ck] = out
    return out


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
