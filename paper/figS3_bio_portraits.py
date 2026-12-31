"""SI Figure S3: Projected phase portraits of large biological feedback cores (7 to 14 genes)
with each core's signed regulatory network diagram on the left:
  [Core GRN] | Ground truth | Random Newton (16s) | CoFix (NN) | CoFix (NN + Newton).

  A  Colorectal 7-gene core (case 273, 9 fixed points: 4 stable, 5 saddles) — CoFix 9/9
  B  Colorectal 7-gene core (case 1249, 7 fixed points: 4 stable, 3 saddles) — CoFix 7/7
  C  Myeloid 8-gene core (case 1415, 7 fixed points: 3 stable, 4 saddles) — CoFix 7/7
  D  FLT3-ITD AML signaling 14-gene core (Biodivine bbm272, zero-shot n=14* > N_max, 5 FPs) — CoFix 5/5

Usage:
    PYTHONPATH=$REPO python paper/figS3_bio_portraits.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper"))
sys.path.insert(0, str(REPO / "src" / "validation" / "scripts"))

import baselines  # noqa: E402
import generate  # noqa: E402
import plot_style as ps  # noqa: E402
import fig6_bio_mechanistic as f6  # noqa: E402
import phase_portraits as pp  # noqa: E402
import portraits as pt  # noqa: E402
import real_grn  # noqa: E402
import validate  # noqa: E402
from assemble import decompose_grn, infer_scc_batch  # noqa: E402
from data import CASE_KEYS  # noqa: E402
from evaluate import seeded_generator  # noqa: E402
from network import torch_device  # noqa: E402


# Exact intra-SCC signed network layouts matching Fig. 6A/E editorial styling
CORE_SPECS = {
    "shin7": {
        "title": "7-gene core GRN",
        "label": {},
        "pos": {
            "NFIL3": (0.48, 0.96), "DDIT3": (0.14, 0.78), "JUN": (0.50, 0.60),
            "FOXO3": (0.86, 0.56), "KLF5": (0.50, 0.26), "RELB": (0.86, 0.12),
            "FOSL2": (0.14, 0.12),
        },
        "edges": [
            ("DDIT3", "DDIT3", 1), ("JUN", "DDIT3", 1), ("KLF5", "DDIT3", 1),
            ("KLF5", "FOSL2", 1), ("FOXO3", "FOXO3", 1), ("JUN", "FOXO3", 1),
            ("DDIT3", "JUN", 1), ("FOXO3", "JUN", 1), ("KLF5", "JUN", 1), ("NFIL3", "JUN", 1),
            ("FOSL2", "KLF5", 1), ("FOXO3", "KLF5", 1), ("JUN", "KLF5", 1), ("RELB", "KLF5", 1),
            ("DDIT3", "NFIL3", 1), ("JUN", "NFIL3", 1), ("KLF5", "RELB", 1), ("RELB", "RELB", 1),
        ],
        "fontsize": 4.0,
    },
    "myeloid8": {
        "title": "8-gene core GRN",
        "label": {
            "Cebpa": r"C/EBP$\alpha$", "EKLF": "EKLF", "Fli1": "Fli-1",
            "Fog1": "FOG-1", "Gata1": "GATA-1", "Gata2": "GATA-2",
            "Pu1": "PU.1", "SCL": "SCL",
        },
        "pos": {
            "Fog1": (0.28, 0.96), "Gata2": (0.76, 0.96),
            "Gata1": (0.14, 0.66), "Pu1": (0.76, 0.66),
            "Fli1": (0.04, 0.36), "SCL": (0.38, 0.36),
            "EKLF": (0.14, 0.06), "Cebpa": (0.76, 0.06),
        },
        "edges": [
            ("Cebpa", "Cebpa", 1), ("Fog1", "Cebpa", -1), ("Gata1", "Cebpa", -1), ("SCL", "Cebpa", -1),
            ("Fli1", "EKLF", -1), ("Gata1", "EKLF", 1), ("EKLF", "Fli1", -1), ("Gata1", "Fli1", 1),
            ("Gata1", "Fog1", 1), ("Fli1", "Gata1", 1), ("Gata1", "Gata1", 1), ("Gata2", "Gata1", 1),
            ("Pu1", "Gata1", -1), ("Fog1", "Gata2", -1), ("Gata1", "Gata2", -1), ("Gata2", "Gata2", 1),
            ("Pu1", "Gata2", -1), ("Cebpa", "Pu1", 1), ("Gata1", "Pu1", -1), ("Gata2", "Pu1", -1),
            ("Pu1", "Pu1", 1), ("Gata1", "SCL", 1), ("Pu1", "SCL", -1),
        ],
        "fontsize": 3.9,
    },
    "aml14": {
        "title": "14-gene AML core GRN",
        "label": {"RPS6KB1": "S6K1"},
        "pos": {
            "INSR": (0.48, 0.96), "SHC1": (0.14, 0.86), "IRS1": (0.82, 0.86),
            "MAPK1": (0.04, 0.60), "GRB2": (0.42, 0.72), "CBL": (0.72, 0.64), "PIK3CA": (0.94, 0.50),
            "STAT3": (0.14, 0.34), "MAPK14": (0.48, 0.42), "GSK3A": (0.84, 0.26),
            "MTOR": (0.12, 0.06), "RPS6KB1": (0.44, 0.14), "AKT1": (0.64, 0.04), "CREB1": (0.92, 0.06),
        },
        "edges": [
            ("AKT1", "CREB1", 1), ("CBL", "PIK3CA", -1), ("CREB1", "GSK3A", 1),
            ("GRB2", "CBL", 1), ("GRB2", "PIK3CA", 1), ("GSK3A", "AKT1", -1),
            ("GSK3A", "INSR", 1), ("INSR", "CBL", 1), ("INSR", "IRS1", 1),
            ("INSR", "PIK3CA", 1), ("INSR", "SHC1", 1), ("IRS1", "GRB2", 1),
            ("IRS1", "PIK3CA", 1), ("MAPK1", "STAT3", 1), ("MAPK14", "CREB1", 1),
            ("MAPK14", "STAT3", 1), ("MTOR", "AKT1", 1), ("MTOR", "STAT3", 1),
            ("PIK3CA", "GSK3A", 1), ("PIK3CA", "MAPK14", -1), ("RPS6KB1", "MAPK14", -1),
            ("SHC1", "GRB2", 1), ("SHC1", "MAPK1", 1), ("STAT3", "MTOR", 1),
            ("STAT3", "RPS6KB1", 1),
        ],
        "fontsize": 3.45,
    },
}


def draw_core_grn(ax, spec):
    """Draw a compact signed GRN core diagram in unified Fig. 6 editorial style."""
    pos = spec["pos"]
    lab = spec["label"]
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    dx = max(xs) - min(xs)
    dy = max(ys) - min(ys)
    P = {g: ((x - min(xs)) / dx, (y - min(ys)) / dy) for g, (x, y) in pos.items()}

    pairs = {(s, t) for s, t, _ in spec["edges"]}
    for s, t, sign in spec["edges"]:
        col = ps.SPINE if sign > 0 else ps.C_RAND16
        p1, p2 = P[s], P[t]
        if s == t:
            arr = FancyArrowPatch(
                (p1[0] - 0.036, p1[1] + 0.048), (p1[0] + 0.036, p1[1] + 0.048),
                connectionstyle="arc3,rad=-1.65",
                arrowstyle="-|>,head_length=1.9,head_width=1.05" if sign > 0 else "|-|,widthA=0,widthB=1.4",
                color=col, lw=0.44, zorder=2,
            )
            ax.add_patch(arr)
        else:
            rad = 0.16 if (t, s) in pairs else 0.05
            dist = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            sh = 4.6 if dist < 0.32 else 6.4
            style = "-|>,head_length=1.9,head_width=1.05" if sign > 0 else "|-|,widthA=0,widthB=1.45"
            arr = FancyArrowPatch(
                p1, p2, connectionstyle=f"arc3,rad={rad}",
                arrowstyle=style, color=col, lw=0.46, shrinkA=sh, shrinkB=sh + 0.5, zorder=2,
            )
            ax.add_patch(arr)

    fs = spec["fontsize"]
    for g, (x, y) in P.items():
        ax.text(x, y, lab.get(g, g), ha="center", va="center", fontsize=fs, color=ps.INK, zorder=5,
                bbox=dict(boxstyle="round,pad=0.13,rounding_size=0.15", fc=ps.WHITE, ec=ps.SPINE, lw=0.38))

    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(-0.12, 1.16)
    ax.axis("off")
    ax.set_title(spec["title"], loc="left", fontsize=4.85, pad=3.0)


def load_biodivine_large_call(model_dir_name, draw_idx, pipe, device, tol=0.1, param_seed=123, rnd_seed=0):
    """Load an exact Biodivine biological SCC (n = 12..14), certify via Krawczyk, and run all 3 solvers."""
    rng = np.random.default_rng(param_seed)
    bnet = REPO / "work/real/sources/bbm/models" / model_dir_name / "model.bnet"
    order, funcs = real_grn.parse_bnet(bnet.read_text())
    adj, _, _, _ = real_grn.network_from_bnet(order, funcs, rng)
    n = len(order)
    dummy = [adj.astype(np.float64), np.ones(n), np.ones(n), np.ones((n, n)), np.ones((n, n)), np.ones((n, n))]
    dag0 = decompose_grn(*dummy)
    scc0 = max(dag0.sccs, key=lambda s: s.n)
    sign = scc0.adj_intra.astype(np.int8)
    genes = [order[i].replace("v_", "") for i in scc0.genes]
    ns = scc0.n

    par = generate.sample_params(1, np.repeat(sign[None], 100, axis=0), rng)
    case = [par[k][draw_idx].astype(np.float64) for k in CASE_KEYS]
    gt, gst, ok = pt.certified([case], device)[0]
    assert ok, f"Interval certification failed for {model_dir_name} draw {draw_idx}"

    scc = decompose_grn(*case).sccs[0]
    u = np.ones(ns, dtype=np.float64)
    gen = seeded_generator(device, rnd_seed)
    rnd_pts = baselines.random_log_newton_batch(
        (scc.P * u)[None], scc.K[None], scc.adj_intra[None], scc.T[None], scc.nh[None], scc.F[None],
        budget=16, steps=15, gen=gen, device=device,
    )[0]
    raw_pts = infer_scc_batch(scc, u[None], pipe.model, device, 0,
                              verify_brouwer=False, keep_converged=False, log_update=True)[0]
    gnn_pts = infer_scc_batch(scc, u[None], pipe.model, device, 15,
                              verify_brouwer=True, keep_converged=False, log_update=True)[0]

    rnd, rnd_st = pp.as_arrays([(x, st) for x, st, _ in rnd_pts], ns)
    raw, raw_st = pp.as_arrays(raw_pts, ns)
    gnn, gnn_st = pp.as_arrays(gnn_pts, ns)
    nf, _, _ = pp.outcome(rnd, rnd_st, gt, gst, tol)
    rf, _, _ = pp.outcome(raw, raw_st, gt, gst, tol)
    gf, _, _ = pp.outcome(gnn, gnn_st, gt, gst, tol)
    return {
        "scc": scc, "u": u, "gt": gt, "gst": gst,
        "rnd": rnd, "rnd_st": rnd_st, "rnd_found": nf,
        "raw": raw, "raw_st": raw_st, "raw_found": rf,
        "gnn": gnn, "gnn_st": gnn_st, "gnn_found": gf,
    }, genes


def main():
    ps.set_nature_style()
    device = torch_device(False)
    pipe = validate.real_grn.RealPipeline(f6.CKPTS, device, 15, 20000, verify_brouwer=True,
                                          keep_converged=False, log_update=True)

    fig = plt.figure(figsize=(ps.FULL_W, 182.0 * ps.MM))
    gs = GridSpec(
        4, 1, figure=fig,
        hspace=0.50,
        left=0.018, right=0.990, top=0.946, bottom=0.070,
    )

    racipe_rows = [
        ("A", "Colorectal 7-gene core (case 273)", "shin7", "all", "shin2025", 273, "largest",
         ps.BIO_DIR / "phase_portraits_v2/shin2025/scc7/success/shin2025_7gene_success_case273/summary.json"),
        ("B", "Colorectal 7-gene core (case 1249)", "shin7", "all", "shin2025", 1249, "largest", None),
        ("C", "Myeloid 8-gene core (case 1415)", "myeloid8", "all", "krumsiek2011", 1415, "largest", None),
    ]
    for r_idx, (letter, row_hdr, grn_key, subset, net, case_idx, scc_mode, sum_path) in enumerate(racipe_rows):
        gs_r = gs[r_idx].subgridspec(1, 6, width_ratios=[1.22, 0.25, 1.0, 1.0, 1.0, 1.0], wspace=0.065)
        ax_grn = fig.add_subplot(gs_r[0, 0])
        draw_core_grn(ax_grn, CORE_SPECS[grn_key])
        axes = [fig.add_subplot(gs_r[0, i + 2]) for i in range(4)]
        call, genes = f6.load_portrait_call(subset, net, case_idx, scc_mode, pipe, device, tol=0.1,
                                            summary_path=sum_path, rnd_seed=0)
        f6.render_portrait_row(fig, axes, call, genes, device, tol=0.1, xlabel_pad=0.021)
        for ax, ttl in zip(axes, [
            f"Ground truth ({len(call['gt'])} FPs)",
            f"Random Newton (16s): {call['rnd_found']}/{len(call['gt'])}",
            f"CoFix (NN): {call['raw_found']}/{len(call['gt'])}",
            f"CoFix (NN + Newton): {call['gnn_found']}/{len(call['gt'])}",
        ]):
            ax.set_title(ttl, loc="left", fontsize=4.75, pad=3.0)
            ax.tick_params(axis="both", labelsize=4.5)
        axes[0].set_ylabel(axes[0].get_ylabel(), fontsize=4.55)
        ps.panel_letter(ax_grn, letter, x=-0.04, y=1.18)
        posg = ax_grn.get_position()
        fig.text(posg.x0 + 0.025, posg.y1 + 0.024, row_hdr, fontsize=5.65, fontweight="bold",
                 color=ps.C_COFIX, ha="left", va="bottom")

    # Panel D: 14-gene FLT3-ITD AML signaling core (Biodivine bbm272, zero-shot beyond N_max = 10)
    gs_d = gs[3].subgridspec(1, 6, width_ratios=[1.22, 0.25, 1.0, 1.0, 1.0, 1.0], wspace=0.065)
    ax_grn_d = fig.add_subplot(gs_d[0, 0])
    draw_core_grn(ax_grn_d, CORE_SPECS["aml14"])
    axes_d = [fig.add_subplot(gs_d[0, i + 2]) for i in range(4)]
    call_d, genes_d = load_biodivine_large_call(
        "[id-272]__[var-25]__[in-5]__[FLT3-ITD-AML-SIGNALING]", 3, pipe, device, tol=0.1, param_seed=123, rnd_seed=0
    )
    f6.render_portrait_row(fig, axes_d, call_d, genes_d, device, tol=0.1, xlabel_pad=0.021)
    for ax, ttl in zip(axes_d, [
        f"Ground truth ({len(call_d['gt'])} FPs)",
        f"Random Newton (16s): {call_d['rnd_found']}/{len(call_d['gt'])}",
        f"CoFix (NN): {call_d['raw_found']}/{len(call_d['gt'])}",
        f"CoFix (NN + Newton): {call_d['gnn_found']}/{len(call_d['gt'])}",
    ]):
        ax.set_title(ttl, loc="left", fontsize=4.75, pad=3.0)
        ax.tick_params(axis="both", labelsize=4.5)
    axes_d[0].set_ylabel(axes_d[0].get_ylabel(), fontsize=4.55)
    ps.panel_letter(ax_grn_d, "D", x=-0.04, y=1.18)
    posd = ax_grn_d.get_position()
    fig.text(posd.x0 + 0.025, posd.y1 + 0.024,
             r"FLT3-ITD AML signaling 14-gene core (Biodivine bbm272, zero-shot $n = 14^* > N_{\max}$)",
             fontsize=5.65, fontweight="bold", color=ps.C_COFIX, ha="left", va="bottom")

    bot_leg = [
        Line2D([0], [0], color=ps.SPINE, lw=0.8, marker=">", markersize=3.5, label="Activation"),
        Line2D([0], [0], color=ps.C_RAND16, lw=0.8, marker="|", markersize=4.5, label="Repression"),
        Line2D([], [], ls="", marker="o", mfc=ps.INK, mec="white", ms=4.8, label="Stable (true)"),
        Line2D([], [], ls="", marker="o", mfc="white", mec=ps.INK, mew=1.0, ms=4.5, label="Unstable (true)"),
        Line2D([], [], ls="", marker="o", mfc=ps.C_COFIX, mec="white", ms=4.8, label="Predicted (matched)"),
        Line2D([], [], ls="", marker="x", color=ps.C_RAND16, mew=1.1, ms=4.5, label="Predicted (unmatched)"),
        Line2D([], [], ls="", marker="o", mfc="#B8C2CC", mec="white", ms=4.5, label="True (missed)"),
        Line2D([], [], color="#C8D0D8", lw=0.8, label="Reference flow"),
    ]
    fig.legend(handles=bot_leg, loc="lower center", bbox_to_anchor=(0.51, 0.004), ncol=4, fontsize=5.1)
    ps.save_fig(fig, "figS3_bio_portraits")


if __name__ == "__main__":
    main()
