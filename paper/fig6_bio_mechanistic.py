"""Figure 6: Mechanistic per-module dissection and phase portraits of two biological cell-fate
switches (Myeloid differentiation, 11 genes; Colorectal tumorigenesis reversion, 15 genes),
rendered natively in unified Nature Matplotlib style (Panels A-H).

  A, E  Functional signed regulatory graphs (Navy activation arrows, Crimson repression T-bars)
  B, F  Fixed-point recall vs. true fixed-point multiplicity per SCC call (0.1-dec tolerance)
  C, G  Fixed-point recall per individual SCC and across the composed whole network
  D     Projected 8-gene Myeloid switch phase portrait (case 822, 7 fixed points):
        Ground truth | Random Newton (16s) | CoFix-GRN (neural) | CoFix-GRN
  H     Exact 2-D Colorectal {SREBF1, YY1} switch phase portrait (case 986, 5 fixed points):
        Ground truth | Random Newton (16s) | CoFix-GRN (neural) | CoFix-GRN

Usage:
    PYTHONPATH=$REPO python paper/fig6_bio_mechanistic.py
"""
import itertools
import json
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper"))
sys.path.insert(0, str(REPO / "src" / "validation" / "scripts"))

import baselines  # noqa: E402
import plot_style as ps  # noqa: E402
import phase_portraits as pp  # noqa: E402
import portraits as pt  # noqa: E402
import validate  # noqa: E402
from assemble import decompose_grn, infer_scc_batch  # noqa: E402
from data import CASE_KEYS, load_composition  # noqa: E402
from evaluate import match_fixed_points, seeded_generator  # noqa: E402
from network import torch_device  # noqa: E402

CKPTS = [str(REPO / f"release/ours_full_seed{s}.pt") for s in (0, 1, 2)]

NETWORKS = {
    "krumsiek2011": {
        "title": "Myeloid differentiation (11 genes)",
        "label": {"Cebpa": r"C/EBP$\alpha$", "EKLF": "EKLF", "EgrNab": "EgrNab", "Fli1": "Fli-1",
                  "Fog1": "FOG-1", "Gata1": "GATA-1", "Gata2": "GATA-2", "Gfi1": "Gfi-1",
                  "Pu1": "PU.1", "SCL": "SCL", "cJun": "c-Jun"},
        "edges": [("Cebpa", "Cebpa", 1), ("Fog1", "Cebpa", -1), ("Gata1", "Cebpa", -1), ("SCL", "Cebpa", -1),
                  ("Fli1", "EKLF", -1), ("Gata1", "EKLF", 1), ("Gfi1", "EgrNab", -1), ("Pu1", "EgrNab", 1),
                  ("cJun", "EgrNab", 1), ("EKLF", "Fli1", -1), ("Gata1", "Fli1", 1), ("Gata1", "Fog1", 1),
                  ("Fli1", "Gata1", 1), ("Gata1", "Gata1", 1), ("Gata2", "Gata1", 1), ("Pu1", "Gata1", -1),
                  ("Fog1", "Gata2", -1), ("Gata1", "Gata2", -1), ("Gata2", "Gata2", 1), ("Pu1", "Gata2", -1),
                  ("Cebpa", "Gfi1", 1), ("EgrNab", "Gfi1", -1), ("Cebpa", "Pu1", 1), ("Gata1", "Pu1", -1),
                  ("Gata2", "Pu1", -1), ("Pu1", "Pu1", 1), ("Gata1", "SCL", 1), ("Pu1", "SCL", -1),
                  ("Gfi1", "cJun", -1), ("Pu1", "cJun", 1)],
        "pos": {"Fog1": (0.28, 0.96), "Gata2": (0.62, 0.96), "Gata1": (0.14, 0.66), "Pu1": (0.62, 0.66),
                "Fli1": (0.00, 0.36), "SCL": (0.28, 0.36), "EKLF": (0.14, 0.06), "Cebpa": (0.62, 0.06),
                "EgrNab": (0.98, 0.66), "cJun": (1.18, 0.36), "Gfi1": (0.98, 0.06)},
        "module_names": ["8-gene\nSCC", "3-gene\nSCC"],
        "module_sizes": [8, 3],
    },
    "shin2025": {
        "title": "Colorectal reversion (15 genes)",
        "label": {},
        "edges": [("BHLHE40", "BHLHE40", 1), ("KLF6", "BHLHE40", 1), ("CDX2", "CDX2", 1), ("MYC", "CDX2", 1),
                  ("DDIT3", "DDIT3", 1), ("JUN", "DDIT3", 1), ("KLF5", "DDIT3", 1),
                  ("BHLHE40", "FOSL2", 1), ("KLF5", "FOSL2", 1), ("MYC", "FOSL2", -1),
                  ("FOXO3", "FOXO3", 1), ("JUN", "FOXO3", 1),
                  ("DDIT3", "JUN", 1), ("FOXO3", "JUN", 1), ("KLF5", "JUN", 1), ("NFIL3", "JUN", 1), ("YY1", "JUN", -1),
                  ("FOSL2", "KLF5", 1), ("FOXO3", "KLF5", 1), ("JUN", "KLF5", 1), ("RELB", "KLF5", 1), ("YY1", "KLF5", -1),
                  ("KLF6", "KLF6", 1), ("CDX2", "MYC", 1), ("SMARCA4", "MYC", 1), ("MYC", "NFIA", 1),
                  ("DDIT3", "NFIL3", 1), ("JUN", "NFIL3", 1), ("KLF5", "RELB", 1), ("RELB", "RELB", 1),
                  ("MYC", "SMARCA4", 1), ("NFIA", "SREBF1", 1), ("YY1", "SREBF1", 1),
                  ("MYC", "YY1", 1), ("SREBF1", "YY1", 1), ("YY1", "YY1", 1)],
        "pos": {"CDX2": (0.06, 0.86), "SMARCA4": (0.06, 0.48), "MYC": (0.34, 0.67), "NFIA": (0.52, 0.94),
                "SREBF1": (0.86, 0.94), "YY1": (0.86, 0.54),
                "KLF6": (0.04, 0.08), "BHLHE40": (0.42, 0.08),
                "FOSL2": (1.20, 0.12), "KLF5": (1.46, 0.38), "RELB": (1.72, 0.20), "JUN": (1.46, 0.78),
                "FOXO3": (1.72, 0.60), "DDIT3": (1.22, 0.96), "NFIL3": (1.50, 1.12)},
        "module_names": ["3-gene\nSCC", "2-gene\nSCC", "7-gene\nSCC"],
        "module_sizes": [3, 2, 7],
    },
}

BINS = ((1, 1, "1"), (2, 3, "2–3"), (4, 5, "4–5"), (6, 7, "6–7"), (8, 16, "8–16"), (17, 10 ** 9, ">16"))


def draw_network(ax, spec):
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
                (p1[0] - 0.032, p1[1] + 0.045), (p1[0] + 0.032, p1[1] + 0.045),
                connectionstyle="arc3,rad=-1.65",
                arrowstyle="-|>,head_length=2.1,head_width=1.15" if sign > 0 else "|-|,widthA=0,widthB=1.5",
                color=col, lw=0.48, zorder=2,
            )
            ax.add_patch(arr)
        else:
            rad = 0.16 if (t, s) in pairs else 0.03
            dist = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            sh = 5.2 if dist < 0.30 else 7.2
            style = "-|>,head_length=2.1,head_width=1.2" if sign > 0 else "|-|,widthA=0,widthB=1.55"
            arr = FancyArrowPatch(
                p1, p2, connectionstyle=f"arc3,rad={rad}",
                arrowstyle=style, color=col, lw=0.52, shrinkA=sh, shrinkB=sh + 0.6, zorder=2,
            )
            ax.add_patch(arr)

    for g, (x, y) in P.items():
        ax.text(x, y, lab.get(g, g), ha="center", va="center", fontsize=4.2, color=ps.INK, zorder=5,
                bbox=dict(boxstyle="round,pad=0.14,rounding_size=0.16", fc=ps.WHITE, ec=ps.SPINE, lw=0.42))

    ax.set_xlim(-0.14, 1.14)
    ax.set_ylim(-0.12, 1.16)
    ax.axis("off")
    ax.set_title(spec["title"])


def load_portrait_call(subset, net, case_idx, scc_mode, pipe, device, tol=0.1,
                       summary_path=None, rnd_seed=0, rnd_budget=16, rnd_steps=15):
    d = REPO / "work/validation/racipe" / subset / net
    meta = json.loads((d / "meta.json").read_text())
    genes = meta["genes"]
    ds = load_composition(d)
    case = [ds[k][case_idx] for k in CASE_KEYS]
    dag = decompose_grn(*case)
    if scc_mode == "pair":
        sid = [s.scc_id for s in dag.sccs if s.n == 2][0]
    elif scc_mode == "scc3":
        sid = [s.scc_id for s in dag.sccs if s.n == 3][0]
    else:
        sid = max(dag.sccs, key=lambda s: s.n).scc_id
    scc = dag.sccs[sid]
    with open(REPO / f"work/validation/racipe/_tables_{subset}/{net}_tables.pkl", "rb") as fh:
        table = pickle.load(fh)[case_idx]

    entries = []
    for (key_id, ub), (points, _) in table.items():
        if key_id != sid:
            continue
        u = np.frombuffer(ub, dtype=np.float64).copy() if len(ub) == 8 * scc.n else \
            np.frombuffer(ub, dtype=np.float32).astype(np.float64)
        entries.append((u, points))

    target_u = None
    if summary_path is not None and Path(summary_path).exists():
        target_u = np.asarray(json.loads(Path(summary_path).read_text())["parent_input_u"], dtype=np.float64)
    if target_u is not None:
        best = min(entries, key=lambda e: float(np.max(np.abs(e[0] - target_u))))
    else:
        best = max(entries, key=lambda e: len(e[1]))
    u, points = best
    gt, gst = pp.as_arrays(points, scc.n)

    gen = seeded_generator(device, rnd_seed)
    rnd_pts = baselines.random_log_newton_batch(
        (scc.P * u)[None].astype(np.float64),
        scc.K[None].astype(np.float64),
        scc.adj_intra[None].astype(np.float64),
        scc.T[None].astype(np.float64),
        scc.nh[None].astype(np.float64),
        scc.F[None].astype(np.float64),
        budget=rnd_budget, steps=rnd_steps, gen=gen, device=device,
    )[0]
    raw_pts = infer_scc_batch(scc, u[None], pipe.model, device, 0,
                              verify_brouwer=False, keep_converged=False, log_update=True)[0]
    gnn_pts = infer_scc_batch(scc, u[None], pipe.model, device, 15,
                              verify_brouwer=True, keep_converged=False, log_update=True)[0]

    rnd, rnd_st = pp.as_arrays([(x, st) for x, st, _ in rnd_pts], scc.n)
    raw, raw_st = pp.as_arrays(raw_pts, scc.n)
    gnn, gnn_st = pp.as_arrays(gnn_pts, scc.n)
    nf, _, _ = pp.outcome(rnd, rnd_st, gt, gst, tol)
    rf, _, _ = pp.outcome(raw, raw_st, gt, gst, tol)
    gf, _, _ = pp.outcome(gnn, gnn_st, gt, gst, tol)
    return {
        "scc": scc, "u": u, "gt": gt, "gst": gst,
        "rnd": rnd, "rnd_st": rnd_st, "rnd_found": nf,
        "raw": raw, "raw_st": raw_st, "raw_found": rf,
        "gnn": gnn, "gnn_st": gnn_st, "gnn_found": gf,
    }, genes


def draw_eq_pts(ax, Y, stab, color, z=6, size=20):
    on = np.array([int(s) in validate.STABLE for s in stab], dtype=bool)
    if (~on).any():
        ax.scatter(Y[~on, 0], Y[~on, 1], s=size, facecolors="white", edgecolors=color,
                   linewidths=0.95, zorder=z, clip_on=False)
    if on.any():
        ax.scatter(Y[on, 0], Y[on, 1], s=size * 1.25, c=color, edgecolors="white",
                   linewidths=0.48, zorder=z + 0.5, clip_on=False)


def draw_pred_pts(ax, call, tag, project, tol=0.1):
    pred, pst = call[tag], call[tag + "_st"]
    gt_y = project(call["gt"])
    pr_y = project(pred) if len(pred) else np.zeros((0, 2))
    pairs = match_fixed_points(call["gt"], pred, tol)
    found = {i for i, _ in pairs}
    miss = [i for i in range(len(gt_y)) if i not in found]
    if miss:
        draw_eq_pts(ax, gt_y[miss], call["gst"][miss], "#B8C2CC", z=5, size=18)
    hit = [j for _, j in pairs]
    if hit:
        draw_eq_pts(ax, pr_y[hit], pst[hit], ps.C_COFIX, z=6, size=20)
    bad = [j for i, j in pairs if (int(call["gst"][i]) in validate.STABLE) != (int(pst[j]) in validate.STABLE)]
    if bad:
        ax.scatter(pr_y[bad, 0], pr_y[bad, 1], s=76, facecolors="none", edgecolors=ps.C_ODE,
                   linewidths=1.15, zorder=8, clip_on=False)
    extra = [j for j in range(len(pr_y)) if j not in hit]
    if extra:
        ax.scatter(pr_y[extra, 0], pr_y[extra, 1], marker="x", s=22, c=ps.C_RAND16,
                   linewidths=1.05, zorder=7, clip_on=True)


def render_portrait_row(fig, axes, call, genes, device, tol=0.1, xlabel_pad=0.025):
    """Render a 4-panel phase portrait row:
       Ground truth | Random Newton (16s) | CoFix-GRN (neural) | CoFix-GRN.
    """
    scc, case = call["scc"], pp.sub_case(call["scc"], call["u"])
    names = [genes[g] for g in scc.genes]
    m = len(call["gt"])
    ghost = "#D3DAE2"

    if scc.n == 2:
        lo, hi = (np.log10(v) for v in pt.box(case))
        pad = 0.08 * (hi - lo)
        lo, hi = lo - pad, hi + pad
        g1, g2 = np.linspace(lo[0], hi[0], 180), np.linspace(lo[1], hi[1], 180)
        Y1, Y2 = np.meshgrid(g1, g2)
        V = pp.field(case, np.stack([Y1.ravel(), Y2.ravel()], axis=1))
        U1, U2 = V[:, 0].reshape(Y1.shape), V[:, 1].reshape(Y1.shape)
        gt_y = np.log10(call["gt"])
        sad = [y for y, s in zip(gt_y, call["gst"]) if int(s) == 4]
        sta = np.array([y for y, s in zip(gt_y, call["gst"]) if int(s) in validate.STABLE]).reshape(-1, 2)
        sep, unst = pp.manifolds(case, sad, sta, lo, hi)
        project = lambda x: np.log10(np.clip(x, 1e-30, None))  # noqa: E731

        for p, ax in enumerate(axes):
            ps.style_ax(ax, None)
            ax.streamplot(g1, g2, U1, U2, density=1.05, color=ps.SPINE if p == 0 else ghost,
                          linewidth=0.38, arrowsize=0.5, zorder=1)
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
            ax.tick_params(axis="both", labelsize=5.0)
            if p > 0:
                ax.set_yticklabels([])
        for c in unst:
            axes[0].plot(c[:, 0], c[:, 1], color=ps.INK, lw=0.72, zorder=3)
        for c in sep:
            axes[0].plot(c[:, 0], c[:, 1], color=ps.INK, lw=1.65, zorder=4)
        draw_eq_pts(axes[0], gt_y, call["gst"], ps.INK, z=6, size=20)
        draw_pred_pts(axes[1], call, "rnd", project, tol)
        draw_pred_pts(axes[2], call, "raw", project, tol)
        draw_pred_pts(axes[3], call, "gnn", project, tol)
        axes[0].set_ylabel(f"{names[1]} ($\\log_{{10}}$)", fontsize=5.2)
        shared_xlab = f"{names[0]} ($\\log_{{10}}$)"
    else:
        L = np.log10(call["gt"])
        stable = [i for i, s in enumerate(call["gst"]) if int(s) in validate.STABLE]
        if len(stable) >= 3:
            def area(t):
                a, b = L[t[1]] - L[t[0]], L[t[2]] - L[t[0]]
                return np.sqrt(max(a @ a * (b @ b) - (a @ b) ** 2, 0.0))
            tri = max(itertools.combinations(stable, 3), key=area)
        else:
            mid = 0.5 * (L[stable[0]] + L[stable[1]])
            others = [i for i in range(len(L)) if i not in stable]
            tri = (stable[0], stable[1], min(others, key=lambda i: np.abs(L[i] - mid).max()))
        p0, p1, p2 = (L[i] for i in tri)
        u1 = (p1 - p0) / np.linalg.norm(p1 - p0)
        w = (p2 - p0) - np.dot(p2 - p0, u1) * u1
        U = np.stack([u1, w / np.linalg.norm(w)])
        origin = (p0 + p1 + p2) / 3.0
        c = (np.stack([p0, p1, p2]) - origin) @ U.T
        span = c.max(axis=0) - c.min(axis=0)
        all_gt_proj = (L - origin) @ U.T
        r = []
        for d in range(2):
            lo_d = min(c[:, d].min() - 0.35 * span[d], all_gt_proj[:, d].min() - 0.14 * span[d])
            hi_d = max(c[:, d].max() + 0.35 * span[d], all_gt_proj[:, d].max() + 0.14 * span[d])
            r.append((lo_d, hi_d))
        s1, s2 = np.meshgrid(np.linspace(*r[0], 9), np.linspace(*r[1], 9))
        starts = origin + s1.ravel()[:, None] * U[0] + s2.ravel()[:, None] * U[1]
        paths, x = [10.0 ** starts], 10.0 ** starts
        times = np.concatenate([[0.0], np.geomspace(1e-3, 300.0, 260)])
        for t0, t1 in zip(times[:-1], times[1:]):
            sub = max(1, int(np.ceil((t1 - t0) / 0.02)))
            x = pt.integrate(case, x, sub, (t1 - t0) / sub, device)
            paths.append(x)
        proj = np.stack([(np.log10(np.clip(p, 1e-30, None)) - origin) @ U.T for p in paths], axis=1)

        def ax_name(v):
            top = np.argsort(-np.abs(v))[:3]
            return ", ".join(f"{names[j]}{'+' if v[j] > 0 else '−'}" for j in top)

        project = lambda arr: (np.log10(np.clip(arr, 1e-30, None)) - origin) @ U.T  # noqa: E731
        for p, ax in enumerate(axes):
            ps.style_ax(ax, None)
            col = ps.SPINE if p == 0 else ghost
            for path in proj:
                ax.plot(path[:, 0], path[:, 1], color=col, lw=0.38, zorder=1)
                arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
                k = min(int(np.searchsorted(arc, 0.42 * arc[-1])), len(path) - 2)
                ax.annotate("", path[k + 1], path[k],
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=0.38, mutation_scale=5.0), zorder=2)
            ax.set_xlim(*r[0])
            ax.set_ylim(*r[1])
            ax.tick_params(axis="both", labelsize=5.0)
            if p > 0:
                ax.set_yticklabels([])
        draw_eq_pts(axes[0], project(call["gt"]), call["gst"], ps.INK, z=6, size=20)
        draw_pred_pts(axes[1], call, "rnd", project, tol)
        draw_pred_pts(axes[2], call, "raw", project, tol)
        draw_pred_pts(axes[3], call, "gnn", project, tol)
        axes[0].set_ylabel(f"Axis 2 ({ax_name(U[1])})", fontsize=4.9)
        shared_xlab = f"Axis 1 ({ax_name(U[0])})"

    axes[0].set_title(f"Ground truth ({m} FPs)", loc="left", fontsize=5.3)
    axes[1].set_title(f"Random Newton (16s): {call['rnd_found']}/{m}", loc="left", fontsize=5.3)
    axes[2].set_title(f"CoFix (NN): {call['raw_found']}/{m}", loc="left", fontsize=5.3)
    axes[3].set_title(f"CoFix (NN + Newton): {call['gnn_found']}/{m}", loc="left", fontsize=5.3)

    pos0 = axes[0].get_position()
    pos3 = axes[-1].get_position()
    fig.text(0.5 * (pos0.x0 + pos3.x1), pos0.y0 - xlabel_pad, shared_xlab,
             ha="center", va="top", fontsize=5.3, color=ps.INK)


def main():
    ps.set_nature_style()
    device = torch_device(False)
    pipe = validate.real_grn.RealPipeline(CKPTS, device, 15, 20000, verify_brouwer=True,
                                          keep_converged=False, log_update=True)

    whole_sum = json.loads((ps.BIO_DIR / "failure_v2/all/tol_0.1/summary.json").read_text())

    fig = plt.figure(figsize=(ps.FULL_W, 188.0 * ps.MM))
    gs = GridSpec(
        4, 3, figure=fig,
        height_ratios=[0.95, 0.94, 0.95, 0.94],
        hspace=0.40, wspace=0.22,
        left=0.068, right=0.988, top=0.945, bottom=0.078,
    )

    configs = [
        ("krumsiek2011", 0, ("A", "B", "C", "D"), "all", 822, "largest", None),
        ("shin2025", 2, ("E", "F", "G", "H"), "all", 986, "pair", None),
    ]

    for net, row0, (l_net, l_line, l_bar, l_port), subset, case_idx, scc_mode, sum_path in configs:
        spec = NETWORKS[net]
        calls = pd.read_csv(ps.BIO_DIR / f"size_sweep/{net}_calls.csv")

        # Network diagram
        ax_n = fig.add_subplot(gs[row0, 0])
        draw_network(ax_n, spec)
        ps.panel_letter(ax_n, l_net, x=-0.16, y=1.10)

        # Recall vs. fixed-point multiplicity
        ax_l = fig.add_subplot(gs[row0, 1])
        ps.style_ax(ax_l, "y")
        labels, vals = [], []
        for lo, hi, lab in BINS:
            g = calls[(calls.m >= lo) & (calls.m <= hi)]
            if len(g) < 20:
                continue
            labels.append(lab)
            vals.append([g[c].sum() / g.m.sum() for c in ("found_raw", "found_gnn", "found_random")])
        vals = np.array(vals)
        xl = np.arange(len(labels))
        ax_l.plot(xl, vals[:, 0], color=ps.C_NEURAL, marker="o", markersize=3.0, lw=1.15,
                  markeredgecolor="white", markeredgewidth=0.3, zorder=4)
        ax_l.plot(xl, vals[:, 1], color=ps.C_COFIX, marker="o", markersize=3.3, lw=1.45,
                  markeredgecolor="white", markeredgewidth=0.35, zorder=5)
        ax_l.plot(xl, vals[:, 2], color=ps.C_RAND16, ls="--", marker="D", markersize=2.7, lw=1.0,
                  markeredgecolor="white", markeredgewidth=0.3, zorder=3)
        ax_l.set_xticks(xl)
        ax_l.set_xticklabels(labels)
        ax_l.set_ylim(-0.02, 1.05)
        ax_l.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_l.set_xlabel("True fixed points per SCC call")
        ax_l.set_ylabel("Fixed-point recall")
        ax_l.set_title("Recall by multiplicity")
        ps.panel_letter(ax_l, l_line, x=-0.18, y=1.12)

        # Per-SCC vs Whole-network bars
        ax_b = fig.add_subplot(gs[row0, 2])
        ps.style_ax(ax_b, "y")
        groups, bvals = [], []
        for n_mod, mod_lbl in zip(spec["module_sizes"], spec["module_names"]):
            g = calls[calls.n == n_mod]
            groups.append(mod_lbl)
            bvals.append([g[c].sum() / g.m.sum() for c in ("found_raw", "found_gnn", "found_random")])
        groups.append("Whole\nnetwork")
        wh = whole_sum[net]["recall_all"]
        bvals.append([wh["raw"][0], wh["gnn"][0], wh["gnn_random"][0]])
        bvals = np.array(bvals)
        xb = np.arange(len(groups))
        bw = 0.25
        for k, col in enumerate((ps.C_NEURAL, ps.C_COFIX, ps.C_RAND16)):
            ax_b.bar(xb + (k - 1) * bw, bvals[:, k], width=bw, color=col, edgecolor="white", lw=0.35, zorder=3)
        ax_b.set_xticks(xb)
        ax_b.set_xticklabels(groups, fontsize=5.1)
        ax_b.set_ylim(0.0, 1.05)
        ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_b.set_ylabel("Fixed-point recall")
        ax_b.set_title("Per-module vs. composed")
        ps.panel_letter(ax_b, l_bar, x=-0.18, y=1.12)

        # 4-column phase portrait row: Ground truth | Random Newton (16s) | Neural only | CoFix-GRN
        gs_p = gs[row0 + 1, :].subgridspec(1, 4, wspace=0.065)
        p_axes = [fig.add_subplot(gs_p[0, i]) for i in range(4)]
        call, genes = load_portrait_call(subset, net, case_idx, scc_mode, pipe, device, tol=0.1,
                                         summary_path=sum_path, rnd_seed=0)
        render_portrait_row(fig, p_axes, call, genes, device, tol=0.1, xlabel_pad=0.022)
        ps.panel_letter(p_axes[0], l_port, x=-0.22, y=1.14)

    # Top bar/line legend
    top_leg = [
        Patch(facecolor=ps.C_COFIX, edgecolor="white", label=ps.NAMES["cofix"]),
        Patch(facecolor=ps.C_NEURAL, edgecolor="white", label=ps.NAMES["cofix_r0"]),
        Patch(facecolor=ps.C_RAND16, edgecolor="white", label=ps.NAMES["rand_dag16"]),
        Line2D([0], [0], color=ps.SPINE, lw=0.8, marker=">", markersize=3.5, label="Activation"),
        Line2D([0], [0], color=ps.C_RAND16, lw=0.8, marker="|", markersize=4.5, label="Repression"),
    ]
    fig.legend(handles=top_leg, loc="upper center", bbox_to_anchor=(0.52, 0.996), ncol=5, fontsize=5.25)

    # Bottom phase portrait legend
    bot_leg = [
        Line2D([], [], ls="", marker="o", mfc=ps.INK, mec="white", ms=4.8, label="Stable (true)"),
        Line2D([], [], ls="", marker="o", mfc="white", mec=ps.INK, mew=1.0, ms=4.5, label="Unstable (true)"),
        Line2D([], [], color=ps.INK, lw=1.7, label="Separatrix"),
        Line2D([], [], color=ps.INK, lw=0.75, label="Unstable manifold"),
        Line2D([], [], ls="", marker="o", mfc=ps.C_COFIX, mec="white", ms=4.8, label="Predicted (matched)"),
        Line2D([], [], ls="", marker="x", color=ps.C_RAND16, mew=1.1, ms=4.5, label="Predicted (unmatched)"),
        Line2D([], [], ls="", marker="o", mfc="#B8C2CC", mec="white", ms=4.5, label="True (missed)"),
        Line2D([], [], color="#C8D0D8", lw=0.8, label="Reference flow"),
    ]
    fig.legend(handles=bot_leg, loc="lower center", bbox_to_anchor=(0.52, 0.004), ncol=4, fontsize=5.15)
    ps.save_fig(fig, "fig6_bio_mechanistic")


if __name__ == "__main__":
    main()
