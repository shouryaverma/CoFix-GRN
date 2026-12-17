"""Figures of the published-logic validation in the style of paper/figures.py, from the outputs of
validate.py (build, score) and network.py (check), into paper/figures/.

    PYTHONPATH=$REPO python validation/scripts/figures.py

fig11_logic            per network and pooled: exact count, recall, precision, stability agreement, Boolean
                       states recovered; recall of the same number of random seeds
fig12_logic_errors     predicted and exact count of every SCC call with true parents, by true count
figS3_logic_sampling   reproduced SQUAD basins; outcome of the solved draws, acceptance and switch-band share,
                       rejected networks included
Intervals: 95 % percentile bootstrap, over cases for one network and over networks for pooled values, since the
cases of one network share its topology.
Network marks: * a rule is replaced by its threshold surrogate, † non-default margin or Hill range.
"""
import csv
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "work" / "validation" / "cases"
LOGS = ROOT / "logs" / "validation"


def load_paper_figures():
    """paper/figures.py loaded by path, since this file has the same module name."""
    spec = importlib.util.spec_from_file_location("paper_figures", ROOT / "paper" / "figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pf = load_paper_figures()

RS = (0, 15)
DRAWS = 10000
MARGIN, HILL = 0.5, [2, 5]      # defaults of validate.py build
METRICS = (
    ("count_exact", None, "Exact count"),
    ("fp_hits", "n_gt", "Recall"),
    ("fp_hits", "n_pred", "Precision"),
    ("sa", "sa_ok", "Stability agreement"),
    ("pattern_hits", "patterns", "Boolean states"),
)
SLOTS = 16                      # decoder slots of the released networks (max_fp)
K_BINS = ((1, 1, "1"), (3, 3, "3"), (5, 5, "5"), (7, 7, "7"), (9, 10 ** 9, "9+"))    # k_bin of paper/results.py

RESULT_METRICS = (("count", "count_exact", None), ("fp_hd", "fp_hits", "n_gt"), ("fp_prec", "fp_hits", "n_pred"),
                  ("stable_acc", "sa", "sa_ok"), ("boolean_states", "pattern_hits", "patterns"),
                  ("fp_hd_random", "fp_hits_random", "n_gt"))     # metric names of paper/results.py

# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
def read_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def column(rows, key):
    return np.array([float(r[key]) for r in rows], dtype=np.float64)


def case_arrays(path):
    rows = read_rows(path)
    out = {k: column(rows, k) for k in ("count_exact", "n_gt", "n_pred", "fp_hits", "fp_hits_random",
                                        "pattern_hits", "patterns")}
    sa = column(rows, "stable_acc")
    out["sa"], out["sa_ok"] = np.nan_to_num(sa), (~np.isnan(sa)).astype(np.float64)
    return out


def scc_arrays(path):
    rows = read_rows(path) if path.exists() else []
    return {k: column(rows, k) for k in ("count_exact", "n_gt", "n_pred", "fp_hits", "forced")}


def load_data():
    metas = {p.parent.name: json.loads(p.read_text()) for p in sorted(CASES.glob("*/meta.json"))}
    rejected = {p.parent.name: json.loads(p.read_text()) for p in sorted(CASES.glob("*/rejected.json"))
                if p.parent.name not in metas}          # a later build of the same network keeps rejected.json
    scores, sccs = {}, {}
    for R in RS:
        d = LOGS / f"ensemble_r{R}"
        if not (d / "summary.json").exists():
            continue
        names = [n["name"] for n in json.loads((d / "summary.json").read_text())["networks"]]
        unknown = [n for n in names if n not in metas]
        if unknown:
            raise SystemExit(f"{d} scores networks that are not in {CASES}: {unknown}; rerun validate.py score")
        scores[R] = {n: case_arrays(d / f"{n}.csv") for n in names}
        sccs[R] = {n: scc_arrays(d / f"{n}_scc.csv") for n in names}
    if 0 not in scores:
        raise SystemExit(f"{LOGS / 'ensemble_r0' / 'summary.json'} is missing; run validate.py score first")

    def order(n):
        return metas[n]["max_scc"], metas[n]["n_genes"], n

    return {"metas": metas, "rejected": rejected, "scores": scores, "sccs": sccs,
            "names": sorted(scores[0], key=order), "built": sorted(metas, key=order)}


def label(name, meta=None):
    model, rest = name.split("_", 1)
    parts = rest.split("_")
    if parts[0] == "N":
        condition = f"N-{parts[1]}"
    elif parts[0] == "published":
        condition = "wild type" if parts[1] in ("wild", "no") else f"{parts[1]} = {parts[2]}"
    else:
        condition = parts[0]
    text = f"{condition}, {model[-4:]}"
    if meta:
        text += f" ({meta['n_genes']})"
        if meta["surrogate_rules"]:
            text += " *"
        if meta["sampling"]["margin"] != MARGIN or meta["sampling"]["hill"] != HILL:
            text += " †"
    return text


# ---------------------------------------------------------------------------
# 2. Values and intervals
# ---------------------------------------------------------------------------
def interval(num, den):
    """(ratio of sums, low, high) with a percentile bootstrap over the entries."""
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    if den.sum() == 0:
        return np.nan, np.nan, np.nan
    idx = np.random.default_rng(0).integers(0, num.size, (DRAWS, num.size))
    d = den[idx].sum(axis=1)
    v = np.divide(num[idx].sum(axis=1), d, out=np.full(DRAWS, np.nan), where=d > 0)
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return num.sum() / den.sum(), lo, hi


def network_value(cases, num, den):
    return interval(cases[num], cases[den] if den else np.ones(cases[num].size))


def pool_value(networks, num, den):
    return interval([c[num].sum() for c in networks], [c[den].sum() if den else c[num].size for c in networks])


def subset(cases, mask):
    return {k: v[mask] for k, v in cases.items()}


# ---------------------------------------------------------------------------
# 3. fig11: every network
# ---------------------------------------------------------------------------
def dot(ax, y, value, color, marker, filled, ms, z):
    v, lo, hi = value
    if not np.isfinite(v):
        return
    ax.plot([lo, hi], [y, y], color=color, lw=0.7, zorder=z)
    ax.plot(v, y, ls="none", marker=marker, ms=ms, mfc=color if filled else "white", mec=color, mew=0.7,
            zorder=z + 0.5, clip_on=False)


def mark(color, marker, filled, ms, text):
    return Line2D([], [], ls="none", marker=marker, ms=ms, mfc=color if filled else "white", mec=color, mew=0.7,
                  label=text)


def fig11(data):
    names, metas = data["names"], data["metas"]
    n = len(names)
    y = np.arange(n + 1, dtype=np.float64)
    y[-1] += 0.5                                             # pooled row
    H = 0.95 + 0.17 * (n + 1)
    fig = plt.figure(figsize=(pf.FULL, H))
    gs = fig.add_gridspec(1, len(METRICS), left=0.128, right=0.985, top=1.0 - 0.38 / H, bottom=0.30 / H,
                                  wspace=0.14)
    first = None
    for j, (num, den, title) in enumerate(METRICS):
        ax = fig.add_subplot(gs[j], sharey=first)
        first = first or ax
        for R, dy in zip(RS, (-0.17, 0.17)):
            if R not in data["scores"]:
                continue
            per = data["scores"][R]
            rows = [(y[i], per[name]) for i, name in enumerate(names) if name in per]
            for yi, c in rows:
                dot(ax, yi + dy, network_value(c, num, den), pf.OURS, "o", R == 0, 3.3, 3)
            dot(ax, y[-1] + dy, pool_value(list(per.values()), num, den), pf.OURS, "o", R == 0, 3.3, 3)
            if (num, den) == ("fp_hits", "n_gt"):
                for yi, c in rows:
                    dot(ax, yi + dy, network_value(c, "fp_hits_random", "n_gt"), pf.SOLVER, "D", R == 0, 2.5, 2)
                dot(ax, y[-1] + dy, pool_value(list(per.values()), "fp_hits_random", "n_gt"), pf.SOLVER, "D",
                    R == 0, 2.5, 2)
        ax.axhline(n - 0.25, color=pf.RULE, lw=0.6)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1])
        ax.set_title(title, loc="left")
        ax.tick_params(axis="y", length=0, labelleft=j == 0)
        pf.grid_x(ax)
        pf.letter(ax, "abcde"[j], dx=-8)
    first.set_yticks(y)
    first.set_yticklabels([label(name, metas[name]) for name in names] + ["Pooled"])
    first.set_ylim(y[-1] + 0.6, -0.6)

    handles = []
    for R in data["scores"]:
        handles.append(mark(pf.OURS, "o", R == 0, 3.3, f"Ours, $R$ = {R}"))
        handles.append(mark(pf.SOLVER, "D", R == 0, 2.5, f"Random seeds, $R$ = {R}"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 1.0), ncol=4)
    fig.text(0.005, 0.004, "(genes)   * threshold surrogate rule   † non-default margin or Hill range",
             fontsize=5.5, color=pf.INK2, ha="left", va="bottom")
    pf.save(fig, "fig11_logic")


# ---------------------------------------------------------------------------
# 4. fig12: where the errors are
# ---------------------------------------------------------------------------
def binned(groups, low, high):
    """The entries of every group with an odd true count in [low, high]; groups without one are dropped."""
    parts = [subset(c, (c["n_gt"] % 2 == 1) & (c["n_gt"] >= low) & (c["n_gt"] <= high)) for c in groups]
    return [c for c in parts if c["n_gt"].size]


def count_bars(ax, x, groups, color, text):
    """Pooled exact count per true-count bin; returns the number of entries in every bin."""
    values, number = [], []
    for low, high, _ in K_BINS:
        g = binned(groups, low, high)
        values.append(pool_value(g, "count_exact", None))
        number.append(sum(c["n_gt"].size for c in g))
    v, lo, hi = zip(*values)
    pf.bars(ax, x, v, lo, hi, color, width=0.36, label=text)
    return number


def fig12(data):
    sccs = list(data["sccs"][0].values())
    kinds = [([subset(c, c["forced"] == f) for c in sccs], color, marker, text) for f, color, marker, text in
             ((0, pf.OURS, "o", "Root SCC"), (1, pf.OURS_LIGHT, "^", "Forced SCC, true parents"))]
    fig = plt.figure(figsize=(pf.FULL, 2.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.3], left=0.065, right=0.99, top=0.89, bottom=0.17, wspace=0.22)

    ax = fig.add_subplot(gs[0])
    lim, ticks = (0.8, 250.0), [1, 3, 10, 30, 100]
    ax.plot(lim, lim, color=pf.RULE, lw=0.6, zorder=1)
    ax.axhline(SLOTS, color=pf.INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(lim[1], 1.08 * SLOTS, f"{SLOTS} slots", fontsize=5.5, color=pf.INK2, ha="right", va="bottom")
    for groups, color, marker, text in kinds:
        gt = np.concatenate([c["n_gt"] for c in groups])
        pred = np.concatenate([c["n_pred"] for c in groups])
        k, index, number = np.unique(gt, return_inverse=True, return_counts=True)
        ax.scatter(k, np.bincount(index, weights=pred) / number, s=4.0 + 24.0 * np.sqrt(number / number.max()),
                   color=color, marker=marker, edgecolors="white", linewidths=0.35, zorder=3, label=text)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(0.8, 1.5 * SLOTS)
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(ticks[:3], [str(t) for t in ticks[:3]])
    ax.minorticks_off()
    ax.set_xlabel("True fixed points of the SCC")
    ax.set_ylabel("Mean predicted count")
    ax.set_title("Predicted count per SCC", loc="left")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86))
    pf.grid_y(ax)
    pf.letter(ax, "a")

    ax = fig.add_subplot(gs[1])
    x = np.arange(len(K_BINS))
    for (groups, color, _, text), dx in zip(kinds, (-0.19, 0.19)):
        count_bars(ax, x + dx, groups, color, text)
    ax.set_xticks(x)
    ax.set_xticklabels([text for _, _, text in K_BINS])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("True fixed points of the SCC")
    ax.set_ylabel("Exact count")
    ax.set_title("Per SCC, by true count", loc="left")
    ax.legend(loc="upper right")
    pf.grid_y(ax)
    pf.letter(ax, "b")

    pf.save(fig, "fig12_logic_errors")


# ---------------------------------------------------------------------------
# 5. figS3: transcription check and sampling
# ---------------------------------------------------------------------------
def fig_s3(data):
    metas, rejected = data["metas"], data["rejected"]
    names = data["built"] + sorted(rejected)
    acceptance = {n: metas[n]["acceptance"] if n in metas else rejected[n] for n in names}
    y = np.arange(len(names))
    H = max(2.4, 0.95 + 0.17 * len(names))
    top, bottom = 1.0 - 0.38 / H, 0.40 / H
    fig = plt.figure(figsize=(pf.FULL, H))

    check = LOGS / "check.json"
    if check.exists():
        ax = fig.add_subplot(fig.add_gridspec(1, 1, left=0.055, right=0.29, top=top, bottom=bottom)[0])
        result = json.loads(check.read_text())
        ax.plot([0.005, 100], [0.005, 100], color=pf.RULE, lw=0.6, zorder=1)
        for model, color, marker in (("tlym2013", pf.REFERENCE, "o"), ("lymph2015", pf.SOLVER, "^")):
            pts = [(r["published_percent"], r["basin_percent"]) for r in result[model]["squad"].values()
                   if r["published_percent"] and r["basin_percent"] > 0]
            ax.scatter(*zip(*pts), s=12, color=color, marker=marker, edgecolors="white", linewidths=0.35,
                       zorder=3, label=model[-4:] + " model", clip_on=False)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.005, 100)
        ax.set_ylim(0.005, 100)
        ax.set_xlabel("Published basin (%)")
        ax.set_ylabel("Reproduced basin (%)")
        ax.set_title("SQUAD basins", loc="left")
        ax.legend(loc="upper left")
        pf.letter(ax, "a")
    else:
        print(f"figS3: {check} is missing, panel a left out")

    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 0.85, 0.85], left=0.43, right=0.985, top=top, bottom=bottom,
                          wspace=0.16)
    ax_b = fig.add_subplot(gs[0])
    for i, n in enumerate(names):
        a = acceptance[n]
        if not a["solved"]:
            ax_b.text(0.02, i, "no draw passed the screen", fontsize=5.5, color=pf.INK2, va="center")
            continue
        parts = (a["accepted"], a["wrong_patterns"], a["uncertified"] + a["overflow"])
        left = 0.0
        for value, color in zip(parts, (pf.OURS, pf.OURS_LIGHT, pf.OUT_SCOPE)):
            ax_b.barh(i, value / a["solved"], left=left, height=0.7, color=color, edgecolor="white",
                      linewidth=0.4)
            left += value / a["solved"]
    ax_b.set_yticks(y)
    ax_b.set_yticklabels([label(n, metas.get(n)) for n in names])
    ax_b.set_ylim(len(names) - 0.4, -0.6)
    ax_b.set_xlim(0, 1.0)
    ax_b.set_xticks([0, 0.5, 1])
    ax_b.set_xlabel("Share of solved draws")
    ax_b.set_title("Outcome", loc="left")

    ax_c = fig.add_subplot(gs[1], sharey=ax_b)
    rates = [acceptance[n]["rate"] for n in names]
    floor = min([r for r in rates if r > 0], default=1e-5) / 3.0
    for i, r in enumerate(rates):
        if r > 0:
            ax_c.plot(r, i, ls="none", marker="o", ms=3.3, color=pf.OURS)
        else:
            ax_c.text(floor * 1.3, i, "0", fontsize=5.5, color=pf.INK2, va="center")
    ax_c.set_xscale("log")
    ax_c.set_xlim(floor, 2.0)
    ax_c.set_xlabel("Accepted per drawn set")
    ax_c.set_title("Acceptance", loc="left")
    pf.grid_x(ax_c)

    ax_d = fig.add_subplot(gs[2], sharey=ax_b)
    for i, n in enumerate(names):
        if n in metas:
            ax_d.plot(metas[n]["thresholds_outside_switch_band"], i, ls="none", marker="o", ms=3.3, color=pf.OURS)
    ax_d.set_xlim(0, 1.0)
    ax_d.set_xticks([0, 0.5, 1])
    ax_d.set_xlabel("Share of thresholds")
    ax_d.set_title("Outside switch band", loc="left")
    pf.grid_x(ax_d)

    for ax, letter, dx in ((ax_b, "b", -8), (ax_c, "c", -8), (ax_d, "d", -8)):
        ax.tick_params(axis="y", length=0, labelleft=ax is ax_b)
        pf.letter(ax, letter, dx=dx)
    fig.legend(handles=[Patch(facecolor=pf.OURS, edgecolor="none", label="Accepted"),
                        Patch(facecolor=pf.OURS_LIGHT, edgecolor="none", label="Wrong Boolean states"),
                        Patch(facecolor=pf.OUT_SCOPE, edgecolor="none", label="Not certified or over call limit")],
               loc="upper center", bbox_to_anchor=(0.7, 1.0), ncol=3)
    pf.save(fig, "figS3_logic_sampling")


# ---------------------------------------------------------------------------
def report(data):
    """Pooled numbers of the text."""
    for R, per in data["scores"].items():
        networks = list(per.values())
        print(f"R = {R}: {len(networks)} networks, {sum(c['n_gt'].size for c in networks)} cases")
        for num, den, title in METRICS + (("fp_hits_random", "n_gt", "Recall of random seeds"),):
            v, lo, hi = pool_value(networks, num, den)
            print(f"  {title:<24} {v:.3f} [{lo:.3f}, {hi:.3f}]")
    print("rejected networks: " + (", ".join(sorted(data["rejected"])) or "none"))

def write_table(name, rows):
    pf.RES.mkdir(parents=True, exist_ok=True)
    with open(pf.RES / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {pf.RES / name}")


def write_results(data):
    """paper/results/logic.csv (columns of main.csv) and logic_per_k.csv (columns of per_k.csv, plus the number
    of networks and the mean true and predicted count of every bin of SCC calls). Pooled intervals resample
    networks."""
    rows = []
    for R, per in data["scores"].items():
        for name, cases in list(per.items()) + [("pooled", None)]:
            members = list(per.values()) if cases is None else [cases]
            for metric, num, den in RESULT_METRICS:
                v, lo, hi = (pool_value(members, num, den) if cases is None else network_value(cases, num, den))
                rows.append({"method": "v2", "R": R, "set": name,
                             "genes": "" if cases is None else data["metas"][name]["n_genes"],
                             "cases": sum(c["n_gt"].size for c in members), "metric": metric,
                             "value": v, "lo": lo, "hi": hi})
    write_table("logic.csv", rows)

    rows = []
    for pool, forced in (("root", 0), ("forced", 1)):
        groups = [subset(c, c["forced"] == forced) for c in data["sccs"][0].values()]
        for low, high, k in K_BINS:
            g = binned(groups, low, high)
            if not g:
                continue
            v, lo, hi = pool_value(g, "count_exact", None)
            gt, pred = (np.concatenate([c[key] for c in g]) for key in ("n_gt", "n_pred"))
            rows.append({"method": "v2", "R": 0, "pool": pool, "k": k, "cases": gt.size, "networks": len(g),
                         "value": v, "lo": lo, "hi": hi, "mean_gt": gt.mean(), "mean_pred": pred.mean()})
    write_table("logic_per_k.csv", rows)


def main():
    pf.style()
    data = load_data()
    fig11(data)
    fig12(data)
    fig_s3(data)
    report(data)
    write_results(data)

if __name__ == "__main__":
    main()
