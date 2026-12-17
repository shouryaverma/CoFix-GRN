"""Consolidated results of the paper: every number the figures and the text use, from the per-case
evaluation outputs, into paper/results/*.csv.

    PYTHONPATH=$REPO python paper/results.py

Methods
  v2        the released model (three-seed ensemble), logs/eval/ensemble
  whole     whole-network GNN, same architecture and training budget, logs/eval/whole
  majority  always one fixed point
  seed0, seed1, seed2   the ensemble's members (logs/eval/seed0, logs/eval/seed1, logs/eval/seed2), used only
            for seeds.csv and the v2 - members comparison
Test sets <a>p<b>: a root SCC of a genes forcing a downstream SCC of b genes, 500 cases each.
Groups: every set; pool_train (3p3, 2p4, 4p2), pool_unseen (the other eight); g6 .. g12 (the sets of
one network size); nov_train, nov_pair (SCC sizes the forced network trained on, new pairing), nov_root
(root size the forced network never saw), nov_down (forced size never seen), nov_both (both unseen).
Metrics: count (count_exact), fp_hd (recovered / true points, recall), fp_prec (recovered / predicted
points, precision), fp_hd_random, stable_acc.
Intervals: percentile bootstrap over cases, 10000 resamples, one resampling per set shared by every
method and R, so differences are paired; groups resample within each set.

Outputs (set names without the test_ prefix)
  main.csv               method, R, set, genes, cases, metric, value, lo, hi
  paired.csv             comparison (v2-whole, v2-majority, v2-members), R, set, metric, diff, lo, hi
  seeds.csv              R, set, metric, seed0, seed1, seed2, mean, sd, v2
  per_k.csv              method, R, pool, k (true count 1, 3, 5, 7, 9+), cases, value, lo, hi
  count_bias.csv         method, R, set, genes, mean_pred, mean_gt, over, under, pred_one
  count_distribution.csv set, k (1, 3, 5, 7, 9+, even), cases, share
  confusion.csv          method, set, k_true, k_pred, cases (R = 0, sets 3p3 and 6p6)
  selective.csv          run, R, set, alpha, threshold, cal_cov, cal_risk, test_cov, test_risk, accepted
                         (v2; per-set thresholds, pooled rows aggregate them)
  aurc.csv               run, R, set, error, aurc
  risk_coverage.csv      run, R, set, coverage, risk (200 points per curve)
  homotopy_cases.csv     set, genes, case, mixed_volume (+ solved, seconds, projected_seconds, n_gt, n_hc,
                         fp_hits, extra when logs/homotopy/summary.csv exists)
  homotopy_compare.csv   set, method (hc, v2), solved_cases, count, fp_hd, missed, cases_extra
  timing.csv             set, genes, method, device, cases, median_s, q25_s, q75_s, count, fp_hd, fp_prec
                         (when logs/timing/timing.csv exists)
  dag.csv                method, R, set, genes, cases, metric, value, lo, hi for the DAG test sets
                         (when logs/eval/ensemble/test_dag_*_r0.csv exist)
  real.csv               per published network and R (logs/real/ensemble_r<R>): count, always1,
                         count_multistable (cases with three or more fixed points), fp_hd, fp_prec, stable_acc,
                         network calls, Boolean recall of the exact solution and of ours
  real_pooled.csv        R, set (all, max_scc_2_6, max_scc_7_10, genes_*, monotone), networks, cases, metric,
                         value, lo, hi; intervals from a bootstrap over networks
  real_scope.csv         lo, hi, networks, share, evaluated: largest SCC of every parsed published model with
                         feedback (work/real/networks/networks.csv)
  ablation.csv           run, R, set, metric, value, v2, diff, lo, hi: every baselines.py run in logs/eval
                         against the ensemble on the same cases, paired bootstrap
"""
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from analysis import aurc, load_scores, ltt_threshold, selective

OUT = REPO / "paper" / "results"
SETS = ("3p3", "2p4", "4p2", "3p4", "4p3", "4p4", "3p5", "5p3", "4p5", "5p5", "6p6")
POOLS = {"pool_train": SETS[:3], "pool_unseen": SETS[3:]}
GENE_POOLS = {"g6": ("3p3", "2p4", "4p2"), "g7": ("3p4", "4p3"), "g8": ("4p4", "3p5", "5p3"),
              "g9": ("4p5",), "g10": ("5p5",), "g12": ("6p6",)}
NOVELTY = {"nov_train": ("3p3", "2p4", "4p2"), "nov_pair": ("3p4", "4p3", "4p4"), "nov_root": ("5p3",),
           "nov_down": ("3p5", "4p5"), "nov_both": ("5p5", "6p6")}
RUNS = {"v2": "logs/eval/ensemble", "whole": "logs/eval/whole", "seed0": "logs/eval/seed0",
        "seed1": "logs/eval/seed1", "seed2": "logs/eval/seed2"}
MEMBERS = ("seed0", "seed1", "seed2")
SELECT_DIR = "logs/eval/ensemble"
DAG_DIR = "logs/eval/ensemble"
DAG_SETS = {"dag_chain333": 9, "dag_chain444": 12, "dag_chain3333": 12, "dag_fanout333": 9,
            "dag_fanin333": 9, "dag_diamond3333": 12}
HC_SETS = ("3p3", "4p4", "5p5", "6p6")
ABLATIONS = ("root_only", "mlp", "decode_all", "decode_threshold", "prior", "solver_dag_b8", "solver_dag_b32",
             "solver_whole_b8", "solver_whole_b32")
ABLATION_GROUPS = {"pool_train": SETS[:3], "pool_unseen": SETS[3:], "6p6": ("6p6",), "dag_all": tuple(DAG_SETS)}
REAL_RUNS = "logs/real/ensemble_r{R}"
REAL_NETWORKS = "work/real/networks/networks.csv"
SCOPE_BINS = ((2, 6), (7, 10), (11, 15), (16, 20), (21, 30), (31, 50), (51, 100), (101, 200))
REAL_METRICS = {"count": ("ce", "one"), "always1": ("single", "one"), "count_multistable": ("ce_multi", "multi"),
                "fp_hd": ("hits", "n_gt"), "fp_prec": ("hits", "n_pred"), "stable_acc": ("sa", "sa_ok")}
REAL_GROUPS = {"all": lambda r: True, "max_scc_2_6": lambda r: r["max_scc"] <= 6,
               "max_scc_7_10": lambda r: r["max_scc"] >= 7, "genes_2_12": lambda r: r["genes"] <= 12,
               "genes_13_30": lambda r: 13 <= r["genes"] <= 30, "genes_31_up": lambda r: r["genes"] >= 31,
               "monotone": lambda r: r["monotone"] == 1}
K_BINS = ("1", "3", "5", "7", "9+")
METRICS = {"count": ("count_exact", None), "fp_hd": ("fp_hits", "n_gt"), "fp_prec": ("fp_hits", "n_pred"),
           "fp_hd_random": ("fp_hits_random", "n_gt"), "stable_acc": ("sa", "sa_ok")}
CORE = ("count", "fp_hd", "fp_prec", "stable_acc")
COMPARISONS = (("v2", "whole"), ("v2", "majority"), ("v2", "members"))
B = 10000
ALPHAS = (0.05, 0.10)
DELTA = 0.1
RS = (0, 15)
NAN = float("nan")


def genes(name):
    if name in DAG_SETS:
        return DAG_SETS[name]
    if name in GENE_POOLS:
        return int(name[1:])
    if name in SETS:
        return int(name[0]) + int(name[2])
    return ""


def k_bin(k):
    if k % 2 == 0:
        return "even"
    return str(k) if k <= 7 else "9+"


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(name, fields, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT / name} ({len(rows)} rows)")


def load_cases(path):
    rows = read_csv(path)

    def col(k, t=float):
        return np.array([t(r[k]) for r in rows])

    sa = col("stable_acc")
    return {"case": col("case", int), "n_gt": col("n_gt", int), "n_pred": col("n_pred", int),
            "count_exact": col("count_exact", int), "fp_hits": col("fp_hits", int),
            "fp_hits_random": col("fp_hits_random", int), "sa": np.nan_to_num(sa),
            "sa_ok": (~np.isnan(sa)).astype(int)}


def majority(d):
    return {"case": d["case"], "n_gt": d["n_gt"], "count_exact": (d["n_gt"] == 1).astype(int)}


def metrics_of(d):
    return tuple(METRICS) if "fp_hits" in d else ("count",)


def num_den(d, metric):
    n, dn = METRICS[metric]
    num = d[n].astype(float)
    return num, (d[dn].astype(float) if dn else np.ones(num.size))


def ratio(num, den):
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)


def interval(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return NAN, NAN
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap(data, set_order, seed0, k_methods=()):
    """(method, R, set, metric) -> (num_b [B], den_b [B], num, den); one resampling of the cases of a set
    shared by every method and R in data."""
    boot = {}
    for si, s in enumerate(set_order):
        keys = [key for key in data if key[2] == s]
        if not keys:
            continue
        n = data[keys[0]]["n_gt"].size
        idx = np.random.default_rng(seed0 + si).integers(0, n, size=(B, n), dtype=np.int32)
        for key in keys:
            d = data[key]
            for metric in metrics_of(d):
                num, den = num_den(d, metric)
                boot[key + (metric,)] = (num[idx].sum(1), den[idx].sum(1), float(num.sum()), float(den.sum()))
            if key[0] in k_methods:
                bins = np.array([k_bin(int(k)) for k in d["n_gt"]])
                for b in K_BINS:
                    mask = (bins == b).astype(float)
                    num = d["count_exact"] * mask
                    boot[key + ("k" + b,)] = (num[idx].sum(1), mask[idx].sum(1), float(num.sum()), float(mask.sum()))
    return boot


def pooled(boot, m, R, sets, metric):
    parts = [boot.get((m, R, s, metric)) for s in sets]
    if any(p is None for p in parts):
        return None
    return tuple(sum(p[i] for p in parts) for i in range(4))


def value(p):
    return p[2] / p[3] if p is not None and p[3] > 0 else NAN


def groups():
    return ([(s, (s,)) for s in SETS] + list(POOLS.items()) + list(GENE_POOLS.items())
            + list(NOVELTY.items()))


def load_run(path):
    """Per-case arrays of an evaluate.py CSV; count-only runs (baselines.py prior) give the count arrays."""
    rows = read_csv(path)
    if "fp_hits" in rows[0]:
        return load_cases(path)
    return {k: np.array([int(r[k]) for r in rows]) for k in ("case", "n_gt", "n_pred", "count_exact")}


def ablation_results():
    """ablation.csv: every baselines.py run against the ensemble on the same cases, paired bootstrap."""
    sets = SETS + tuple(DAG_SETS)
    data = {}
    for run, d in [("v2", REPO / RUNS["v2"])] + [(a, REPO / "logs" / "eval" / a) for a in ABLATIONS]:
        for R in RS:
            for s in sets:
                p = d / f"test_{s}_r{R}.csv"
                if p.exists():
                    data[(run, R, s)] = load_run(p)
    for (run, R, s), d in data.items():
        ref = data.get(("v2", R, s))
        if ref is None or not np.array_equal(d["case"], ref["case"]):
            raise RuntimeError(f"{run} R={R} {s}: cases are not aligned with v2")
    present = [a for a in ABLATIONS if any(k[0] == a for k in data)]
    if not present:
        return
    boot = bootstrap(data, list(sets), 3000)
    rows = []
    for run in present:
        for R in RS:
            for name, group in ABLATION_GROUPS.items():
                for metric in CORE:
                    pa, pb = pooled(boot, "v2", R, group, metric), pooled(boot, run, R, group, metric)
                    if pa is None or pb is None:
                        continue
                    lo, hi = interval(ratio(pa[0], pa[1]) - ratio(pb[0], pb[1]))
                    rows.append({"run": run, "R": R, "set": name, "metric": metric, "value": value(pb),
                                 "v2": value(pa), "diff": value(pa) - value(pb), "lo": lo, "hi": hi})
    write_csv("ablation.csv", ["run", "R", "set", "metric", "value", "v2", "diff", "lo", "hi"], rows)


def real_results():
    """real.csv: every published network and R; real_pooled.csv: pooled metrics with intervals from a bootstrap
    over networks, since the cases of one network share its topology; real_scope.csv: largest SCC of every
    parsed published model with feedback, and how many were evaluated."""
    nets = REPO / REAL_NETWORKS
    if nets.exists():
        parsed = [r for r in read_csv(nets) if r["max_scc"] and int(r["max_scc"]) >= 2]
        rows = []
        for lo, hi in SCOPE_BINS:
            g = [r for r in parsed if lo <= int(r["max_scc"]) <= hi]
            rows.append({"lo": lo, "hi": hi, "networks": len(g), "share": len(g) / max(len(parsed), 1),
                         "evaluated": sum(r["status"] == "selected" for r in g)})
        write_csv("real_scope.csv", ["lo", "hi", "networks", "share", "evaluated"], rows)
    per, sums = [], {}
    for R in RS:
        d = REPO / REAL_RUNS.format(R=R)
        if not (d / "summary.csv").exists():
            continue
        for n in read_csv(d / "summary.csv"):
            c = read_csv(d / f"{n['name']}.csv")
            ngt = np.array([int(r["n_gt"]) for r in c])
            ce = np.array([int(r["count_exact"]) for r in c])
            sa = np.array([float(r["stable_acc"]) for r in c])
            multi = ngt >= 3
            s = {"one": float(ngt.size), "ce": float(ce.sum()), "single": float((ngt == 1).sum()),
                 "ce_multi": float(ce[multi].sum()), "multi": float(multi.sum()),
                 "hits": float(sum(int(r["fp_hits"]) for r in c)), "n_gt": float(ngt.sum()),
                 "n_pred": float(sum(int(r["n_pred"]) for r in c)), "sa": float(np.nan_to_num(sa).sum()),
                 "sa_ok": float((~np.isnan(sa)).sum())}
            sums[(R, n["name"])] = s
            row = {"name": n["name"], "R": R, "genes": int(n["genes"]), "max_scc": int(n["max_scc"]),
                   "monotone": int(n["monotone"]), "cases": int(ngt.size)}
            row.update({m: s[a] / s[b] if s[b] > 0 else NAN for m, (a, b) in REAL_METRICS.items()})
            row.update(net_calls=float(np.mean([float(r["n_net_calls"]) for r in c])),
                       bool_states_drawn=n["bool_states_drawn"], bool_recall_gt=n["bool_recall_gt"],
                       bool_recall_pred=n["bool_recall_pred"])
            per.append(row)
    if not per:
        return
    write_csv("real.csv", list(per[0].keys()), per)
    rows = []
    for R in RS:
        for gname, keep in REAL_GROUPS.items():
            sub = [r for r in per if r["R"] == R and keep(r)]
            if not sub:
                continue
            rng = np.random.default_rng(5000 + R)
            idx = rng.integers(0, len(sub), size=(B, len(sub)))
            for metric, (a, b) in REAL_METRICS.items():
                num = np.array([sums[(R, r["name"])][a] for r in sub])
                den = np.array([sums[(R, r["name"])][b] for r in sub])
                lo, hi = interval(ratio(num[idx].sum(1), den[idx].sum(1)))
                rows.append({"R": R, "set": gname, "networks": len(sub), "cases": int(sum(r["cases"] for r in sub)),
                             "metric": metric, "value": num.sum() / den.sum() if den.sum() > 0 else NAN,
                             "lo": lo, "hi": hi})
            for which in ("gt", "pred"):
                v = np.array([float(r[f"bool_recall_{which}"]) for r in sub if r[f"bool_recall_{which}"] != ""])
                if v.size:
                    lo, hi = interval(v[rng.integers(0, v.size, size=(B, v.size))].mean(1))
                    rows.append({"R": R, "set": gname, "networks": int(v.size), "cases": "",
                                 "metric": f"bool_recall_{which}", "value": float(v.mean()), "lo": lo, "hi": hi})
    write_csv("real_pooled.csv", ["R", "set", "networks", "cases", "metric", "value", "lo", "hi"], rows)


def main():
    data = {}
    for m, d in RUNS.items():
        for R in RS:
            for s in SETS:
                data[(m, R, s)] = load_cases(REPO / d / f"test_{s}_r{R}.csv")
    for R in RS:
        for s in SETS:
            ref = data[("v2", R, s)]
            for m in RUNS:
                if not np.array_equal(data[(m, R, s)]["case"], ref["case"]):
                    raise RuntimeError(f"{m} R={R} {s}: cases are not aligned with v2")
            data[("majority", R, s)] = majority(ref)
    boot = bootstrap(data, SETS, 1000, k_methods=("v2", "whole"))
    all_groups = groups()

    def cases(sets):
        return int(sum(data[("v2", 0, s)]["n_gt"].size for s in sets))

    rows = []
    for m in ("v2", "whole", "majority"):
        for R in RS:
            for metric in (("count",) if m == "majority" else tuple(METRICS)):
                for name, sets in all_groups:
                    p = pooled(boot, m, R, sets, metric)
                    lo, hi = interval(ratio(p[0], p[1]))
                    rows.append({"method": m, "R": R, "set": name, "genes": genes(name), "cases": cases(sets),
                                 "metric": metric, "value": value(p), "lo": lo, "hi": hi})
    write_csv("main.csv", ["method", "R", "set", "genes", "cases", "metric", "value", "lo", "hi"], rows)

    rows = []
    for a, b in COMPARISONS:
        for R in RS:
            for metric in (("count",) if b == "majority" else CORE):
                for name, sets in all_groups:
                    pa = pooled(boot, a, R, sets, metric)
                    ra_b, ra = ratio(pa[0], pa[1]), value(pa)
                    if b == "members":
                        parts = [pooled(boot, mm, R, sets, metric) for mm in MEMBERS]
                        rb_b = np.mean([ratio(p[0], p[1]) for p in parts], axis=0)
                        rb = float(np.mean([value(p) for p in parts]))
                    else:
                        pb = pooled(boot, b, R, sets, metric)
                        rb_b, rb = ratio(pb[0], pb[1]), value(pb)
                    lo, hi = interval(ra_b - rb_b)
                    rows.append({"comparison": f"{a}-{b}", "R": R, "set": name, "metric": metric,
                                 "diff": ra - rb, "lo": lo, "hi": hi})
    write_csv("paired.csv", ["comparison", "R", "set", "metric", "diff", "lo", "hi"], rows)

    rows = []
    for R in RS:
        for name, sets in all_groups:
            for metric in CORE:
                vals = {m: value(pooled(boot, m, R, sets, metric)) for m in MEMBERS + ("v2",)}
                mem = np.array([vals[m] for m in MEMBERS])
                rows.append({"R": R, "set": name, "metric": metric, **{m: vals[m] for m in MEMBERS},
                             "mean": float(mem.mean()), "sd": float(mem.std(ddof=1)), "v2": vals["v2"]})
    write_csv("seeds.csv", ["R", "set", "metric", "seed0", "seed1", "seed2", "mean", "sd", "v2"], rows)

    rows = []
    for m in ("v2", "whole"):
        for R in RS:
            for pool, sets in POOLS.items():
                for b in K_BINS:
                    p = pooled(boot, m, R, sets, "k" + b)
                    lo, hi = interval(ratio(p[0], p[1]))
                    rows.append({"method": m, "R": R, "pool": pool, "k": b, "cases": int(p[3]),
                                 "value": value(p), "lo": lo, "hi": hi})
    write_csv("per_k.csv", ["method", "R", "pool", "k", "cases", "value", "lo", "hi"], rows)

    rows = []
    bias_groups = [(s, (s,)) for s in SETS] + list(GENE_POOLS.items())
    for m in ("v2", "whole"):
        for R in RS:
            for name, sets in bias_groups:
                n_pred = np.concatenate([data[(m, R, s)]["n_pred"] for s in sets])
                n_gt = np.concatenate([data[(m, R, s)]["n_gt"] for s in sets])
                rows.append({"method": m, "R": R, "set": name, "genes": genes(name), "mean_pred": n_pred.mean(),
                             "mean_gt": n_gt.mean(), "over": np.mean(n_pred > n_gt), "under": np.mean(n_pred < n_gt),
                             "pred_one": np.mean(n_pred == 1)})
    write_csv("count_bias.csv", ["method", "R", "set", "genes", "mean_pred", "mean_gt", "over", "under",
                                 "pred_one"], rows)

    rows = []
    for name, sets in bias_groups:
        bins = [k_bin(int(k)) for s in sets for k in data[("v2", 0, s)]["n_gt"]]
        for b in K_BINS + ("even",):
            rows.append({"set": name, "k": b, "cases": bins.count(b), "share": bins.count(b) / len(bins)})
    write_csv("count_distribution.csv", ["set", "k", "cases", "share"], rows)

    rows = []
    for m in ("v2", "whole"):
        for s in ("3p3", "6p6"):
            d = data[(m, 0, s)]
            pairs = [(k_bin(int(t)), k_bin(int(p))) for t, p in zip(d["n_gt"], d["n_pred"])]
            for bt in K_BINS + ("even",):
                for bp in K_BINS + ("even",):
                    rows.append({"method": m, "set": s, "k_true": bt, "k_pred": bp, "cases": pairs.count((bt, bp))})
    write_csv("confusion.csv", ["method", "set", "k_true", "k_pred", "cases"], rows)

    sel_rows, aurc_rows, rc_rows = [], [], []
    sel_groups = list(POOLS.items()) + list(GENE_POOLS.items())
    curve_groups = [(s, (s,)) for s in SETS] + sel_groups
    for R in RS:
        scores = {s: (load_scores(REPO / SELECT_DIR / f"cal_{s}_r{R}.csv"),
                      load_scores(REPO / SELECT_DIR / f"test_{s}_r{R}.csv")) for s in SETS}
        for alpha in ALPHAS:
            acc = {}
            for s in SETS:
                (cc, ce), (tc, te) = scores[s]
                thr = ltt_threshold(cc, ce, alpha, DELTA)
                c_cov, c_risk, _, _ = selective(cc, ce, thr)
                t_cov, t_risk, n_acc, n_err = selective(tc, te, thr)
                acc[s] = (tc.size, n_acc, n_err)
                sel_rows.append({"run": "v2", "R": R, "set": s, "alpha": alpha, "threshold": thr,
                                 "cal_cov": c_cov, "cal_risk": c_risk, "test_cov": t_cov, "test_risk": t_risk,
                                 "accepted": n_acc})
            for name, sets in sel_groups:
                n = sum(acc[s][0] for s in sets)
                n_acc = sum(acc[s][1] for s in sets)
                n_err = sum(acc[s][2] for s in sets)
                sel_rows.append({"run": "v2", "R": R, "set": name, "alpha": alpha, "threshold": "",
                                 "cal_cov": "", "cal_risk": "", "test_cov": n_acc / n,
                                 "test_risk": n_err / n_acc if n_acc else NAN, "accepted": n_acc})
        for name, sets in curve_groups:
            conf = np.concatenate([scores[s][1][0] for s in sets])
            err = np.concatenate([scores[s][1][1] for s in sets])
            aurc_rows.append({"run": "v2", "R": R, "set": name, "error": err.mean(), "aurc": aurc(conf, err)})
            order = np.argsort(-conf, kind="stable")
            risk = np.cumsum(err[order]) / np.arange(1, conf.size + 1)
            for i in np.unique(np.linspace(0, conf.size - 1, 200).astype(int)):
                rc_rows.append({"run": "v2", "R": R, "set": name, "coverage": (i + 1) / conf.size, "risk": risk[i]})
    write_csv("selective.csv", ["run", "R", "set", "alpha", "threshold", "cal_cov", "cal_risk", "test_cov",
                                "test_risk", "accepted"], sel_rows)
    write_csv("aurc.csv", ["run", "R", "set", "error", "aurc"], aurc_rows)
    write_csv("risk_coverage.csv", ["run", "R", "set", "coverage", "risk"], rc_rows)

    summary_path = REPO / "logs" / "homotopy" / "summary.csv"
    summary = {}
    if summary_path.exists():
        for r in read_csv(summary_path):
            summary[(r["set"].replace("test_", ""), int(r["case"]))] = r
    rows = []
    for s in HC_SETS:
        mv = np.load(REPO / "work" / "homotopy" / f"test_{s}" / "mixed_volume.npz")["mixed_volume"]
        for i, v in enumerate(mv):
            row = {"set": s, "genes": genes(s), "case": i, "mixed_volume": int(v)}
            if summary:
                r = summary[(s, i)]
                row.update({"solved": int(r["solved"]), "seconds": float(r["seconds"]),
                            "projected_seconds": float(r["projected_seconds"]), "n_gt": int(r["n_gt"]),
                            "n_hc": int(r["n_pred"]), "fp_hits": int(r["fp_hits"]), "extra": int(r["extra"])})
            rows.append(row)
    fields = ["set", "genes", "case", "mixed_volume"]
    if summary:
        fields += ["solved", "seconds", "projected_seconds", "n_gt", "n_hc", "fp_hits", "extra"]
    write_csv("homotopy_cases.csv", fields, rows)

    if summary:
        rows = []
        for s in HC_SETS:
            solved = [i for i in range(100) if (s, i) in summary and summary[(s, i)]["solved"] == "1"]
            if not solved:
                continue
            hc = [summary[(s, i)] for i in solved]
            n_gt = sum(int(r["n_gt"]) for r in hc)
            hc_fp = sum(int(r["fp_hits"]) for r in hc) / max(n_gt, 1)
            rows.append({"set": s, "method": "hc", "solved_cases": len(solved),
                         "count": np.mean([int(r["count_exact"]) for r in hc]), "fp_hd": hc_fp,
                         "missed": 1.0 - hc_fp, "cases_extra": sum(int(r["extra"]) > 0 for r in hc)})
            d = data[("v2", 0, s)]
            sel = np.array(solved)
            rows.append({"set": s, "method": "v2", "solved_cases": len(solved),
                         "count": d["count_exact"][sel].mean(),
                         "fp_hd": d["fp_hits"][sel].sum() / max(d["n_gt"][sel].sum(), 1), "missed": "",
                         "cases_extra": ""})
        write_csv("homotopy_compare.csv", ["set", "method", "solved_cases", "count", "fp_hd", "missed",
                                           "cases_extra"], rows)

    timing_path = REPO / "logs" / "timing" / "timing.csv"
    if timing_path.exists():
        t = read_csv(timing_path)
        rows = []
        for key in sorted({(r["set"], r["method"], r["device"]) for r in t}):
            g = [r for r in t if (r["set"], r["method"], r["device"]) == key]
            sec = np.array([float(r["seconds"]) for r in g])
            n_gt = sum(int(r["n_gt"]) for r in g)
            n_pred = sum(int(r["n_pred"]) for r in g)
            hits = sum(int(r["fp_hits"]) for r in g)
            rows.append({"set": key[0].replace("test_", ""), "genes": int(g[0]["genes"]), "method": key[1],
                         "device": key[2], "cases": len(g), "median_s": float(np.median(sec)),
                         "q25_s": float(np.percentile(sec, 25)), "q75_s": float(np.percentile(sec, 75)),
                         "count": np.mean([int(r["count_exact"]) for r in g]),
                         "fp_hd": hits / max(n_gt, 1), "fp_prec": hits / max(n_pred, 1)})
        write_csv("timing.csv", ["set", "genes", "method", "device", "cases", "median_s", "q25_s", "q75_s",
                                 "count", "fp_hd", "fp_prec"], rows)

    dag_data = {}
    for s in DAG_SETS:
        for R in RS:
            p = REPO / DAG_DIR / f"test_{s}_r{R}.csv"
            if p.exists():
                dag_data[("v2", R, s)] = load_cases(p)
                dag_data[("majority", R, s)] = majority(dag_data[("v2", R, s)])
    if dag_data:
        dboot = bootstrap(dag_data, list(DAG_SETS), 2000)
        present = [s for s in DAG_SETS if ("v2", 0, s) in dag_data]
        dgroups = [(s, (s,)) for s in present] + ([("dag_all", tuple(present))] if present else [])
        rows = []
        for m in ("v2", "majority"):
            for R in RS:
                for metric in (("count",) if m == "majority" else CORE):
                    for name, sets in dgroups:
                        p = pooled(dboot, m, R, sets, metric)
                        if p is None:
                            continue
                        lo, hi = interval(ratio(p[0], p[1]))
                        rows.append({"method": m, "R": R, "set": name, "genes": genes(name),
                                     "cases": int(sum(dag_data[("v2", R, s)]["n_gt"].size for s in sets)),
                                     "metric": metric, "value": value(p), "lo": lo, "hi": hi})
        write_csv("dag.csv", ["method", "R", "set", "genes", "cases", "metric", "value", "lo", "hi"], rows)

    real_results()
    ablation_results()


if __name__ == "__main__":
    main()