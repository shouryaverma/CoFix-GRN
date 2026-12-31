"""Verified inference for unified CoFix-GRN checkpoints: the ensemble proposes, damped log-space Newton
verifies, and midpoints/flips/gauge-rescalings complete the set until the Brouwer index sum closes.

    PYTHONPATH=$REPO python validation/scripts/verify.py score \
        --data_dir work/validation/racipe/all \
        --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
        --out_dir logs/validation/racipe/verified_all
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
_REPO_DIR = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_DIR not in sys.path:
    sys.path.insert(0, _REPO_DIR)

import validate  # noqa: E402
from network import LOGS, torch_device  # noqa: E402
from validate import aggregate, network_summary, score_network, write_csv  # noqa: E402
from assemble import infer_scc, scc_batch  # noqa: E402
from model import decode_position, newton_refine, ode_rhs  # noqa: E402
from solver import prepare_params, root_properties  # noqa: E402
from evaluate import seeded_generator  # noqa: E402

RESID_TOL = 1e-8
DEDUP_TOL = 0.01
MIDPOINT_ROUNDS = 2
GAUGE_DECADES = 1.0


class VerifiedPipeline(validate.real_grn.RealPipeline):
    def __init__(self, ckpts, device, args):
        super().__init__(ckpts, device, args.refine_steps, args.max_calls)
        self.args = args
        self.rng = np.random.default_rng(args.seed)
        self.stats = {"calls": 0, "complete": 0, "after_midpoints": 0, "after_gauge": 0, "fallback": 0}

    def infer_batch(self, scc, u_batch):
        self.calls += len(u_batch)
        if self.calls > self.max_calls:
            raise validate.real_grn.TooManyCalls()
        if scc.n == 1:
            return [validate.real_grn.one_gene_points(scc.P[0] * u[0], scc.K[0], scc.adj_intra[0, 0],
                                                      scc.T[0, 0], scc.nh[0, 0], scc.F[0, 0]) for u in u_batch]
        return [self.verified(scc, u) for u in u_batch]

    def network_points(self, scc, u, unit=None):
        """[M * K, n] positions of every slot of every ensemble member, in the SCC's own units."""
        if unit is not None:
            scc = copy.copy(scc)
            scc.P = scc.P * unit
            scc.T = np.where(scc.adj_intra != 0, scc.T * unit[:, None], 1.0)
        batch = scc_batch(scc, u, self.device)
        xmax = batch["xmax"].double().unsqueeze(1)
        members = self.model.members if hasattr(self.model, "members") else [self.model]
        with torch.no_grad():
            pts = [decode_position(m(batch)["pos"].double(), xmax)[0] for m in members]
        x = torch.cat(pts).cpu().numpy()
        return x / unit if unit is not None else x

    def random_points(self, scc, u, count):
        lo, hi = self.box(scc, u)
        return np.exp(self.rng.uniform(np.log(lo), np.log(hi), (count, scc.n)))

    def box(self, scc, u):
        P = scc.P * u
        edge = scc.adj_intra != 0
        lo = P / scc.K * np.where(edge, np.minimum(scc.F, 1.0), 1.0).prod(axis=0)
        hi = P / scc.K * np.where(edge, np.maximum(scc.F, 1.0), 1.0).prod(axis=0)
        return lo, hi

    def head_count(self, scc, u):
        batch = scc_batch(scc, u, self.device)
        with torch.no_grad():
            out = self.model(batch)
        logits = out["count_logit"].float()[0]
        logits[torch.arange(len(logits)) % 2 == 0] = float("-inf")
        return int(logits.argmax())

    def flipped(self, found, stab, scc, u):
        lo, hi = self.box(scc, u)
        starts = []
        for x, s in zip(found, stab):
            if int(s) not in validate.STABLE:
                continue
            for g in range(scc.n):
                y = np.array(x, dtype=np.float64)
                y[g] = lo[g] if np.log(y[g] / lo[g]) > np.log(hi[g] / y[g]) else hi[g]
                starts.append(y)
        return np.asarray(starts).reshape(-1, scc.n)

    def params(self, scc, u):
        par = {"adj": scc.adj_intra[None].astype(np.float64), "P": (scc.P * u)[None].astype(np.float64),
               "K": scc.K[None].astype(np.float64), "T": scc.T[None].astype(np.float64),
               "nh": scc.nh[None].astype(np.float64), "F": scc.F[None].astype(np.float64)}
        return prepare_params(par, 0.05, self.device)

    def polish(self, starts, p):
        if not len(starts):
            return np.zeros((0, p["P"].shape[1]))
        x = torch.as_tensor(starts, dtype=torch.float64, device=self.device).unsqueeze(0)
        x = torch.minimum(torch.maximum(x, 1e-12 * p["xmax"].unsqueeze(1)), p["xmax"].unsqueeze(1))
        mask = torch.ones(1, x.shape[2], dtype=torch.bool, device=self.device)
        x = newton_refine(x, p["P"], p["K"], p["xmax"], p["adj"], p["T"], p["nh"], p["F"], mask, self.args.newton)
        f = ode_rhs(x, p["P"], p["K"], p["adj"], p["T"], p["nh"], p["F"])
        scale = f.abs() + 2.0 * p["K"].unsqueeze(1) * x
        ok = ((f.abs() / scale).amax(dim=-1) < RESID_TOL) & torch.isfinite(x).all(dim=-1)
        return x[0][ok[0]].cpu().numpy()

    @staticmethod
    def merge(found, new):
        for x in new:
            lx = np.log10(np.maximum(x, 1e-300))
            if not any(np.max(np.abs(lx - np.log10(np.maximum(y, 1e-300)))) < DEDUP_TOL for y in found):
                found.append(x)
        return found

    def classify(self, found, p):
        pr = root_properties([np.asarray(found)], p)
        return pr["stab"], int(pr["bsum"][0]), bool(pr["cons"][0])

    def verified(self, scc, u):
        self.stats["calls"] += 1
        p = self.params(scc, u)
        network = self.args.proposals == "network"
        starts = self.network_points(scc, u) if network else self.random_points(scc, u, self.args.random_starts)
        found = self.merge([], self.polish(starts, p))
        if not found:
            self.stats["fallback"] += 1
            return infer_scc(scc, u, self.model, self.device, self.refine_steps)
        stab, index, cons = self.classify(found, p)
        if self.args.flips:
            found = self.merge(found, self.polish(self.flipped(found, stab, scc, u), p))
            stab, index, cons = self.classify(found, p)
        stage = "complete"
        for r in range(MIDPOINT_ROUNDS):
            if cons and not (self.args.midpoints and r == 0):
                break
            logs = np.log(np.asarray(found))
            i, j = np.triu_indices(len(found), 1)
            mids = np.exp(0.5 * (logs[i] + logs[j]))
            found = self.merge(found, self.polish(mids, p))
            stab, index, cons = self.classify(found, p)
            stage = "after_midpoints"
        target = self.head_count(scc, u) if self.args.search == "head" else 0
        for _ in range(self.args.gauges):
            if cons and len(found) >= target and self.args.search != "always":
                break
            if network:
                unit = 10.0 ** self.rng.uniform(-GAUGE_DECADES, GAUGE_DECADES, scc.n)
                more = self.network_points(scc, u, unit)
            else:
                more = self.random_points(scc, u, self.args.random_starts)
            found = self.merge(found, self.polish(more, p))
            stab, index, cons = self.classify(found, p)
            stage = "after_gauge"
        if cons:
            self.stats[stage] += 1
        return [(np.asarray(x), int(s), 1.0) for x, s in zip(found, stab)]


def run_score(args):
    device = torch_device(args.no_cuda)
    pipe = VerifiedPipeline(args.ckpts, device, args)
    validate.infer_scc = lambda scc, u, model, dev, steps, **kw: pipe.verified(scc, u)
    gen = seeded_generator(device, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dirs = sorted(p.parent for p in args.data_dir.glob("*/meta.json"))
    if args.networks:
        dirs = [d for d in dirs if d.name in args.networks]
    table, all_rows = [], []
    for d in dirs:
        t0 = time.time()
        pipe.stats = dict.fromkeys(pipe.stats, 0)
        meta, rows, scc_rows = score_network(d, pipe, args, gen, device)
        write_csv(args.out_dir / f"{d.name}.csv", rows)
        write_csv(args.out_dir / f"{d.name}_scc.csv", scc_rows)
        s = network_summary(meta, rows, scc_rows)
        s["stats"] = dict(pipe.stats)
        table.append(s)
        all_rows += rows
        print(f"{d.name:<14} cases {s['cases']:4d} | count {s['count_exact']:.3f} recall {s['recall']:.3f} "
              f"precision {s['precision']:.3f} stable recall {s['stable_recall']:.3f} stable precision "
              f"{s['stable_precision']:.3f} | median {s['median_seconds'] * 1e3:.0f} ms "
              f"({time.time() - t0:.0f} s) {pipe.stats}", flush=True)
    result = {"networks": table, "pooled": aggregate(all_rows),
              "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    (args.out_dir / "summary.json").write_text(json.dumps(result, indent=2, default=str))
    write_csv(args.out_dir / "summary.csv", [{k: v for k, v in s.items() if k != "stats"} for s in table])


def main():
    ap = argparse.ArgumentParser(description="Verified inference with unified CoFix-GRN checkpoints")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("score")
    p.add_argument("--data_dir", type=Path, required=True)
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--table_cache_dir", type=Path, default=None)
    p.add_argument("--networks", nargs="*", default=None)
    p.add_argument("--proposals", choices=("network", "random"), default="network")
    p.add_argument("--random_starts", type=int, default=48)
    p.add_argument("--midpoints", type=int, default=1)
    p.add_argument("--flips", type=int, default=1)
    p.add_argument("--newton", type=int, default=40)
    p.add_argument("--gauges", type=int, default=4)
    p.add_argument("--search", choices=("index", "head", "always"), default="index")
    p.add_argument("--refine_steps", type=int, default=15)
    p.add_argument("--tol", type=float, default=0.5)
    p.add_argument("--max_calls", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_cuda", action="store_true")
    args = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    run_score(args)


if __name__ == "__main__":
    main()
