"""Baselines and ablations on the composition datasets. Every command writes the per-case CSV and JSON
summary of evaluate.py, so analysis.py bootstrap and paper/results.py read the outputs like any run.

    python baselines.py train_mlp --cache_dir work/full/corpusA/cache --out_dir work/train/mlp_seed0
    python baselines.py pipeline --root release/root_seed0.pt release/root_seed1.pt release/root_seed2.pt \
        --forced none --eval_dir work/full/compositions/test_6p6 --refine_steps 0 \
        --out_csv logs/eval/root_only/test_6p6_r0.csv
    python baselines.py pipeline --root work/train/mlp_seed0/best.pt --forced none \
        --eval_dir work/full/compositions/test_6p6 --refine_steps 0 --out_csv logs/eval/mlp/test_6p6_r0.csv
    python baselines.py pipeline --root release/root_seed0.pt release/root_seed1.pt release/root_seed2.pt \
        --forced release/forced_seed0.pt release/forced_seed1.pt release/forced_seed2.pt --decode all \
        --eval_dir work/full/compositions/test_6p6 --refine_steps 0 --out_csv logs/eval/decode_all/test_6p6_r0.csv
    python baselines.py prior --cache_dir work/full/corpusA/cache --eval_dir work/full/compositions/test_6p6 \
        --out_csv logs/eval/prior/test_6p6_r0.csv
    python baselines.py solver --scope dag --budget 8 --eval_dir work/full/compositions/test_6p6 \
        --out_csv logs/eval/solver_dag_b8/test_6p6_r0.csv

Runs and what each removes from the method
  root_only          the forced network: every SCC goes to the root network with production P * u (a
                     constant forcing only rescales production, so this is the same fixed-point problem
                     without the forcing-specific network)
  mlp                message passing: a residual MLP on the flattened padded SCC with the root network's
                     outputs, set loss, slots and training budget, composed like root_only
  decode_all         the odd-count constraint: k is the argmax over every count
  decode_threshold   the count head: k is the number of slots with existence probability above 0.5
  prior              the parameters: per SCC the most frequent count of its (genes, Thomas class) among the
                     certified Corpus A training samples, multiplied along the DAG; counts only
  solver_<scope>_b<B>  learning: one round of the label solver from B random seeds, no corner seeds, per SCC
                     along the DAG (dag, assemble.solve_dag) or on the whole network (whole)
The confidence column of pipeline runs is the probability of the decoded odd count, as in the release.
Elsewhere: the whole-network GNN (evaluate.py whole), always one fixed point (paper/results.py), Newton
from random seeds (fp_hits_random of every run), single seeds against the ensemble (jobs/evaluate.sh).
"""
import argparse
import csv
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

from assemble import (DEDUP_TOL, CountRecorder, Ensemble, assemble_global_fps, decompose_grn, infer_scc,
                      scc_batch, solve_dag, thomas_class, walk_dag)
from data import (CASE_KEYS, N_MAX, NUM_STABILITY, SPLIT_TRAIN, SPLIT_VAL, case_fixed_points, describe_root,
                  make_root_loader, open_root_cache)
from evaluate import case_row, load_cases, pick_device, seeded_generator, write_rows
from model import FORCED_TOL, decode_position, load_forced_net, load_root_net, newton_refine
from solver import SolverConfig, solve_draws
from train import (EMA, RootConfig, SetCriterion, append_csv, as_bool, autocast_ctx, build_optimizer,
                   build_scheduler, check_labels, describe_model, format_metrics, get_device, set_seed, to_device,
                   write_json)
from train import evaluate as evaluate_split


# ---------------------------------------------------------------------------
# 1. MLP set predictor (no graph structure)
# ---------------------------------------------------------------------------
@dataclass
class MLPConfig(RootConfig):
    arch: str = "mlp"
    hidden: int = 1472                  # about the root network's 10.4M parameters at 4 layers
    layers: int = 4


class MLPNet(nn.Module):
    """The padded SCC flattened into one vector (per gene log P, log K, log xmax, mask; per ordered pair
    activation, repression, log T, n, log F; the positive-loop flag), a residual MLP, and every output of
    RootNet read off one linear layer. Not permutation invariant: the ablation of message passing."""

    def __init__(self, cfg):
        super().__init__()
        self.K = cfg.max_fp
        self.n_slot = 1 + NUM_STABILITY + 2 * N_MAX
        d_in = 4 * N_MAX + 5 * N_MAX * N_MAX + 1
        self.inp = nn.Linear(d_in, cfg.hidden)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(cfg.hidden), nn.Linear(cfg.hidden, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout))
            for _ in range(cfg.layers)])
        self.norm = nn.LayerNorm(cfg.hidden)
        self.out = nn.Linear(cfg.hidden, self.K * self.n_slot + 2 * (cfg.max_fp + 1))

    @staticmethod
    def features(batch):
        node_mask = batch["node_mask"]
        nb = node_mask.shape[1]
        m = node_mask.float()
        adj = batch["adj"]
        edge = (adj != 0).float()
        node = torch.stack([torch.log(batch["P"].float()) / 5.0 * m, torch.log(batch["K"].float()) / 5.0 * m,
                            torch.log(batch["xmax"].float()) / 10.0 * m, m], dim=-1)
        pair = torch.stack([(adj > 0).float(), (adj < 0).float(), torch.log(batch["T"].float()) / 3.0 * edge,
                            batch["nh"].float() / 5.0 * edge, torch.log(batch["F"].float()) / 5.0 * edge], dim=-1)
        pad = N_MAX - nb
        node = Fnn.pad(node, (0, 0, 0, pad))
        pair = Fnn.pad(pair, (0, 0, 0, pad, 0, pad))
        return torch.cat([node.flatten(1), pair.flatten(1), batch["has_pos_fb"].float().view(-1, 1)], dim=-1)

    def forward(self, batch):
        nb = batch["node_mask"].shape[1]
        h = self.inp(self.features(batch))
        for blk in self.blocks:
            h = h + blk(h)
        # outputs in float32 under bf16 autocast, as RootNet's heads
        with torch.autocast(device_type=h.device.type, enabled=False):
            o = self.out(self.norm(h.float()))
        B, K, S = o.shape[0], self.K, NUM_STABILITY
        slots = o[:, :K * self.n_slot].view(B, K, self.n_slot)
        counts = o[:, K * self.n_slot:]
        return {
            "exist_logit": slots[..., 0],
            "stab_logit": slots[..., 1:1 + S],
            "pos": torch.sigmoid(slots[..., 1 + S:1 + S + N_MAX][..., :nb]),
            "charpoly": slots[..., 1 + S + N_MAX:],
            "count_logit": counts[:, :K + 1],
            "stable_count_logit": counts[:, K + 1:],
        }


def parse_mlp_config(argv):
    ap = argparse.ArgumentParser(prog="baselines.py train_mlp")
    for f in fields(MLPConfig):
        ap.add_argument(f"--{f.name}", type=as_bool if isinstance(f.default, bool) else type(f.default),
                        default=f.default)
    return MLPConfig(**vars(ap.parse_args(argv)))


def train_mlp(cfg):
    """train.run_train for the root network with MLPNet in its place; best.pt in the release format."""
    set_seed(cfg.seed)
    device = get_device()
    os.makedirs(cfg.out_dir, exist_ok=True)
    train_ds, train_loader = make_root_loader(cfg, SPLIT_TRAIN, train=True)
    val_ds, val_loader = make_root_loader(cfg, SPLIT_VAL, train=False)
    describe_root(train_ds, "train")
    describe_root(val_ds, "val")
    check_labels(val_loader, device)
    model = MLPNet(cfg).to(device)
    write_json(os.path.join(cfg.out_dir, "config.json"), asdict(cfg))
    print(f"device {device}", flush=True)
    describe_model(model)

    criterion = SetCriterion(cfg)
    opt = build_optimizer(model, cfg)
    sched = build_scheduler(opt, cfg)
    ema = EMA(model, cfg.ema_decay)
    params = [p for p in model.parameters() if p.requires_grad]
    start_epoch, best = 0, -math.inf
    last_path = os.path.join(cfg.out_dir, "last.pt")
    best_path = os.path.join(cfg.out_dir, "best.pt")
    if cfg.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch, best = ck["epoch"], ck["best"]
        print(f"resumed at epoch {start_epoch}", flush=True)

    log_path = os.path.join(cfg.out_dir, "log.csv")
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        window, n_window, epoch_sum, n_epoch = {}, 0, {}, 0
        for it, batch in enumerate(train_loader):
            batch = to_device(batch, device)
            with autocast_ctx(cfg, device):
                out = model(batch)
                loss, logs, _ = criterion(out, batch)
            if not torch.isfinite(loss):
                print(f"non-finite loss at epoch {epoch} iteration {it}; step skipped", flush=True)
                opt.zero_grad(set_to_none=True)
                sched.step()
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            logs["grad_norm"] = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip).detach()
            opt.step()
            sched.step()
            ema.update(model)
            for k, v in logs.items():
                window[k] = window.get(k, 0.0) + v
                epoch_sum[k] = epoch_sum.get(k, 0.0) + v
            n_window += 1
            n_epoch += 1
            if (it + 1) % cfg.log_every == 0:
                msg = " ".join(f"{k} {(v / n_window).item():.4f}" for k, v in window.items())
                print(f"epoch {epoch + 1} it {it + 1}/{cfg.steps_per_epoch} lr {sched.get_last_lr()[0]:.2e} | {msg}",
                      flush=True)
                window, n_window = {}, 0

        with ema.applied(model):
            val_losses, overall, _, calib = evaluate_split(model, criterion, val_loader, device, cfg)
        row = {"epoch": epoch + 1, "lr": sched.get_last_lr()[0]}
        row.update({f"train/loss_{k}": (v / max(n_epoch, 1)).item() for k, v in epoch_sum.items()})
        row.update({f"val/loss_{k}": v for k, v in val_losses.items()})
        row.update({f"val/{k}": v for k, v in overall.items()})
        row["val/exist_ece"] = calib["ece"]
        print(f"epoch {epoch + 1} | val loss {val_losses['total']:.4f} | {format_metrics(overall)}"
              f" | ece {calib['ece']:.4f}", flush=True)
        append_csv(log_path, row)
        score = overall["count_exact"] + overall["fp_recall"]
        if score > best:
            best = score
            torch.save({"cfg": asdict(cfg), "weights": dict(ema.shadow), "epoch": epoch + 1, "best": best}, best_path)
        torch.save({"model": model.state_dict(), "ema": ema.shadow, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": epoch + 1, "best": best, "cfg": asdict(cfg)}, last_path)


def load_root_model(path, device):
    """RootNet or MLPNet of a release-format checkpoint."""
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck["cfg"].get("arch") != "mlp":
        return load_root_net(path, device)
    net = MLPNet(SimpleNamespace(**ck["cfg"]))
    net.load_state_dict(ck["weights"])
    return net.to(device).eval()


# ---------------------------------------------------------------------------
# 2. Pipeline variants: root-only composition, other count decodings, other root models
# ---------------------------------------------------------------------------
def infer_decoded(scc, u, root, forced, device, refine_steps, decode):
    """assemble.infer_scc with k from another decoding: 'all' (argmax over every count) or 'threshold'
    (slots with existence probability above 0.5)."""
    batch = scc_batch(scc, u, device)
    with torch.no_grad():
        out = root(batch) if np.all(np.abs(u - 1.0) < FORCED_TOL) else forced(batch)
    n_slots = out["exist_logit"].shape[1]
    if decode == "all":
        k_head = int(out["count_logit"].float()[0].argmax().item())
    else:
        k_head = int((torch.sigmoid(out["exist_logit"].float()[0]) > 0.5).sum().item())
    k_head = min(k_head, n_slots)
    n = scc.n
    P, Kd, xmax = batch["P"].double(), batch["K"].double(), batch["xmax"].double()
    T, nh, F = batch["T"].double(), batch["nh"].double(), batch["F"].double()
    x = decode_position(out["pos"].double(), xmax.unsqueeze(1))
    x = newton_refine(x, P, Kd, xmax, batch["adj"], T, nh, F, batch["node_mask"], refine_steps)
    xmax_n = xmax[0, :n].cpu().numpy()
    x_np = x[0, :, :n].cpu().numpy()
    x_np = np.where(np.isfinite(x_np), x_np, 0.5 * xmax_n[None, :])
    stab = out["stab_logit"].float().argmax(-1)[0]
    exist_logit = out["exist_logit"].float()[0]
    exist_prob = torch.nan_to_num(torch.sigmoid(exist_logit), nan=0.5, posinf=1.0, neginf=0.0)
    picked, dups = [], []
    for k in exist_logit.argsort(descending=True).tolist():
        if len(picked) == k_head:
            break
        lx = np.log10(np.clip(x_np[k], 1e-30, None))
        if any(np.max(np.abs(lx - ly)) < DEDUP_TOL for _, ly in picked):
            dups.append((k, lx))
        else:
            picked.append((k, lx))
    picked += dups[:k_head - len(picked)]
    return [(x_np[k].copy(), int(stab[k].item()), float(exist_prob[k].item())) for k, _ in picked]


class BaselinePipeline:
    """Root models (RootNet or MLPNet, one or an ensemble); forced networks, or 'none' for the root models
    on every SCC; decoding 'odd' (the release), 'all' or 'threshold'."""

    def __init__(self, root_ckpts, forced_ckpts, device, refine_steps, decode):
        self.device, self.refine_steps, self.decode = device, refine_steps, decode
        self.recorder = CountRecorder()
        roots = [load_root_model(p, device) for p in root_ckpts]
        self.root = Ensemble(roots, self.recorder).eval()
        if forced_ckpts == ["none"]:
            self.forced = self.root
        else:
            if len(forced_ckpts) != len(roots):
                raise ValueError("give one forced checkpoint per root checkpoint, or --forced none")
            if any(isinstance(r, MLPNet) for r in roots):
                raise ValueError("a forced network needs RootNet members; use --forced none with an MLP")
            self.forced = Ensemble([load_forced_net(q, r, device) for q, r in zip(forced_ckpts, roots)],
                                   self.recorder).eval()

    def infer(self, scc, u):
        if self.decode == "odd":
            return infer_scc(scc, u, self.root, self.forced, self.device, self.refine_steps)
        return infer_decoded(scc, u, self.root, self.forced, self.device, self.refine_steps, self.decode)

    def predict(self, adj, P, K, T, nh, F):
        self.recorder.reset()
        with torch.no_grad():
            dag = decompose_grn(adj, P, K, T, nh, F)
            asm = assemble_global_fps(dag, walk_dag(dag, T, nh, F, self.infer))
        return asm["fps"], asm["stab"], self.recorder.confidence(), len(self.recorder.values)


def run_pipeline(args):
    device = pick_device(args.no_cuda)
    pipe = BaselinePipeline(args.root, args.forced, device, args.refine_steps, args.decode)
    ds, N = load_cases(args)
    gen = seeded_generator(device, args.baseline_seed)
    rows = []
    for i in range(N):
        fps, stab, confidence, n_calls = pipe.predict(*(ds[k][i] for k in CASE_KEYS))
        row = case_row(ds, i, fps, stab, args, gen, device)
        row.update(confidence=confidence, n_calls=n_calls)
        rows.append(row)
    write_rows(rows, ds, args)


# ---------------------------------------------------------------------------
# 3. Topology prior: counts without parameters
# ---------------------------------------------------------------------------
def prior_table(cache_dir):
    """{(genes, Thomas class): most frequent count} and {genes: most frequent count} over the certified
    Corpus A training samples with at least one fixed point."""
    a = open_root_cache(cache_dir)
    g_tc = np.load(os.path.join(cache_dir, "g_tc.npy"), mmap_mode="r")
    s_graph = np.asarray(a["s_graph"]).astype(np.int64)
    n_fp = np.asarray(a["s_n_fp"]).astype(np.int64)
    keep = (np.asarray(a["g_split"])[s_graph] == SPLIT_TRAIN) & np.asarray(a["s_cons"]).astype(bool) & (n_fp >= 1)
    n = np.asarray(a["g_n"])[s_graph[keep]].astype(np.int64)
    tc = np.asarray(g_tc)[s_graph[keep]].astype(np.int64)
    k = n_fp[keep]
    code = n * 10 + tc
    table = {(int(c // 10), int(c % 10)): int(np.bincount(k[code == c]).argmax()) for c in np.unique(code)}
    by_n = {int(v): int(np.bincount(k[n == v]).argmax()) for v in np.unique(n)}
    return table, by_n


def prior_count(adj, P, K, T, nh, F, table, by_n):
    dag = decompose_grn(adj, P, K, T, nh, F)
    count = 1
    for scc in dag.sccs:
        if scc.n > 1:
            count *= table.get((scc.n, thomas_class(scc.adj_intra)[0]), by_n.get(scc.n, 1))
    return count


def write_count_rows(rows, ds, args):
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    def part(rs):
        return {"cases": len(rs), "count_exact": float(np.mean([r["count_exact"] for r in rs])) if rs else float("nan")}

    summary = {"all": part(rows)}
    if "n_cert" in ds:
        summary["certified"] = part([r for r in rows if r["certified"] == 1])
    summary["config"] = vars(args)
    for name in ("all", "certified"):
        if name in summary:
            print(f"  {name:<10} cases {summary[name]['cases']:5d} | count_exact {summary[name]['count_exact']:.4f}")
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(out_csv.with_suffix(".json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"wrote {out_csv} and {out_csv.with_suffix('.json')}")


def run_prior(args):
    table, by_n = prior_table(args.cache_dir)
    print("prior counts (genes, Thomas class): " + ", ".join(f"{key}: {v}" for key, v in sorted(table.items())))
    ds, N = load_cases(args)
    rows = []
    for i in range(N):
        n_gt = len(case_fixed_points(ds, i)[0])
        k = prior_count(*(ds[key][i] for key in CASE_KEYS), table, by_n)
        rows.append({"case": i, "certified": int(ds["n_cert"][i]) if "n_cert" in ds else -1, "n_gt": n_gt,
                     "n_pred": k, "count_exact": int(k == n_gt)})
    write_count_rows(rows, ds, args)


# ---------------------------------------------------------------------------
# 4. Cheap numerical solver
# ---------------------------------------------------------------------------
def run_solver(args):
    device = pick_device(args.no_cuda)
    scfg = SolverConfig(seeds=(2 * args.budget,) * 11, rounds=1, newton_steps=args.newton_steps, max_corners=0,
                        confirm=False)
    ds, N = load_cases(args)
    gen = seeded_generator(device, args.baseline_seed)
    solve_gen = seeded_generator(device, args.seed)
    rows = []
    for i in range(N):
        adj, P, K, T, nh, F = (ds[k][i] for k in CASE_KEYS)
        if args.scope == "dag":
            fps, stab, _ = solve_dag(adj, P, K, T, nh, F, scfg, solve_gen, device)
        else:
            par = {k: np.asarray(v, dtype=np.float64)[None] for k, v in zip(CASE_KEYS, (adj, P, K, T, nh, F))}
            res = solve_draws(par, scfg, int(np.asarray(P).shape[0]), solve_gen, device)
            k = int(res["counts"][0])
            fps, stab = res["state"][:k], res["stab"][:k]
        rows.append(case_row(ds, i, fps, stab, args, gen, device))
    write_rows(rows, ds, args)


# ---------------------------------------------------------------------------
# 5. Command line
# ---------------------------------------------------------------------------
def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "train_mlp":
        train_mlp(parse_mlp_config(argv[1:]))
        return
    ap = argparse.ArgumentParser(description="Baselines and ablations")
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p, refine_required):
        p.add_argument("--eval_dir", required=True)
        p.add_argument("--out_csv", required=True)
        p.add_argument("--max_cases", type=int, default=None)
        if refine_required:
            p.add_argument("--refine_steps", type=int, required=True, help="Newton steps per SCC (0: pure ML)")
        else:
            p.add_argument("--refine_steps", type=int, default=0, help="Newton steps of the random-seed column")
        p.add_argument("--hd_tol", type=float, default=0.5)
        p.add_argument("--baseline_seed", type=int, default=0)
        p.add_argument("--no_cuda", action="store_true")

    p = sub.add_parser("pipeline", help="composed pipeline variants")
    p.add_argument("--root", nargs="+", required=True, help="RootNet or MLPNet checkpoints (an ensemble)")
    p.add_argument("--forced", nargs="+", required=True, help="one per root checkpoint, or none")
    p.add_argument("--decode", choices=("odd", "all", "threshold"), default="odd")
    common(p, True)
    p = sub.add_parser("prior", help="topology prior of the count")
    p.add_argument("--cache_dir", required=True, help="Corpus A cache")
    common(p, False)
    p = sub.add_parser("solver", help="label solver with a small budget")
    p.add_argument("--scope", choices=("dag", "whole"), required=True)
    p.add_argument("--budget", type=int, required=True, help="random seeds per system (at least 8)")
    p.add_argument("--newton_steps", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    common(p, False)
    args = ap.parse_args(argv)
    {"pipeline": run_pipeline, "prior": run_prior, "solver": run_solver}[args.command](args)


if __name__ == "__main__":
    main()
