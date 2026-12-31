"""Baselines and ablations on the composition datasets. Every command writes the per-case CSV and JSON
summary of evaluate.py, so analysis.py bootstrap and paper/figures.py read the outputs like any run.

    python baselines.py train_mlp --cache_dir work/full/corpusA/cache --out_dir work/train/mlp_seed0
    python baselines.py pipeline --ckpts work/train/mlp_seed0/best.pt \
        --eval_dir work/full/compositions/test_6p6 --refine_steps 0 --out_csv logs/eval/mlp/test_6p6_r0.csv
    python baselines.py pipeline --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
        --decode all --eval_dir work/full/compositions/test_6p6 --refine_steps 0 \
        --out_csv logs/eval/decode_all/test_6p6_r0.csv
    python baselines.py prior --cache_dir work/full/corpusA/cache --eval_dir work/full/compositions/test_6p6 \
        --out_csv logs/eval/prior/test_6p6_r0.csv
    python baselines.py solver --scope dag --budget 8 --eval_dir work/full/compositions/test_6p6 \
        --out_csv logs/eval/solver_dag_b8/test_6p6_r0.csv

Runs and what each removes from the method
  mlp                message passing: a residual MLP on the flattened padded SCC with SCCNet's
                     outputs, set loss, slots and training budget, composed along the DAG
  decode_all         the odd-count constraint: k is the argmax over every count
  decode_threshold   the count head: k is the number of slots with existence probability above 0.5
  prior              the parameters: per SCC the most frequent count of its (genes, Thomas class) among the
                     certified Corpus A training samples, multiplied along the DAG; counts only
  solver_<scope>_b<B>  learning: one round of the label solver from B random seeds, no corner seeds, per SCC
                     along the DAG (dag, assemble.solve_dag) or on the whole network (whole)
The confidence column of pipeline runs is the probability of the decoded odd count, as in the release.
Elsewhere: the whole-network GNN (evaluate.py whole), always one fixed point (paper/figures.py), Newton
from random seeds (fp_hits_random of every run), single seeds against the ensemble (jobs/evaluate.sh).
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

from assemble import (CONV_TOL, DEDUP_TOL, CountRecorder, Ensemble, _exact_jacobian_properties,
                      assemble_global_fps, decompose_grn, infer_scc, infer_scc_batch, scc_batch,
                      solve_dag, thomas_class, walk_dag, walk_dag_batched)
from data import (CASE_KEYS, EPS_BOX, N_MAX, NUM_STABILITY, SPLIT_TRAIN, SPLIT_VAL, case_fixed_points,
                  describe_root, load_composition, make_root_loader, n_cases, open_root_cache)
from evaluate import (STABLE_CLASSES, case_metrics, case_row, load_cases, match_fixed_points,
                      pick_device, seeded_generator, summarize, write_rows)
from model import decode_position, hill_log_terms, load_scc_net, newton_refine, newton_refine_with_resid
from solver import LABEL_CONFIG, SolverConfig, make_seeds, prepare_params, solve_draws
from train import (EMA, Config, SetCriterion, append_csv, as_bool, autocast_ctx, build_optimizer,
                   build_scheduler, check_labels, describe_model, format_metrics, get_device, set_seed, to_device,
                   write_json)
from train import evaluate as evaluate_split


# ---------------------------------------------------------------------------
# 1. MLP set predictor (no graph structure)
# ---------------------------------------------------------------------------
@dataclass
class MLPConfig(Config):
    arch: str = "mlp"
    hidden: int = 1472                  # about SCCNet's 10.4M parameters at 4 layers
    layers: int = 4


class MLPNet(nn.Module):
    """The padded SCC flattened into one vector (per gene log P, log K, log xmax, mask; per ordered pair
    activation, repression, log T, n, log F; the positive-loop flag), a residual MLP, and every output of
    SCCNet read off one linear layer. Not permutation invariant: the ablation of message passing."""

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
        # outputs in float32 under bf16 autocast, as SCCNet's heads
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


def load_scc_model(path, device):
    """SCCNet or MLPNet of a release-format checkpoint."""
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck["cfg"].get("arch") != "mlp":
        return load_scc_net(path, device)
    net = MLPNet(SimpleNamespace(**ck["cfg"]))
    net.load_state_dict(ck["weights"])
    return net.to(device).eval()


# ---------------------------------------------------------------------------
# 2. Pipeline variants: alternative count decodings and backbone architectures
# ---------------------------------------------------------------------------
def infer_decoded(scc, u, model, device, refine_steps, decode):
    """assemble.infer_scc with k from another decoding: 'all' (argmax over every count) or 'threshold'
    (slots with existence probability above 0.5)."""
    batch = scc_batch(scc, u, device)
    with torch.no_grad():
        out = model(batch)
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
    """Unified SCC models (SCCNet or MLPNet, one or an ensemble) with decoding 'odd' (the release),
    'all', or 'threshold'."""

    def __init__(self, ckpts, device, refine_steps, decode):
        self.device, self.refine_steps, self.decode = device, refine_steps, decode
        self.recorder = CountRecorder()
        members = [load_scc_model(p, device) for p in ckpts]
        self.model = Ensemble(members, self.recorder).eval()

    def infer(self, scc, u):
        if self.decode == "odd":
            return infer_scc(scc, u, self.model, self.device, self.refine_steps)
        return infer_decoded(scc, u, self.model, self.device, self.refine_steps, self.decode)

    def predict(self, adj, P, K, T, nh, F):
        self.recorder.reset()
        with torch.no_grad():
            dag = decompose_grn(adj, P, K, T, nh, F)
            asm = assemble_global_fps(dag, walk_dag(dag, T, nh, F, self.infer))
        return asm["fps"], asm["stab"], self.recorder.confidence(), len(self.recorder.values)


def run_pipeline(args):
    device = pick_device(args.no_cuda)
    pipe = BaselinePipeline(args.ckpts, device, args.refine_steps, args.decode)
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
# 4. Cheap numerical solver (legacy CLI preserved)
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
# 5. Fair external numerical baselines: Random Log-Newton (Whole & DAG) and
#    Adaptive ETDRK4 ODE Time-Integration (RACIPE-style)
# ---------------------------------------------------------------------------
def _seed_split(n, budget):
    """Split a seed budget K into jittered regulation corners (up to min(2^n, K//2)) and random seeds."""
    half = int(budget) // 2
    corners = (1 << n) if (n < 10 and (1 << n) <= half) else half
    return corners, int(budget) - corners


def _dedup_and_classify(x_np, rel_np, P_np, K_np, adj_np, T_np, nh_np, F_np, conv_tol=CONV_TOL):
    """Keep finite converged roots (rel < conv_tol), deduplicate within DEDUP_TOL decades in log10
    space (best residual first), and assign exact float64 Jacobian eigenvalue stability classes."""
    finite = np.isfinite(x_np).all(axis=-1) & (x_np > 0.0).all(axis=-1)
    conv = finite & np.isfinite(rel_np) & (rel_np < conv_tol)
    cand = np.nonzero(conv)[0]
    if cand.size == 0:
        return []
    order = cand[np.argsort(rel_np[cand])].tolist()
    uniq = []
    for k in order:
        lx = np.log10(np.clip(x_np[k], 1e-30, None))
        if not any(np.max(np.abs(lx - ly)) < DEDUP_TOL for _, ly in uniq):
            uniq.append((k, lx))
    idx = [k for k, _ in uniq]
    stabs, _ = _exact_jacobian_properties(x_np[idx], P_np, K_np, adj_np, T_np, nh_np, F_np)
    return [(x_np[k].copy(), int(s), 1.0) for k, s in zip(idx, stabs)]


@torch.no_grad()
def random_log_newton_batch(P, Kdeg, adj, T, nh, F, budget, steps, gen, device, conv_tol=CONV_TOL):
    """Batched GPU float64 Random Log-Newton on B equal-size systems [B, n] with exact make_seeds,
    damped log-space relative Newton (model.newton_refine_with_resid), DEDUP_TOL deduplication,
    and exact float64 Jacobian eigenvalue stability."""
    P = np.ascontiguousarray(P, dtype=np.float64)
    Kdeg = np.ascontiguousarray(Kdeg, dtype=np.float64)
    adj = np.ascontiguousarray(adj, dtype=np.float64)
    T = np.ascontiguousarray(T, dtype=np.float64)
    nh = np.ascontiguousarray(nh, dtype=np.float64)
    F = np.ascontiguousarray(F, dtype=np.float64)
    B, n = P.shape
    p = prepare_params({"P": P, "K": Kdeg, "adj": adj, "T": T, "nh": nh, "F": F}, EPS_BOX, device)
    corners, n_rand = _seed_split(n, budget)
    x0 = make_seeds(p, n_rand, gen, corners)
    node_mask = torch.ones((B, n), dtype=torch.bool, device=device)
    x, rel = newton_refine_with_resid(
        x0, p["P"], p["K"], p["xmax"], p["adj"], p["T"], p["nh"], p["F"], node_mask, steps
    )
    x_all = x.cpu().numpy()
    rel_all = rel.cpu().numpy()
    return [
        _dedup_and_classify(x_all[bi], rel_all[bi], P[bi], Kdeg[bi], adj[bi], T[bi], nh[bi], F[bi], conv_tol=conv_tol)
        for bi in range(B)
    ]


def predict_random_log_newton_whole(adj, P, K, T, nh, F, budget, steps, gen, device, conv_tol=CONV_TOL):
    """Single-network Random Log-Newton without SCC decomposition."""
    n = int(np.asarray(P).shape[0])
    pts = random_log_newton_batch(
        np.asarray(P, dtype=np.float64)[None],
        np.asarray(K, dtype=np.float64)[None],
        np.asarray(adj, dtype=np.float64)[None],
        np.asarray(T, dtype=np.float64)[None],
        np.asarray(nh, dtype=np.float64)[None],
        np.asarray(F, dtype=np.float64)[None],
        budget=budget, steps=steps, gen=gen, device=device, conv_tol=conv_tol,
    )[0]
    if not pts:
        return np.zeros((0, n), dtype=np.float64), np.zeros(0, dtype=np.int64)
    return np.stack([x for x, _, _ in pts]).astype(np.float64), np.array([s for _, s, _ in pts], dtype=np.int64)


class RandomLogNewtonDag:
    """Zero-ML condensation-DAG Random Log-Newton baseline: batched GPU log-space relative Newton per SCC
    under exact forcing invariance P' = P * u, with exact scalar 1-gene SCC handling."""

    def __init__(self, budget, steps, gen, device, max_calls=20000, conv_tol=CONV_TOL):
        self.budget = int(budget)
        self.steps = int(steps)
        self.gen = gen
        self.device = device
        self.max_calls = int(max_calls)
        self.conv_tol = float(conv_tol)
        self.calls = 0

    def infer_batch(self, scc, u_batch):
        import real_grn
        B = len(u_batch)
        self.calls += B
        if self.calls > self.max_calls:
            raise real_grn.TooManyCalls()
        if scc.n == 1:
            return [
                real_grn.one_gene_points(scc.P[0] * float(u[0]), scc.K[0], scc.adj_intra[0, 0],
                                         scc.T[0, 0], scc.nh[0, 0], scc.F[0, 0])
                for u in u_batch
            ]
        u_arr = np.asarray(u_batch, dtype=np.float64)
        P_b = scc.P.astype(np.float64)[None, :] * u_arr
        K_b = np.repeat(scc.K.astype(np.float64)[None, :], B, axis=0)
        adj_b = np.repeat(scc.adj_intra.astype(np.float64)[None, :, :], B, axis=0)
        T_b = np.repeat(scc.T.astype(np.float64)[None, :, :], B, axis=0)
        nh_b = np.repeat(scc.nh.astype(np.float64)[None, :, :], B, axis=0)
        F_b = np.repeat(scc.F.astype(np.float64)[None, :, :], B, axis=0)
        return random_log_newton_batch(
            P_b, K_b, adj_b, T_b, nh_b, F_b,
            budget=self.budget, steps=self.steps, gen=self.gen, device=self.device, conv_tol=self.conv_tol,
        )

    def predict(self, adj, P, K, T, nh, F):
        self.calls = 0
        dag = decompose_grn(adj, P, K, T, nh, F)
        asm = assemble_global_fps(dag, walk_dag_batched(dag, T, nh, F, self.infer_batch, dtype=np.float64))
        return asm["fps"].astype(np.float64), asm["stab"].astype(np.int64)


# ---------------------------------------------------------------------------
# 6. Adaptive ETDRK4 ODE Time-Integration baseline (32-IC, RACIPE-style)
# ---------------------------------------------------------------------------
def _etd_moments(z):
    """Exact integrals M_k(z) = int_0^1 exp(-z(1-s)) s^k ds for k=0,1,2 in float64 without cancellation."""
    small = z < 0.1
    zs = torch.where(small, z, torch.zeros_like(z))
    z2, z3, z4 = zs * zs, zs * zs * zs, (zs * zs) ** 2
    z5, z6, z7, z8 = z4 * zs, z4 * z2, z4 * z3, z4 * z4
    m0_s = 1.0 - zs / 2.0 + z2 / 6.0 - z3 / 24.0 + z4 / 120.0 - z5 / 720.0 + z6 / 5040.0 - z7 / 40320.0 + z8 / 362880.0
    m1_s = 0.5 - zs / 6.0 + z2 / 24.0 - z3 / 120.0 + z4 / 720.0 - z5 / 5040.0 + z6 / 40320.0 - z7 / 362880.0 + z8 / 3628800.0
    m2_s = (1.0 / 3.0 - zs / 12.0 + z2 / 60.0 - z3 / 360.0 + z4 / 2520.0 - z5 / 20160.0
            + z6 / 181440.0 - z7 / 1814400.0 + z8 / 19958400.0)

    zl = torch.where(small, torch.ones_like(z), z)
    ez = torch.exp(-zl)
    inv = 1.0 / zl
    m0_l = (1.0 - ez) * inv
    m1_l = (zl - 1.0 + ez) * (inv * inv)
    m2_l = (zl * zl - 2.0 * zl + 2.0 - 2.0 * ez) * (inv * inv * inv)
    return torch.where(small, m0_s, m0_l), torch.where(small, m1_s, m1_l), torch.where(small, m2_s, m2_l)


def _hill_production(x, P, adj_edge, T, nh, F):
    """Production term P_i * prod_{j->i} H_{ji}(x_j) for x [B, K, N]."""
    _, log_h = hill_log_terms(x, T, nh, F)
    return P.unsqueeze(1) * torch.exp((log_h * adj_edge).sum(dim=2))


@torch.no_grad()
def ode_integrate_batch(P, Kdeg, adj, T, nh, F, gen, device, n_ic=32, tau_max=50.0,
                        stop_tol=1e-5, accept_tol=1e-4, rtol=1e-2, max_steps=500,
                        dt_init=0.05, dt_min=1e-4, dt_max=1.0):
    """Batched float64 GPU adaptive ETDRK4 integrator (Cox-Matthews exponential RK4 with free embedded
    ETD2RK error control) for dx_i/dt = P_i prod H_{ji}(x_j) - K_i x_i.

    Analytically integrates the linear degradation term -K_i x_i so stiff systems (K_max/K_min ~ 1000)
    remain A- and L-stable while reducing identically to classical RK4 for small K*dt. Integrates in
    dimensionless time tau = t * K_min out to tau_max with early stopping once max |f|/(|PR|+Kx) < stop_tol,
    keeps steady states with residual < accept_tol, deduplicates within DEDUP_TOL decades, and assigns
    exact Jacobian eigenvalue stability.
    """
    P = np.ascontiguousarray(P, dtype=np.float64)
    Kdeg = np.ascontiguousarray(Kdeg, dtype=np.float64)
    adj = np.ascontiguousarray(adj, dtype=np.float64)
    T = np.ascontiguousarray(T, dtype=np.float64)
    nh = np.ascontiguousarray(nh, dtype=np.float64)
    F = np.ascontiguousarray(F, dtype=np.float64)
    B, N = P.shape
    p = prepare_params({"P": P, "K": Kdeg, "adj": adj, "T": T, "nh": nh, "F": F}, EPS_BOX, device)
    corners, n_rand = _seed_split(N, n_ic)
    x = make_seeds(p, n_rand, gen, corners)                          # [B, K_ic, N]
    Pt, Kt, xmax = p["P"], p["K"], p["xmax"]
    Tt, nht, Ft = p["T"], p["nh"], p["F"]
    adj_edge = (p["adj"] != 0).unsqueeze(1).to(torch.float64)
    hi = xmax.unsqueeze(1)
    lo = 1e-12 * hi
    # Keep initial conditions strictly interior (avoids locking symmetric corners onto the box face x_i = xmax_i)
    at_top = x >= 0.999 * hi
    if bool(at_top.any()):
        jitter = 0.85 + 0.14 * torch.rand(x.shape, generator=gen, device=device, dtype=torch.float64)
        x = torch.where(at_top, hi * jitter, x)
    K_min = Kt.amin(dim=-1, keepdim=True)                            # [B, 1]

    def rel_resid(z, prod):
        kd = Kt.unsqueeze(1) * z
        return ((prod - kd).abs() / (prod + kd).clamp_min(1e-300)).amax(dim=-1)

    prod = _hill_production(x, Pt, adj_edge, Tt, nht, Ft)
    r = rel_resid(x, prod)
    tau = torch.zeros((B, n_ic), dtype=torch.float64, device=device)
    conv_tau = torch.zeros((B, n_ic), dtype=torch.float64, device=device)
    dtau = torch.full((B, n_ic), float(dt_init), dtype=torch.float64, device=device)
    done = torch.zeros((B, n_ic), dtype=torch.bool, device=device)

    for _ in range(max_steps):
        active = ~done
        if not bool(active.any()):
            break
        dtau_step = torch.minimum(dtau, (tau_max - tau).clamp_min(1e-9))
        dt = (dtau_step / K_min).unsqueeze(-1)                       # [B, K_ic, 1]
        z = Kt.unsqueeze(1) * dt                                     # [B, K_ic, N]
        z2 = 0.5 * z
        E = torch.exp(-z)
        E2 = torch.exp(-z2)
        m0_h, _, _ = _etd_moments(z2)
        Q = 0.5 * dt * m0_h
        m0, m1, m2 = _etd_moments(z)
        w1 = m0 - 3.0 * m1 + 2.0 * m2
        w2 = 2.0 * (m1 - m2)
        w3 = -m1 + 2.0 * m2

        # 4 ETDRK4 stages (clamping intermediate stages inside invariant box)
        N0 = prod
        a = torch.minimum(torch.maximum(E2 * x + Q * N0, lo), hi)
        Na = _hill_production(a, Pt, adj_edge, Tt, nht, Ft)
        b = torch.minimum(torch.maximum(E2 * x + Q * Na, lo), hi)
        Nb = _hill_production(b, Pt, adj_edge, Tt, nht, Ft)
        c = torch.minimum(torch.maximum(E2 * a + Q * (2.0 * Nb - N0), lo), hi)
        Nc = _hill_production(c, Pt, adj_edge, Tt, nht, Ft)

        x4 = E * x + dt * (w1 * N0 + w2 * (Na + Nb) + w3 * Nc)
        # Embedded 2nd-order L-stable positive ETD2RK estimate (zero extra RHS evals)
        x2 = E * x + dt * ((m0 - m1) * N0 + m1 * Nc)
        err = ((x4 - x2).abs() / (x4.abs() + 1e-8 * hi)).amax(dim=-1)
        pos_ok = torch.isfinite(x4).all(dim=-1) & (x4 > 0.0).all(dim=-1)
        at_min = dtau <= (dt_min * 1.01)
        accept = active & ((pos_ok & (err <= rtol)) | at_min)
        x_cand = torch.where((pos_ok & (err <= rtol)).unsqueeze(-1), x4, x2)
        x_cand = torch.minimum(torch.maximum(x_cand, lo), hi)

        x = torch.where(accept.unsqueeze(-1), x_cand, x)
        tau = torch.where(accept, tau + dtau_step, tau)
        # Smooth adaptive step-size update
        grow = torch.clamp(0.9 * (rtol / err.clamp_min(1e-12)) ** 0.25, 0.5, 1.5)
        dtau_acc = torch.clamp(dtau * grow, dt_min, dt_max)
        dtau_rej = torch.clamp(dtau * 0.5, dt_min, dt_max)
        dtau = torch.where(active, torch.where(accept, dtau_acc, dtau_rej), dtau)

        prod_new = _hill_production(x, Pt, adj_edge, Tt, nht, Ft)
        prod = torch.where(accept.unsqueeze(-1), prod_new, prod)
        r_prev = r
        r = torch.where(accept, rel_resid(x, prod), r)
        # Only accumulate convergence time while residual stays below stop_tol AND is not growing
        # (prevents early-stopping a trajectory transiently passing an unstable saddle)
        shrinking = (r < stop_tol) & ((r <= r_prev) | (r < 1e-11))
        conv_tau = torch.where(
            accept,
            torch.where(shrinking, conv_tau + dtau_step, torch.zeros_like(conv_tau)),
            conv_tau,
        )
        done = done | (conv_tau >= 5.0) | (tau >= tau_max - 1e-9)

    x_all = x.cpu().numpy()
    r_all = r.cpu().numpy()
    return [
        _dedup_and_classify(x_all[bi], r_all[bi], P[bi], Kdeg[bi], adj[bi], T[bi], nh[bi], F[bi], conv_tol=accept_tol)
        for bi in range(B)
    ]


def ode_integrate_baseline(adj, P, K, T, nh, F, gen, device, n_ic=32, tau_max=50.0,
                           stop_tol=1e-5, accept_tol=1e-4):
    """Single-network ODE Time-Integration baseline (32-IC, RACIPE-style)."""
    n = int(np.asarray(P).shape[0])
    pts = ode_integrate_batch(
        np.asarray(P, dtype=np.float64)[None],
        np.asarray(K, dtype=np.float64)[None],
        np.asarray(adj, dtype=np.float64)[None],
        np.asarray(T, dtype=np.float64)[None],
        np.asarray(nh, dtype=np.float64)[None],
        np.asarray(F, dtype=np.float64)[None],
        gen=gen, device=device, n_ic=n_ic, tau_max=tau_max, stop_tol=stop_tol, accept_tol=accept_tol,
    )[0]
    if not pts:
        return np.zeros((0, n), dtype=np.float64), np.zeros(0, dtype=np.int64)
    return np.stack([x for x, _, _ in pts]).astype(np.float64), np.array([s for _, s, _ in pts], dtype=np.int64)


def _assemble_capped(dag, branches, max_fps):
    """assemble_global_fps with an explicit path cap so parallel-SCC over-predictions raise TooManyCalls
    instead of hanging on a combinatorial Cartesian product."""
    import real_grn
    # Quick lower-bound check across root SCCs
    prod = 1
    for rid in dag.roots:
        prod *= max(len(branches[rid]), 0)
        if prod > max_fps:
            raise real_grn.TooManyCalls()
    if prod == 0:
        return {"fps": np.zeros((0, dag.n_genes), dtype=np.float32),
                "stab": np.zeros(0, dtype=np.int32),
                "exist_probs": np.zeros(0, dtype=np.float32),
                "n_fps": 0}
    from assemble import global_stability
    N, n_scc = dag.n_genes, len(dag.sccs)
    fps, stab, prob = [], [], []

    def recurse(path, i):
        if len(fps) > max_fps:
            raise real_grn.TooManyCalls()
        if i == n_scc:
            x = np.zeros(N, dtype=np.float32)
            p = 1.0
            for node in path:
                genes = dag.sccs[node.scc_id].genes
                x[genes] = node.x_local[:len(genes)]
                p *= node.exist_prob if np.isfinite(node.exist_prob) else 0.5
            fps.append(x)
            stab.append(global_stability([node.stab for node in path]))
            prob.append(p)
            return
        scc = dag.sccs[i]
        if not scc.parents:
            candidates = branches[scc.scc_id]
        else:
            parents = [node for node in path if node.scc_id in scc.parents]
            others = [{id(c) for c in pn.children.get(scc.scc_id, [])} for pn in parents[1:]]
            candidates = [c for c in parents[0].children.get(scc.scc_id, []) if all(id(c) in s for s in others)]
        for node in candidates:
            recurse(path + [node], i + 1)

    recurse([], 0)
    if len(fps) > max_fps:
        raise real_grn.TooManyCalls()
    return {"fps": np.stack(fps) if fps else np.zeros((0, N), dtype=np.float32),
            "stab": np.array(stab, dtype=np.int32),
            "exist_probs": np.array(prob, dtype=np.float32),
            "n_fps": len(fps)}


class MlpRealPipeline:
    """Compositional MLP evaluated with real_grn.RealPipeline semantics (exact 1-gene SCCs + batched MLP)."""

    def __init__(self, ckpts, device, refine_steps=0, max_calls=20000, verify_brouwer=True,
                 keep_converged=False, log_update=True):
        self.device = device
        self.refine_steps = int(refine_steps)
        self.max_calls = int(max_calls)
        self.verify_brouwer = bool(verify_brouwer)
        self.keep_converged = bool(keep_converged)
        self.log_update = bool(log_update)
        self.recorder = CountRecorder()
        self.model = Ensemble([load_scc_model(p, device) for p in ckpts], self.recorder).eval()
        self.calls = 0

    def infer_batch(self, scc, u_batch):
        import real_grn
        self.calls += len(u_batch)
        if self.calls > self.max_calls:
            raise real_grn.TooManyCalls()
        if scc.n == 1:
            return [
                real_grn.one_gene_points(scc.P[0] * float(u[0]), scc.K[0], scc.adj_intra[0, 0],
                                         scc.T[0, 0], scc.nh[0, 0], scc.F[0, 0])
                for u in u_batch
            ]
        return infer_scc_batch(scc, u_batch, self.model, self.device, self.refine_steps,
                               verify_brouwer=self.verify_brouwer, keep_converged=self.keep_converged,
                               log_update=self.log_update)

    def predict(self, adj, P, K, T, nh, F):
        self.recorder.reset()
        self.calls = 0
        with torch.no_grad():
            dag = decompose_grn(adj, P, K, T, nh, F)
            branches = walk_dag_batched(dag, T, nh, F, self.infer_batch)
            asm = _assemble_capped(dag, branches, self.max_calls)
        return asm["fps"].astype(np.float64), asm["stab"].astype(np.int64)


# ---------------------------------------------------------------------------
# 7. Extended evaluation & scoring helpers (with stable-attractor recall)
# ---------------------------------------------------------------------------
def _stable_counts(pred_fps, pred_stab, gt_fps, gt_stab, tol):
    """(stable_gt, stable_pred, stable_hits, class_hits, set_exact) consistent with validation/scripts/validate.py."""
    pairs = match_fixed_points(gt_fps, pred_fps, tol)
    gt_on = [int(s) in STABLE_CLASSES for s in gt_stab]
    pred_on = [int(s) in STABLE_CLASSES for s in pred_stab]
    return {
        "set_exact": int(len(pred_fps) == len(gt_fps) == len(pairs)),
        "stable_gt": sum(gt_on),
        "stable_pred": sum(pred_on),
        "stable_hits": sum(gt_on[i] and pred_on[j] for i, j in pairs),
        "class_hits": sum(gt_on[i] == pred_on[j] for i, j in pairs),
    }


def _case_row_ext(ds, i, fps, stab, args, gen, device):
    gt_fps, gt_stab = case_fixed_points(ds, i)
    row = {"case": i, "certified": int(ds["n_cert"][i]) if "n_cert" in ds else -1}
    row.update(case_metrics(fps, stab, gt_fps, gt_stab, args.hd_tol))
    row["fp_hits_random"] = 0
    sc = _stable_counts(fps, stab, gt_fps, gt_stab, args.hd_tol)
    row.update(stable_gt=sc["stable_gt"], stable_pred=sc["stable_pred"], stable_hits=sc["stable_hits"])
    return row


def _write_ext_rows(rows, ds, args):
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    def ext_sum(rs):
        s = summarize(rs)
        if rs:
            sgt = sum(int(r["stable_gt"]) for r in rs)
            spred = sum(int(r["stable_pred"]) for r in rs)
            shits = sum(int(r["stable_hits"]) for r in rs)
            s["stable_recall"] = shits / sgt if sgt else float("nan")
            s["stable_precision"] = shits / spred if spred else float("nan")
        return s

    summary = {"all": ext_sum(rows)}
    if "n_cert" in ds:
        summary["certified"] = ext_sum([r for r in rows if r["certified"] == 1])
    k3 = [r for r in rows if int(r["n_gt"]) >= 3]
    summary["multistable_k3"] = ext_sum(k3)
    summary["config"] = vars(args)
    for name in ("all", "certified", "multistable_k3"):
        if name in summary and summary[name].get("cases", 0) > 0:
            s = summary[name]
            print(f"  {name:<14} cases {s['cases']:5d} | count_exact {s['count_exact']:.4f} | "
                  f"fp_hd {s['fp_hd']:.4f} | stable_acc {s['stable_acc']:.4f} | "
                  f"stable_rec {s.get('stable_recall', float('nan')):.4f}", flush=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(out_csv.with_suffix(".json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"wrote {out_csv} and {out_csv.with_suffix('.json')}", flush=True)


def run_log_newton(args):
    device = pick_device(args.no_cuda)
    ds, N = load_cases(args)
    gen = seeded_generator(device, args.baseline_seed)
    solve_gen = seeded_generator(device, args.seed)
    rows = []
    if args.scope == "whole":
        n_genes = int(ds["P"].shape[1])
        bs = max(1, int(args.batch_size))
        for start in range(0, N, bs):
            end = min(start + bs, N)
            pts_batch = random_log_newton_batch(
                ds["P"][start:end], ds["K"][start:end], ds["adj"][start:end],
                ds["T"][start:end], ds["nh"][start:end], ds["F"][start:end],
                budget=args.budget, steps=args.steps, gen=solve_gen, device=device,
            )
            for off, pts in enumerate(pts_batch):
                i = start + off
                fps = np.stack([x for x, _, _ in pts]) if pts else np.zeros((0, n_genes), dtype=np.float64)
                stab = np.array([s for _, s, _ in pts], dtype=np.int64)
                rows.append(_case_row_ext(ds, i, fps, stab, args, gen, device))
    else:
        solver_dag = RandomLogNewtonDag(args.budget, args.steps, solve_gen, device)
        for i in range(N):
            fps, stab = solver_dag.predict(*(ds[k][i] for k in CASE_KEYS))
            row = _case_row_ext(ds, i, fps, stab, args, gen, device)
            row["n_calls"] = solver_dag.calls
            rows.append(row)
    _write_ext_rows(rows, ds, args)


def run_ode(args):
    device = pick_device(args.no_cuda)
    ds, N = load_cases(args)
    gen = seeded_generator(device, args.baseline_seed)
    ode_gen = seeded_generator(device, args.seed)
    n_genes = int(ds["P"].shape[1])
    bs = max(1, int(args.batch_size))
    rows = []
    for start in range(0, N, bs):
        end = min(start + bs, N)
        pts_batch = ode_integrate_batch(
            ds["P"][start:end], ds["K"][start:end], ds["adj"][start:end],
            ds["T"][start:end], ds["nh"][start:end], ds["F"][start:end],
            gen=ode_gen, device=device, n_ic=args.n_ic, tau_max=args.tau_max,
        )
        for off, pts in enumerate(pts_batch):
            i = start + off
            fps = np.stack([x for x, _, _ in pts]) if pts else np.zeros((0, n_genes), dtype=np.float64)
            stab = np.array([s for _, s, _ in pts], dtype=np.int64)
            rows.append(_case_row_ext(ds, i, fps, stab, args, gen, device))
    _write_ext_rows(rows, ds, args)


def _build_ext_predictor(args, device, gen):
    if args.method == "log_newton_dag":
        return RandomLogNewtonDag(args.budget, args.steps, gen, device, max_calls=args.max_calls)
    if args.method == "mlp":
        if not args.ckpts:
            raise ValueError("--ckpts required for --method mlp")
        return MlpRealPipeline(args.ckpts, device, refine_steps=args.refine_steps, max_calls=args.max_calls)
    if args.method == "ode":
        return None
    raise ValueError(f"unknown method {args.method}")


def run_eval_real(args):
    """Evaluate an external baseline (log_newton_dag, ode, or mlp) across all 84 published biological GRNs."""
    import real_grn
    device = pick_device(args.no_cuda)
    gen = seeded_generator(device, args.baseline_seed)
    method_gen = seeded_generator(device, args.seed)
    predictor = _build_ext_predictor(args, device, method_gen)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nets = sorted(p.parent for p in Path(args.data_dir).glob("*/meta.json"))
    if args.networks:
        nets = [d for d in nets if d.name in set(args.networks)]
    table = []
    for j, d in enumerate(nets):
        done = out_dir / f"{d.name}.json"
        if done.exists() and not args.overwrite:
            s = json.loads(done.read_text())["summary"]
            table.append(s)
            continue
        meta = json.loads((d / "meta.json").read_text())
        ds = load_composition(d)
        input_on = np.load(d / "input_on.npy")
        N = n_cases(ds) if args.max_cases is None else min(n_cases(ds), args.max_cases)
        n_genes = meta["n_genes"]
        constants = {int(c) for c in meta["constants"]}
        inputs = meta["inputs"]
        internal = [g for g in range(n_genes) if g not in constants and g not in inputs]
        rows, gt_on, pred_on = [], set(), set()

        if args.method == "ode":
            bs = max(1, int(args.batch_size))
            for start in range(0, N, bs):
                end = min(start + bs, N)
                t0 = time.perf_counter()
                pts_batch = ode_integrate_batch(
                    ds["P"][start:end], ds["K"][start:end], ds["adj"][start:end],
                    ds["T"][start:end], ds["nh"][start:end], ds["F"][start:end],
                    gen=method_gen, device=device, n_ic=args.n_ic, tau_max=args.tau_max,
                )
                dt_each = (time.perf_counter() - t0) / max(end - start, 1)
                for off, pts in enumerate(pts_batch):
                    i = start + off
                    case = [ds[k][i] for k in CASE_KEYS]
                    fps = np.stack([x for x, _, _ in pts]) if pts else np.zeros((0, n_genes), dtype=np.float64)
                    stab = np.array([s for _, s, _ in pts], dtype=np.int64)
                    row = _case_row_ext(ds, i, fps, stab, args, gen, device)
                    row.update(confidence=float("nan"), n_calls=1, n_net_calls=0, seconds=dt_each, overflow=0)
                    rows.append(row)
                    gt_fps, gt_stab = case_fixed_points(ds, i)
                    gt_on |= real_grn.stable_patterns(gt_fps, gt_stab, case, internal, inputs, input_on[i])
                    pred_on |= real_grn.stable_patterns(fps, stab, case, internal, inputs, input_on[i])
        else:
            for i in range(N):
                case = [ds[k][i] for k in CASE_KEYS]
                t0 = time.perf_counter()
                overflow = 0
                try:
                    fps, stab = predictor.predict(*case)
                except real_grn.TooManyCalls:
                    fps, stab, overflow = np.zeros((0, n_genes)), np.zeros(0, dtype=np.int64), 1
                seconds = time.perf_counter() - t0
                row = _case_row_ext(ds, i, fps, stab, args, gen, device)
                conf = predictor.recorder.confidence() if hasattr(predictor, "recorder") else float("nan")
                nc = predictor.recorder.count() if hasattr(predictor, "recorder") else 0
                row.update(confidence=conf, n_calls=predictor.calls, n_net_calls=nc, seconds=seconds, overflow=overflow)
                rows.append(row)
                gt_fps, gt_stab = case_fixed_points(ds, i)
                gt_on |= real_grn.stable_patterns(gt_fps, gt_stab, case, internal, inputs, input_on[i])
                pred_on |= real_grn.stable_patterns(fps, stab, case, internal, inputs, input_on[i])

        with open(out_dir / f"{d.name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        s_all = summarize(rows)
        sgt = sum(int(r["stable_gt"]) for r in rows)
        shits = sum(int(r["stable_hits"]) for r in rows)
        s_cert = summarize([r for r in rows if r["certified"] == 1])
        s = {
            "name": d.name, "source": meta["source"], "genes": n_genes, "edges": meta["n_edges"],
            "sccs": meta["n_sccs"], "multi_sccs": meta["n_multi_sccs"], "max_scc": meta["max_scc"],
            "monotone": int(meta["monotone"]), "cases": s_all["cases"],
            "certified": float(np.mean([r["certified"] == 1 for r in rows])),
            "count_exact": s_all["count_exact"], "set_exact": s_all["set_exact"],
            "fp_hd": s_all["fp_hd"], "stable_acc": s_all["stable_acc"],
            "stable_recall": shits / sgt if sgt else float("nan"),
            "stable_count_exact": s_all["stable_count_exact"], "fp_hd_random": s_all["fp_hd_random"],
            "count_exact_certified": s_cert.get("count_exact", ""), "fp_hd_certified": s_cert.get("fp_hd", ""),
            "mean_gt": float(np.mean([r["n_gt"] for r in rows])),
            "mean_pred": float(np.mean([r["n_pred"] for r in rows])),
            "net_calls": float(np.mean([r["n_net_calls"] for r in rows])),
            "overflow": int(sum(r["overflow"] for r in rows)),
            "median_seconds": float(np.median([r["seconds"] for r in rows])),
            "pattern_recall": real_grn.ratio(len(pred_on & gt_on), len(gt_on)),
            "pattern_precision": real_grn.ratio(len(pred_on & gt_on), len(pred_on)),
        }
        (out_dir / f"{d.name}.json").write_text(json.dumps({"summary": s, "config": vars(args)}, indent=2))
        table.append(s)
        print(f"[{j + 1}/{len(nets)}] {d.name:<40} g={n_genes:3d} scc={s['max_scc']:2d} | "
              f"cnt {s['count_exact']:.3f} hd {s['fp_hd']:.3f} stab {s['stable_acc']:.3f} "
              f"srec {s['stable_recall']:.3f}", flush=True)

    with open(out_dir / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    groups = {"all": [s["name"] for s in table]}
    for lo, hi in ((2, 6), (7, 10), (9, 10)):
        nms = [s["name"] for s in table if lo <= s["max_scc"] <= hi]
        if nms:
            groups[f"max_scc_{lo}_{hi}"] = nms
    res = real_grn.pooled(groups, out_dir)
    for label, names in groups.items():
        all_r = []
        for nm in names:
            with open(out_dir / f"{nm}.csv", newline="") as fh:
                all_r += list(csv.DictReader(fh))
        sgt = sum(int(r["stable_gt"]) for r in all_r)
        shits = sum(int(r["stable_hits"]) for r in all_r)
        res[label]["stable_recall"] = shits / sgt if sgt else float("nan")
        print(f"  {label:<14} nets={len(names):2d} cases={res[label]['cases']:4d} | "
              f"cnt {res[label]['count_exact']:.3f} hd {res[label]['fp_hd']:.3f} "
              f"stab {res[label]['stable_acc']:.3f} srec {res[label]['stable_recall']:.3f}", flush=True)
    (out_dir / "summary.json").write_text(json.dumps({"pooled": res, "config": vars(args)}, indent=2))


def _racipe_patterns(fps, stab, ln_tau):
    return {
        tuple(bool(v) for v in np.log(np.maximum(x, 1e-300)) > ln_tau)
        for x, s in zip(np.asarray(fps, dtype=np.float64), stab)
        if int(s) in STABLE_CLASSES
    }


def run_eval_racipe(args):
    """Evaluate an external baseline (log_newton_dag, ode, or mlp) on RACIPE cell-fate circuits."""
    import real_grn
    device = pick_device(args.no_cuda)
    method_gen = seeded_generator(device, args.seed)
    predictor = _build_ext_predictor(args, device, method_gen)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dirs = sorted(p.parent for p in Path(args.data_dir).glob("*/meta.json"))
    table, all_rows = [], []

    def agg(rs):
        n = len(rs)
        if not n:
            return {"cases": 0}
        tot = lambda k: sum(r[k] for r in rs)
        rat = lambda a, b: float(a) / float(b) if b else float("nan")
        return {
            "cases": n,
            "count_exact": tot("count_exact") / n,
            "set_exact": tot("set_exact") / n,
            "recall": rat(tot("fp_hits"), tot("n_gt")),
            "precision": rat(tot("fp_hits"), tot("n_pred")),
            "stable_recall": rat(tot("stable_hits"), tot("stable_gt")),
            "stable_precision": rat(tot("stable_hits"), tot("stable_pred")),
            "class_accuracy": rat(tot("class_hits"), tot("fp_hits")),
            "stable_acc": float(np.nanmean([r["stable_acc"] for r in rs])),
            "stable_count_exact": tot("stable_count_exact") / n,
            "pattern_recall": rat(tot("pattern_hits"), tot("patterns")),
            "pattern_precision": rat(tot("pattern_hits"), tot("patterns_predicted")),
        }

    for d in dirs:
        meta = json.loads((d / "meta.json").read_text())
        ds = load_composition(d)
        ln_tau = np.load(d / "ln_tau.npy")
        targets = {tuple(c == "1" for c in s) for s in meta["boolean_steady_states"]}
        N_cases = n_cases(ds) if args.max_cases is None else min(n_cases(ds), args.max_cases)
        n_genes = meta["n_genes"]
        rows = []

        if args.method == "ode":
            bs = max(1, int(args.batch_size))
            for start in range(0, N_cases, bs):
                end = min(start + bs, N_cases)
                t0 = time.perf_counter()
                pts_batch = ode_integrate_batch(
                    ds["P"][start:end], ds["K"][start:end], ds["adj"][start:end],
                    ds["T"][start:end], ds["nh"][start:end], ds["F"][start:end],
                    gen=method_gen, device=device, n_ic=args.n_ic, tau_max=args.tau_max,
                )
                dt_each = (time.perf_counter() - t0) / max(end - start, 1)
                for off, pts in enumerate(pts_batch):
                    i = start + off
                    fps = np.stack([x for x, _, _ in pts]) if pts else np.zeros((0, n_genes), dtype=np.float64)
                    stab = np.array([s for _, s, _ in pts], dtype=np.int64)
                    gt_fps, gt_stab = case_fixed_points(ds, i)
                    row = {"case": i}
                    row.update(case_metrics(fps, stab, gt_fps, gt_stab, args.hd_tol))
                    row.update(_stable_counts(fps, stab, gt_fps, gt_stab, args.hd_tol))
                    found = _racipe_patterns(fps, stab, ln_tau[i])
                    row.update(patterns=len(targets), patterns_predicted=len(found),
                               pattern_hits=len(found & targets), seconds=dt_each, overflow=0)
                    rows.append(row)
        else:
            for i in range(N_cases):
                case = [ds[k][i] for k in CASE_KEYS]
                t0 = time.perf_counter()
                overflow = 0
                try:
                    fps, stab = predictor.predict(*case)
                except real_grn.TooManyCalls:
                    fps, stab, overflow = np.zeros((0, n_genes)), np.zeros(0, dtype=np.int64), 1
                seconds = time.perf_counter() - t0
                gt_fps, gt_stab = case_fixed_points(ds, i)
                row = {"case": i}
                row.update(case_metrics(fps, stab, gt_fps, gt_stab, args.hd_tol))
                row.update(_stable_counts(fps, stab, gt_fps, gt_stab, args.hd_tol))
                found = _racipe_patterns(fps, stab, ln_tau[i])
                row.update(patterns=len(targets), patterns_predicted=len(found),
                           pattern_hits=len(found & targets), seconds=seconds, overflow=overflow)
                rows.append(row)

        with open(out_dir / f"{d.name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        s = {"name": d.name, "genes": n_genes, "max_scc": meta["max_scc"], **agg(rows),
             "median_seconds": float(np.median([r["seconds"] for r in rows])),
             "overflow": int(sum(r["overflow"] for r in rows))}
        table.append(s)
        all_rows += rows
        print(f"  {d.name:<16} cases={s['cases']:4d} | cnt {s['count_exact']:.3f} rec {s['recall']:.3f} "
              f"prec {s['precision']:.3f} srec {s['stable_recall']:.3f} pat {s['pattern_recall']:.3f}", flush=True)

    result = {"networks": table, "pooled": agg(all_rows), "config": vars(args)}
    with open(out_dir / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    print(f"wrote {out_dir / 'summary.json'}", flush=True)


# ---------------------------------------------------------------------------
# 8. Interleaved GPU Latency & Accuracy-vs-Time Pareto Benchmark
# ---------------------------------------------------------------------------
def _solve_dag_with_1g(adj, P, K, T, nh, F, scfg, gen, device):
    """assemble.solve_dag extended with exact 1-gene SCC handling for biological DAGs like RACIPE Shin."""
    import real_grn
    adj, P, K, T, nh, F = (np.asarray(a, dtype=np.float64) for a in (adj, P, K, T, nh, F))
    dag = decompose_grn(adj, P, K, T, nh, F)

    def infer(scc, u):
        g = np.asarray(scc.genes)
        if scc.n == 1:
            i = int(g[0])
            return real_grn.one_gene_points(P[i] * float(u[0]), K[i], adj[i, i], T[i, i], nh[i, i], F[i, i])
        blk = np.ix_(g, g)
        par = {"P": (P[g] * u)[None], "K": K[g][None], "adj": adj[blk][None],
               "T": T[blk][None], "nh": nh[blk][None], "F": F[blk][None]}
        res = solve_draws(par, scfg, scc.n, gen, device)
        k = int(res["counts"][0])
        states = res["state"][:k].reshape(k, scc.n)
        return [(states[j], int(res["stab"][j]), 1.0) for j in range(k)]

    asm = assemble_global_fps(dag, walk_dag(dag, T, nh, F, infer, dtype=np.float64))
    return asm["fps"].astype(np.float64), asm["stab"].astype(np.int64)


def run_latency_pareto(args):
    """Interleaved single-case GPU latency & accuracy-vs-time Pareto benchmark."""
    import real_grn
    device = pick_device(args.no_cuda)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    p1_r0 = real_grn.RealPipeline([args.ckpts[0]], device, 0, max_calls=20000, verify_brouwer=True)
    p1_r15 = real_grn.RealPipeline([args.ckpts[0]], device, 15, max_calls=20000, verify_brouwer=True)
    p3_r0 = real_grn.RealPipeline(args.ckpts, device, 0, max_calls=20000, verify_brouwer=True)
    p3_r15 = real_grn.RealPipeline(args.ckpts, device, 15, max_calls=20000, verify_brouwer=True)

    def mk_gen(s):
        g = torch.Generator(device=device)
        g.manual_seed(s)
        return g

    methods = [
        ("ours_1s_r0", lambda c, i: p1_r0.predict(*c)),
        ("ours_1s_r15", lambda c, i: p1_r15.predict(*c)),
        ("ours_3s_r0", lambda c, i: p3_r0.predict(*c)),
        ("ours_3s_r15", lambda c, i: p3_r15.predict(*c)),
        ("log_newton_dag_16", lambda c, i: RandomLogNewtonDag(16, 15, mk_gen(1000 + i), device).predict(*c)),
        ("log_newton_dag_16_s30", lambda c, i: RandomLogNewtonDag(16, 30, mk_gen(1000 + i), device).predict(*c)),
        ("log_newton_dag_16_s60", lambda c, i: RandomLogNewtonDag(16, 60, mk_gen(1000 + i), device).predict(*c)),
        ("log_newton_dag_16_s200", lambda c, i: RandomLogNewtonDag(16, 200, mk_gen(1000 + i), device).predict(*c)),
        ("log_newton_dag_64", lambda c, i: RandomLogNewtonDag(64, 15, mk_gen(2000 + i), device).predict(*c)),
        ("log_newton_dag_64_s30", lambda c, i: RandomLogNewtonDag(64, 30, mk_gen(2000 + i), device).predict(*c)),
        ("log_newton_dag_64_s60", lambda c, i: RandomLogNewtonDag(64, 60, mk_gen(2000 + i), device).predict(*c)),
        ("log_newton_dag_64_s200", lambda c, i: RandomLogNewtonDag(64, 200, mk_gen(2000 + i), device).predict(*c)),
        ("log_newton_whole_16", lambda c, i: predict_random_log_newton_whole(*c, 16, 15, mk_gen(3000 + i), device)),
        ("ode_32ic", lambda c, i: ode_integrate_baseline(*c, mk_gen(4000 + i), device, n_ic=32, tau_max=50.0)),
        ("gpu_newton_dag_full", lambda c, i: _solve_dag_with_1g(*c, LABEL_CONFIG, mk_gen(5000 + i), device)),
    ]

    # Parse --targets as label=path pairs
    targets = []
    for spec in args.targets:
        label, path = spec.split("=", 1)
        targets.append((label, Path(path)))

    # Warmup on first dataset case 0
    ds0 = load_composition(targets[0][1])
    c0 = tuple(np.asarray(ds0[k][0], dtype=np.float64) for k in CASE_KEYS)
    for _, fn in methods:
        for _ in range(args.warmup):
            fn(c0, 0)
    sync()
    print(f"warmup done ({len(methods)} methods on {device})", flush=True)

    stats = {}
    all_rows = []
    for label, dpath in targets:
        ds = load_composition(dpath)
        N = min(n_cases(ds), args.max_cases)
        per_m = {m: [] for m, _ in methods}
        for i in range(N):
            c = tuple(np.asarray(ds[k][i], dtype=np.float64) for k in CASE_KEYS)
            gt_fps, gt_stab = case_fixed_points(ds, i)
            # Rotate method order per case for strictly fair interleaved GPU thermal/clock timing
            shift = i % len(methods)
            order = methods[shift:] + methods[:shift]
            for m, fn in order:
                sync()
                t0 = time.perf_counter()
                fps, stab = fn(c, i)
                sync()
                ms = (time.perf_counter() - t0) * 1000.0
                met = case_metrics(fps, stab, gt_fps, gt_stab, args.hd_tol)
                sc = _stable_counts(fps, stab, gt_fps, gt_stab, args.hd_tol)
                rec = {
                    "target": label, "case": i, "method": m, "ms": ms,
                    "n_gt": met["n_gt"], "n_pred": met["n_pred"],
                    "count_exact": met["count_exact"], "set_exact": met["set_exact"],
                    "fp_hits": met["fp_hits"], "stable_acc": met["stable_acc"],
                    "stable_gt": sc["stable_gt"], "stable_hits": sc["stable_hits"],
                }
                per_m[m].append(rec)
                all_rows.append(rec)

        stats[label] = {}
        print(f"\n=== {label} (N={N}, device={device}) ===", flush=True)
        for m, _ in methods:
            rs = per_m[m]
            t = np.array([r["ms"] for r in rs])
            ngt = sum(r["n_gt"] for r in rs)
            sgt = sum(r["stable_gt"] for r in rs)
            k3 = [r for r in rs if r["n_gt"] >= 3]
            ngt3 = sum(r["n_gt"] for r in k3)
            sgt3 = sum(r["stable_gt"] for r in k3)
            st = {
                "n": len(rs),
                "median_ms": float(np.median(t)),
                "mean_ms": float(np.mean(t)),
                "p25_ms": float(np.percentile(t, 25)),
                "p75_ms": float(np.percentile(t, 75)),
                "count_exact": float(np.mean([r["count_exact"] for r in rs])),
                "set_exact": float(np.mean([r["set_exact"] for r in rs])),
                "fp_hd": sum(r["fp_hits"] for r in rs) / max(ngt, 1),
                "stable_acc": float(np.nanmean([r["stable_acc"] for r in rs])),
                "stable_recall": sum(r["stable_hits"] for r in rs) / max(sgt, 1),
                "n_k3": len(k3),
                "k3_count_exact": float(np.mean([r["count_exact"] for r in k3])) if k3 else float("nan"),
                "k3_set_exact": float(np.mean([r["set_exact"] for r in k3])) if k3 else float("nan"),
                "k3_fp_hd": sum(r["fp_hits"] for r in k3) / max(ngt3, 1) if k3 else float("nan"),
                "k3_stable_acc": float(np.nanmean([r["stable_acc"] for r in k3])) if k3 else float("nan"),
                "k3_stable_recall": sum(r["stable_hits"] for r in k3) / max(sgt3, 1) if k3 else float("nan"),
            }
            stats[label][m] = st
            print(f"  {m:<22} med={st['median_ms']:6.2f}ms mean={st['mean_ms']:6.2f}ms | "
                  f"cnt={st['count_exact']:.3f} hd={st['fp_hd']:.3f} stab={st['stable_acc']:.3f} srec={st['stable_recall']:.3f} | "
                  f"k>=3({st['n_k3']:2d}): cnt={st['k3_count_exact']:.3f} hd={st['k3_fp_hd']:.3f}", flush=True)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"device": str(device), "max_cases": args.max_cases, "stats": stats}, indent=2))
    out_csv = out_json.with_suffix(".csv")
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"wrote {out_json} and {out_csv}", flush=True)


# ---------------------------------------------------------------------------
# 9. Command line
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
    p.add_argument("--ckpts", nargs="+", required=True, help="SCCNet or MLPNet checkpoints (an ensemble)")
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

    p = sub.add_parser("log_newton", help="fair Random Log-Newton baseline (Whole or DAG)")
    p.add_argument("--scope", choices=("dag", "whole"), required=True)
    p.add_argument("--budget", type=int, default=16, help="total seeds (corners + random)")
    p.add_argument("--steps", type=int, default=15, help="damped log-space Newton steps")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    common(p, False)

    p = sub.add_parser("ode", help="fair Adaptive ETDRK4 ODE Time-Integration baseline (RACIPE-style)")
    p.add_argument("--n_ic", type=int, default=32)
    p.add_argument("--tau_max", type=float, default=50.0)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    common(p, False)

    for cmd in ("eval_real", "eval_racipe"):
        p = sub.add_parser(cmd, help=f"evaluate external baseline on {'84 real GRNs' if cmd == 'eval_real' else 'RACIPE'}")
        p.add_argument("--method", choices=("log_newton_dag", "ode", "mlp"), required=True)
        p.add_argument("--data_dir", required=True)
        p.add_argument("--out_dir", required=True)
        p.add_argument("--budget", type=int, default=16)
        p.add_argument("--steps", type=int, default=15)
        p.add_argument("--n_ic", type=int, default=32)
        p.add_argument("--tau_max", type=float, default=50.0)
        p.add_argument("--ckpts", nargs="*", default=[])
        p.add_argument("--refine_steps", type=int, default=0)
        p.add_argument("--batch_size", type=int, default=64)
        p.add_argument("--max_calls", type=int, default=20000)
        p.add_argument("--max_cases", type=int, default=None)
        p.add_argument("--networks", nargs="*", default=None)
        p.add_argument("--hd_tol", type=float, default=0.5)
        p.add_argument("--baseline_seed", type=int, default=0)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--overwrite", action="store_true")
        p.add_argument("--no_cuda", action="store_true")

    p = sub.add_parser("latency_pareto", help="interleaved single-case GPU latency & accuracy Pareto benchmark")
    p.add_argument("--ckpts", nargs="+", required=True, help="3-seed SCCNet checkpoints")
    p.add_argument("--targets", nargs="+", required=True, help="label=dir pairs")
    p.add_argument("--max_cases", type=int, default=100)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--hd_tol", type=float, default=0.5)
    p.add_argument("--out_json", required=True)
    p.add_argument("--no_cuda", action="store_true")

    args = ap.parse_args(argv)
    {
        "pipeline": run_pipeline,
        "prior": run_prior,
        "solver": run_solver,
        "log_newton": run_log_newton,
        "ode": run_ode,
        "eval_real": run_eval_real,
        "eval_racipe": run_eval_racipe,
        "latency_pareto": run_latency_pareto,
    }[args.command](args)


if __name__ == "__main__":
    main()
