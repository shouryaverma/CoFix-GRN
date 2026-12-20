"""Hill realizations of the validation networks, their certified fixed points, and the zero-shot score of
the released networks on them.

    python validation/scripts/validate.py build --cases 200
    python validation/scripts/validate.py score \
        --root release/root_seed0.pt release/root_seed1.pt release/root_seed2.pt \
        --forced release/forced_seed0.pt release/forced_seed1.pt release/forced_seed2.pt \
        --refine_steps 0 --out_dir logs/validation/ensemble_r0

build  Every rule is a threshold function of its regulators (network.threshold_network). A parameter set
       draws |ln F| and the threshold of every rule from the region that reproduces the rule in the saturated
       limit, P and K from the training prior (generate.sample_params) and integer Hill coefficients, and
       centres every Hill factor of gene j (its geometric midpoint) on the level that separates the off and
       on states of j. It is accepted only if its certified stable fixed points, binarised at those levels,
       are exactly the Boolean fixed points of the condition. Ground truth: the solves of
       real_grn.solve_reference, batched over parameter sets on the GPU.
score  The composed pipeline against the ground truth, and every multi-gene SCC call repeated with the true
       parent states, which separates per-SCC errors from composition errors.
"""
import argparse
import csv
import importlib.util
import json
import multiprocessing as mp
import pickle
import sys
import time
import zlib
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
_REPO_DIR = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_DIR not in sys.path:
    sys.path.insert(0, _REPO_DIR)

import numpy as np
import torch
import torch.nn.functional as tf

from network import (LOGS, ROOT, V_MAX, V_MIN, assignments, components, fixed_points, gnn_networks,
                     threshold_form, threshold_network, torch_device)
from assemble import CountRecorder, Ensemble, assemble_global_fps, decompose_grn, infer_scc, walk_dag
from data import CASE_KEYS, case_fixed_points, load_composition, n_cases, save_composition
from evaluate import case_metrics, match_fixed_points, random_seed_hits, seeded_generator
from model import load_root_net

from solver import cluster_roots, prepare_params, root_properties

def load_script(name):
    """A project script loaded by path: the real_grn/ package (gap-gene scripts) shadows real_grn.py on
    import."""
    spec = importlib.util.spec_from_file_location(f"{name}_script", ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


real_grn = load_script("real_grn")

CASES_DIR = ROOT / "work" / "validation" / "cases"
P_RANGE, K_RANGE = (0.01, 100.0), (0.01, 10.0)        # generate.sample_params
T_RANGE = (1e-3, 1e9)
SWITCH_BAND = 0.8          # decades: the switch-phase prior puts T this close to the source's geometric middle
SCREEN_STEPS, SCREEN_DAMPING, SCREEN_TOL = 300, 0.4, 1e-4
STABLE = (0, 1)            # stable node, stable spiral
SOLVE_SETS = 100           # parameter sets solved together
SOLVE_BATCH = 128          # SCC problems per solver call


def single(a):
    """Round through float32, the precision the networks and caches use."""
    return np.asarray(a, dtype=np.float32).astype(np.float64)


# ---------------------------------------------------------------------------
# 1. Parameter sampling
# ---------------------------------------------------------------------------
def sample_rule(signs, table, form, count, fraction, rng):
    """count draws of (v [count, k], t [count], margin [count]) for one rule. v lies between the maximum-margin
    solution and a log-uniform draw, as far as the margin stays above fraction of the maximum (that region is
    convex); t is uniform where both margins hold."""
    v_best, _, best = form
    A = assignments(len(signs)) * np.asarray(signs, dtype=np.float64)
    floor = fraction * best
    v_rand = np.exp(rng.uniform(np.log(V_MIN), np.log(V_MAX), (count, len(signs))))

    def window(v):
        s = v @ A.T
        return s[:, ~table].max(axis=1), s[:, table].min(axis=1)

    def holds(beta):
        lo, hi = window(v_best + beta[:, None] * (v_rand - v_best))
        return hi - lo >= 2.0 * floor

    low, high = np.zeros(count), np.ones(count)
    low[holds(high)] = 1.0
    for _ in range(30):
        mid = 0.5 * (low + high)
        ok = holds(mid)
        low, high = np.where(ok, mid, low), np.where(ok, high, mid)
    v = v_best + (rng.random(count) * low)[:, None] * (v_rand - v_best)
    lo, hi = window(v)
    t = lo + floor + rng.random(count) * np.maximum(hi - lo - 2.0 * floor, 0.0)
    return v, t, np.minimum(t - lo, hi - t)


def sample_parameters(net, forms, count, args, rng):
    """(par, ln_tau [M, N]) of the M <= count parameter sets whose thresholds are inside the training range.
    tau_j is the level separating the off and on states of gene j. H(x) reaches sqrt(F), halfway in log, at
    (x / T)^n = F^-1/2, so T_ji = tau_j F_ji^(1 / 2n_ji) puts that point at tau_j, jittered within half of the
    margin of j's own rule."""
    N = len(net.genes)
    P = single(np.exp(rng.uniform(np.log(P_RANGE[0]), np.log(P_RANGE[1]), (count, N))))
    K = single(np.exp(rng.uniform(np.log(K_RANGE[0]), np.log(K_RANGE[1]), (count, N))))
    F = np.ones((count, N, N))
    ln_tau, margin = np.zeros((count, N)), np.zeros((count, N))
    for i, (regs, signs, table, form) in enumerate(zip(net.regulators, net.signs, net.tables, forms)):
        v, t, m = sample_rule(signs, table, form, count, args.margin, rng)
        F[:, regs, i] = np.exp(v * np.asarray(signs))
        ln_tau[:, i] = np.log(P[:, i] / K[:, i]) + t
        margin[:, i] = m
    adj = net.adjacency()
    edge = adj != 0
    nh = np.where(edge, rng.integers(args.hill_min, args.hill_max + 1, (count, N, N)), 1).astype(np.float64)
    jitter = rng.uniform(-0.5, 0.5, (count, N, N)) * margin[:, :, None]
    T = np.where(edge, np.exp(ln_tau[:, :, None] + jitter + np.log(F) / (2.0 * nh)), 1.0)
    inside = ((T >= T_RANGE[0]) & (T <= T_RANGE[1])).all(axis=(1, 2))
    par = {"adj": np.repeat(adj[None], count, axis=0), "P": P, "K": K, "T": single(T), "nh": nh, "F": single(F)}
    return {k: v[inside] for k, v in par.items()}, ln_tau[inside]


def screen(par, ln_tau, targets, device):
    """Indices of the sets that have, for every target pattern, a fixed point on that side of every gene's
    level (damped iteration of ln x = ln(P/K prod H) from the saturated levels of the pattern). Each pattern
    is tried only on the sets that passed the previous ones. A necessary condition; the solver decides."""
    def tensor(a):
        return torch.as_tensor(np.asarray(a, dtype=np.float64), device=device)

    base = torch.log(tensor(par["P"]) / tensor(par["K"]))                       # [M, N]
    lnF, lnT, nh, tau = (torch.log(tensor(par["F"])), torch.log(tensor(par["T"])), tensor(par["nh"]),
                         tensor(ln_tau))
    alive = torch.arange(base.shape[0], device=device)
    for b in tensor(targets):
        offset, fold, thr, n = base[alive], lnF[alive], lnT[alive], nh[alive]

        def step(y):
            lnr = n * (y[:, :, None] - thr)                                     # [M, source, target]
            return offset + (tf.softplus(fold + lnr) - tf.softplus(lnr)).sum(dim=1)

        y = offset + torch.einsum("j,mji->mi", b, fold)
        for _ in range(SCREEN_STEPS):
            y = y + SCREEN_DAMPING * (step(y) - y)
        ok = (step(y) - y).abs().amax(dim=1) < SCREEN_TOL
        ok &= ((y > tau[alive]) == b.bool()).all(dim=1)
        alive = alive[ok]
        if not alive.numel():
            break
    return alive.cpu().numpy()


def attractor_patterns(fps, stab, ln_tau):
    """Stable fixed points as on/off tuples; a gene is on above its level tau."""
    return {tuple(bool(v) for v in np.log(np.maximum(x, 1e-300)) > ln_tau)
            for x, s in zip(np.asarray(fps, dtype=np.float64), stab) if int(s) in STABLE}


# ---------------------------------------------------------------------------
# 2. Ground truth
# ---------------------------------------------------------------------------
def solve_walk(cases, gen, device, max_calls):
    """The SCC solves of real_grn.solve_reference for many parameter sets of one network, all open solves of
    one SCC size in one batch. cases: [(adj, P, K, T, nh, F)]. Returns one
    {(scc_id, u bytes): (points, certified)} per case, None for a case above max_calls."""
    dags = [decompose_grn(*case) for case in cases]
    tables = [{} for _ in cases]
    while True:
        pending = []
        for c, (case, dag) in enumerate(zip(cases, dags)):
            if tables[c] is None:
                continue
            new = {}

            def infer(scc, u, table=tables[c], new=new):
                key = (scc.scc_id, u.tobytes())
                if key in table:
                    return table[key][0]
                new[key] = (np.asarray(scc.genes), u.copy())
                if len(table) + len(new) > max_calls:
                    raise real_grn.TooManyCalls()
                return []                        # downstream SCCs are reached in the next pass

            try:
                walk_dag(dag, case[3], case[4], case[5], infer, dtype=np.float64)
            except real_grn.TooManyCalls:
                tables[c] = None
                continue
            pending += [(c, key, genes, u) for key, (genes, u) in new.items()]
        if not pending:
            return tables
        solve_pending(cases, tables, pending, gen, device)


BOX_CHUNK = 1 << 15         # boxes processed together
BOX_TOL = 1e-7              # a box this narrow in ln x is a fixed point
BOX_SLACK = 1e-10           # outward rounding of the interval bounds
MAX_BOXES = 5_000_000       # boxes per problem before it is reported unresolved


def box_roots(par, device):
    """Every fixed point of B equal-size problems by interval branch and prune on y = ln x = phi(y). A box is
    discarded only when the exact range of phi or the Krawczyk operator proves that it holds no fixed point,
    and is contracted or split until it is narrower than BOX_TOL.
    Returns (y of the points [M, n], their problem [M], resolved [B])."""
    def tensor(a):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device)

    adj = tensor(par["adj"])                                              # [B, source, target]
    base = torch.log(tensor(par["P"]) / tensor(par["K"]))                 # [B, n]
    fold = torch.where(adj != 0, torch.log(tensor(par["F"])), torch.zeros_like(adj))
    thr, hill = torch.log(tensor(par["T"])), tensor(par["nh"])
    B, n = base.shape
    eye = torch.eye(n, dtype=torch.float64, device=device)
    zero = torch.zeros((), dtype=torch.float64, device=device)

    def terms(z, i):
        """(ln H, d ln H / d ln x) of every edge of the problems i; z is ln x of the source."""
        lnr = hill[i] * (z - thr[i])
        value = torch.logaddexp(fold[i] + lnr, zero) - torch.logaddexp(lnr, zero)
        return value, hill[i] * (torch.sigmoid(fold[i] + lnr) - torch.sigmoid(lnr))

    lower = base + fold.clamp(max=0.0).sum(dim=1) - BOX_SLACK
    upper = base + fold.clamp(min=0.0).sum(dim=1) + BOX_SLACK
    owner = torch.arange(B, device=device)
    used = torch.zeros(B, dtype=torch.long, device=device)
    resolved = torch.ones(B, dtype=torch.bool, device=device)
    points, owners = [base[:0]], [owner[:0]]
    while owner.numel():
        cut = max(owner.numel() - BOX_CHUNK, 0)                           # depth first
        l, u, i = lower[cut:], upper[cut:], owner[cut:]
        lower, upper, owner = lower[:cut], upper[:cut], owner[:cut]
        used += torch.bincount(i, minlength=B)
        over = used[i] > MAX_BOXES
        resolved[i[over]] = False
        l, u, i = l[~over], u[~over], i[~over]
        before = (u - l).sum(dim=1)

        a, b = terms(l[:, :, None], i)[0], terms(u[:, :, None], i)[0]     # phi is monotone in each source
        l = torch.maximum(l, base[i] + torch.minimum(a, b).sum(dim=1) - BOX_SLACK)
        u = torch.minimum(u, base[i] + torch.maximum(a, b).sum(dim=1) + BOX_SLACK)
        keep = (l <= u).all(dim=1)
        l, u, i, before = l[keep], u[keep], i[keep], before[keep]

        mid, rad = 0.5 * (l + u), 0.5 * (u - l)                           # Krawczyk operator
        value, slope = terms(mid[:, :, None], i)
        peak = thr[i] - fold[i] / (2.0 * hill[i])                         # the slope is unimodal in ln x
        peak = torch.minimum(torch.maximum(peak, l[:, :, None]), u[:, :, None])
        at = torch.stack([terms(l[:, :, None], i)[1], terms(u[:, :, None], i)[1], terms(peak, i)[1]])
        d_lo = at.amin(dim=0).transpose(1, 2)                             # [m, target, source]
        d_hi = at.amax(dim=0).transpose(1, 2)
        Y, info = torch.linalg.inv_ex(eye - slope.transpose(1, 2))
        singular = (info != 0) | ~torch.isfinite(Y).all(dim=2).all(dim=1)
        Y = torch.where(singular[:, None, None], eye, Y)
        f = mid - base[i] - value.sum(dim=1)
        center = mid - (Y @ f[:, :, None])[:, :, 0]
        spread = (eye - Y @ (eye - 0.5 * (d_lo + d_hi))).abs() + Y.abs() @ (0.5 * (d_hi - d_lo))
        width = (spread @ rad[:, :, None])[:, :, 0] + 1e-14 * Y.abs().sum(dim=2) + BOX_SLACK
        l = torch.maximum(l, center - width)
        u = torch.minimum(u, center + width)
        keep = (l <= u).all(dim=1)
        weight = torch.maximum(d_lo.abs(), d_hi.abs()).sum(dim=1)[keep]   # [m, source]
        l, u, i, before = l[keep], u[keep], i[keep], before[keep]

        tiny = (u - l).amax(dim=1) < BOX_TOL
        points.append(0.5 * (l[tiny] + u[tiny]))
        owners.append(i[tiny])
        l, u, i, before, weight = l[~tiny], u[~tiny], i[~tiny], before[~tiny], weight[~tiny]

        again = (u - l).sum(dim=1) < 0.7 * before                         # contracted enough: no split yet
        lower = torch.cat([lower, l[again]])
        upper = torch.cat([upper, u[again]])
        owner = torch.cat([owner, i[again]])
        l, u, i, weight = l[~again], u[~again], i[~again], weight[~again]
        if i.numel():
            score = torch.where(u - l >= BOX_TOL, (u - l) * (weight + 1e-3), -torch.ones_like(u))
            j = score.argmax(dim=1)
            row = torch.arange(i.numel(), device=device)
            half = 0.5 * (l[row, j] + u[row, j])
            left, right = u.clone(), l.clone()
            left[row, j] = half
            right[row, j] = half
            lower = torch.cat([lower, l, right])
            upper = torch.cat([upper, left, u])
            owner = torch.cat([owner, i, i])
    return torch.cat(points).cpu().numpy(), torch.cat(owners).cpu().numpy(), resolved.cpu().numpy()


def solve_batch(subs, n, gen, device):
    """[(points, certified)] of equal-size SCC problems. box_roots finds every fixed point; the index sum of
    root_properties checks it independently."""
    par = {k: np.stack([s[k] for s in subs]) for k in CASE_KEYS}
    y, owner, resolved = box_roots(par, device)
    roots = [cluster_roots(np.exp(y[owner == b])) for b in range(len(subs))]
    pr = root_properties(roots, prepare_params(par, 0.05, device))
    ends = np.cumsum(pr["counts"])
    return [([(pr["state"][j], int(pr["stab"][j]), 1.0) for j in range(ends[b] - pr["counts"][b], ends[b])],
             bool(pr["cons"][b] and resolved[b])) for b in range(len(subs))]


def solve_pending(cases, tables, pending, gen, device):
    """One-gene SCCs exactly, the others in batches of equal size."""
    by_size = {}
    for c, key, genes, u in pending:
        adj, P, K, T, nh, F = (np.asarray(a) for a in cases[c])
        if len(genes) == 1:
            i = int(genes[0])
            points = real_grn.one_gene_points(float(P[i]) * u[0], K[i], adj[i, i], T[i, i], nh[i, i], F[i, i])
            tables[c][key] = (points, True)
            continue
        blk = np.ix_(genes, genes)
        sub = {"adj": adj[blk], "P": P[genes].astype(np.float64) * u, "K": K[genes].astype(np.float64),
               "T": T[blk].astype(np.float64), "nh": nh[blk].astype(np.float64), "F": F[blk].astype(np.float64)}
        by_size.setdefault(len(genes), []).append((c, key, sub))
    for n, items in by_size.items():
        for first in range(0, len(items), SOLVE_BATCH):
            part = items[first:first + SOLVE_BATCH]
            solved = solve_batch([sub for _, _, sub in part], n, gen, device)
            for (c, key, _), result in zip(part, solved):
                tables[c][key] = result


def assemble_case(case, table):
    """(fps [m, N], stab [m], certified) of a solved parameter set."""
    adj, P, K, T, nh, F = case
    dag = decompose_grn(adj, P, K, T, nh, F)
    certified = []

    def infer(scc, u):
        points, cert = table[(scc.scc_id, u.tobytes())]
        certified.append(cert)
        return points

    asm = assemble_global_fps(dag, walk_dag(dag, T, nh, F, infer, dtype=np.float64))
    return asm["fps"].astype(np.float64), np.asarray(asm["stab"]), all(certified)


def build_network(name, net, dropped, same, args, device):
    out = args.data_dir / name
    if (out / "meta.json").exists():
        print(f"{name}: present")
        return
    net, surrogates = threshold_network(net)
    targets = fixed_points(net)
    target_set = {tuple(bool(v) for v in row) for row in targets}
    forms = [threshold_form(s, t) for s, t in zip(net.signs, net.tables)]
    rng = np.random.default_rng([args.seed, zlib.crc32(name.encode())])
    gen = seeded_generator(device, int(rng.integers(0, 2 ** 62)))
    cases = []
    count = {"drawn": 0, "screened": 0, "solved": 0, "overflow": 0, "uncertified": 0, "wrong_patterns": 0}
    t0 = time.time()

    def report():
        print(f"  drawn {count['drawn']:7d} screened {count['screened']:6d} solved {count['solved']:5d} "
              f"uncertified {count['uncertified']:4d} wrong {count['wrong_patterns']:5d} "
              f"accepted {len(cases):4d} ({time.time() - t0:.0f} s)", flush=True)

    def done():
        return len(cases) >= args.cases or count["solved"] >= args.max_solved

    print(f"{name}: genes {len(net.genes)}, {len(target_set)} Boolean fixed points, "
          f"{len(surrogates)} surrogate rules", flush=True)
    while not done() and count["drawn"] < args.max_candidates:
        par, ln_tau = sample_parameters(net, forms, args.batch, args, rng)
        count["drawn"] += args.batch
        passed = screen(par, ln_tau, targets, device) if len(ln_tau) else []
        count["screened"] += len(passed)
        for first in range(0, len(passed), SOLVE_SETS):
            if done():
                break
            chosen = passed[first:first + SOLVE_SETS]
            sets = [[par[k][m] for k in CASE_KEYS] for m in chosen]
            for m, case, table in zip(chosen, sets, solve_walk(sets, gen, device, args.max_calls)):
                if len(cases) >= args.cases:
                    break
                count["solved"] += 1
                if table is None:
                    count["overflow"] += 1
                    continue
                fps, stab, certified = assemble_case(case, table)
                if not certified:
                    count["uncertified"] += 1
                elif attractor_patterns(fps, stab, ln_tau[m]) != target_set:
                    count["wrong_patterns"] += 1
                else:
                    cases.append((dict(zip(CASE_KEYS, case)), fps, stab, ln_tau[m]))
            report()
        if not len(passed) and count["drawn"] % (25 * args.batch) == 0:
            report()

    acceptance = dict(count, accepted=len(cases),
                      screen_rate=count["screened"] / max(count["drawn"], 1),
                      solve_rate=len(cases) / max(count["solved"], 1))
    acceptance["rate"] = acceptance["screen_rate"] * acceptance["solve_rate"]
    out.mkdir(parents=True, exist_ok=True)
    if not cases:
        (out / "rejected.json").write_text(json.dumps(acceptance, indent=2))
        print(f"{name}: no parameter set accepted")
        return

    adj = net.adjacency()
    offsets = [np.log10(p["T"] / real_grn.expression_midpoint(adj, p["P"], p["K"], p["F"])[:, None])[adj != 0]
               for p, *_ in cases]
    ds = {k: np.stack([c[0][k] for c in cases]) for k in CASE_KEYS}
    ds.update(n_fp=np.array([len(c[1]) for c in cases]), fp_state=np.concatenate([c[1] for c in cases]),
              fp_stab=np.concatenate([c[2] for c in cases]), n_cert=np.ones(len(cases), dtype=np.uint8))
    sizes = real_grn.scc_sizes(adj)
    meta = {"name": name, "source": "validation", "reference": f"{net.model}: {net.condition}",
            "same_network_as": same, "genes": net.genes, "n_genes": len(net.genes),
            "n_edges": int((adj != 0).sum()), "scc_sizes": sizes, "n_sccs": len(sizes),
            "n_multi_sccs": int(sum(s >= 2 for s in sizes)), "max_scc": int(sizes[0]),
            "scc_chain": [{"genes": [net.genes[g] for g in genes], "level": level} for genes, level in components(net)],
            "monotone": True, "constants": {}, "inputs": [],
            "boolean_steady_states": ["".join("1" if v else "0" for v in row) for row in targets],
            "dropped_genes": dropped, "surrogate_rules": surrogates, "acceptance": acceptance,
            "mean_stable_points": float(np.mean([sum(int(s) in STABLE for s in c[2]) for c in cases])),
            "thresholds_outside_switch_band": float(np.mean(np.abs(np.concatenate(offsets)) > SWITCH_BAND)),
            "sampling": {"seed": args.seed, "margin": args.margin, "hill": [args.hill_min, args.hill_max]}}
    np.save(out / "ln_tau.npy", np.stack([c[3] for c in cases]))
    np.save(out / "input_on.npy", np.zeros((len(cases), 0), dtype=bool))
    save_composition(out, ds, meta)                      # last: meta.json marks the network as complete
    print(f"{name}: {len(cases)} cases, acceptance {acceptance['rate']:.2e}, "
          f"mean fixed points {ds['n_fp'].mean():.2f}", flush=True)


def run_build(args):
    if not 0.0 < args.margin < 1.0:
        raise ValueError("--margin must lie in (0, 1)")
    device = torch_device(args.no_cuda)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    for name, net, dropped, same in gnn_networks():
        if args.networks and name not in args.networks:
            continue
        build_network(name, net, dropped, same, args, device)


# ---------------------------------------------------------------------------
# 3. Scoring
# ---------------------------------------------------------------------------
def fp_metrics(pred_fps, pred_stab, gt_fps, gt_stab, tol, n):
    """evaluate.case_metrics plus the counts behind precision and stable-point recall."""
    pred = np.asarray(pred_fps, dtype=np.float64).reshape(-1, n)
    gt = np.asarray(gt_fps, dtype=np.float64).reshape(-1, n)
    m = case_metrics(pred, pred_stab, gt, gt_stab, tol)
    pairs = match_fixed_points(gt, pred, tol)
    gt_on = [int(s) in STABLE for s in gt_stab]
    pred_on = [int(s) in STABLE for s in pred_stab]
    m.update(set_exact=int(m["n_pred"] == m["n_gt"] == m["fp_hits"]),
             stable_gt=sum(gt_on), stable_pred=sum(pred_on),
             stable_hits=sum(gt_on[i] and pred_on[j] for i, j in pairs),
             class_hits=sum(gt_on[i] == pred_on[j] for i, j in pairs))
    return m


def score_sccs(case, table, pipe, tol):
    """One row per multi-gene SCC call with the parent states taken from the solver."""
    adj, P, K, T, nh, F = case
    dag = decompose_grn(adj, P, K, T, nh, F)
    rows = []

    def infer(scc, u):
        truth = table[(scc.scc_id, u.tobytes())][0]
        if scc.n > 1:
            with torch.no_grad():
                pred = infer_scc(scc, u, pipe.root, pipe.forced, pipe.device, pipe.refine_steps)
            row = fp_metrics([p[0] for p in pred], [p[1] for p in pred], [t[0] for t in truth],
                             [t[1] for t in truth], tol, scc.n)
            row.update(scc_size=scc.n, forced=int(bool(scc.parents)))
            rows.append(row)
        return truth

    walk_dag(dag, T, nh, F, infer, dtype=np.float64)
    return rows


_WORKER_PIPE = None
_WORKER_CFG = None


def _init_score_worker(root_ckpts, forced_ckpts, refine_steps, max_calls, tol):
    global _WORKER_PIPE, _WORKER_CFG
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    _WORKER_PIPE = build_pipeline(root_ckpts, forced_ckpts, dev, refine_steps, max_calls)
    _WORKER_CFG = (tol, refine_steps, dev)


def _score_chunk(task):
    chunk_id, indices, cases, gt_list, ln_taus, targets, N, tables_chunk, seed = task
    tol, refine_steps, dev = _WORKER_CFG
    pipe = _WORKER_PIPE
    gen = seeded_generator(dev, seed + chunk_id)
    rows, scc_rows = [], []
    for idx, case, (gt_fps, gt_stab), lnt, tab in zip(indices, cases, gt_list, ln_taus, tables_chunk):
        start = time.perf_counter()
        overflow = 0
        try:
            fps, stab = pipe.predict(*case)
        except real_grn.TooManyCalls:
            fps, stab, overflow = np.zeros((0, N)), np.zeros(0, dtype=np.int64), 1
        seconds = time.perf_counter() - start
        confidence, net_calls = pipe.recorder.confidence(), len(pipe.recorder.values)
        row = {"case": idx}
        row.update(fp_metrics(fps, stab, gt_fps, gt_stab, tol, N))
        found = attractor_patterns(fps, stab, lnt)
        row.update(patterns=len(targets), patterns_predicted=len(found), pattern_hits=len(found & targets),
                   fp_hits_random=random_seed_hits(*case, row["n_pred"], refine_steps, gt_fps, tol, gen, dev),
                   confidence=confidence, net_calls=net_calls, seconds=seconds, overflow=overflow)
        rows.append(row)
        if tab is not None:
            scc_rows += [{"case": idx, **r} for r in score_sccs(case, tab, pipe, tol)]
    return rows, scc_rows


def score_network(d, pipe, args, gen, device):
    meta = json.loads((d / "meta.json").read_text())
    ds = load_composition(d)
    ln_tau = np.load(d / "ln_tau.npy")
    targets = {tuple(c == "1" for c in s) for s in meta["boolean_steady_states"]}
    N = meta["n_genes"]
    cases = [[ds[k][i] for k in CASE_KEYS] for i in range(n_cases(ds))]
    tcache = (Path(args.table_cache_dir) / f"{d.name}_tables.pkl") if getattr(args, "table_cache_dir", None) else None
    if tcache is not None and tcache.exists():
        with open(tcache, "rb") as fh:
            tables = pickle.load(fh)
    else:
        tables = solve_walk(cases, gen, device, args.max_calls)
        if tcache is not None:
            tcache.parent.mkdir(parents=True, exist_ok=True)
            with open(tcache, "wb") as fh:
                pickle.dump(tables, fh)
    workers = int(getattr(args, "workers", 1))
    if workers > 1 and len(cases) > 1:
        n_total = len(cases)
        n_chunks = min(workers * 4, n_total)
        bounds = np.linspace(0, n_total, n_chunks + 1, dtype=int)
        tasks = []
        for cid in range(n_chunks):
            a, b = int(bounds[cid]), int(bounds[cid + 1])
            if a >= b:
                continue
            idxs = list(range(a, b))
            gts = [case_fixed_points(ds, i) for i in idxs]
            tasks.append((cid, idxs, cases[a:b], gts, ln_tau[a:b], targets, N, tables[a:b], args.seed))
        ctx = mp.get_context("spawn")
        rows, scc_rows = [], []
        with ctx.Pool(workers, initializer=_init_score_worker,
                      initargs=(args.root, args.forced, args.refine_steps, args.max_calls, args.tol)) as pool:
            for r_chunk, s_chunk in pool.imap(_score_chunk, tasks):
                rows.extend(r_chunk)
                scc_rows.extend(s_chunk)
        return meta, rows, scc_rows
    rows, scc_rows = [], []
    for i, case in enumerate(cases):
        start = time.perf_counter()
        overflow = 0
        try:
            fps, stab = pipe.predict(*case)
        except real_grn.TooManyCalls:
            fps, stab, overflow = np.zeros((0, N)), np.zeros(0, dtype=np.int64), 1
        seconds = time.perf_counter() - start
        confidence, net_calls = pipe.recorder.confidence(), len(pipe.recorder.values)
        gt_fps, gt_stab = case_fixed_points(ds, i)
        row = {"case": i}
        row.update(fp_metrics(fps, stab, gt_fps, gt_stab, args.tol, N))
        found = attractor_patterns(fps, stab, ln_tau[i])
        row.update(patterns=len(targets), patterns_predicted=len(found), pattern_hits=len(found & targets),
                   fp_hits_random=random_seed_hits(*case, row["n_pred"], args.refine_steps, gt_fps, args.tol,
                                                   gen, device),
                   confidence=confidence, net_calls=net_calls, seconds=seconds, overflow=overflow)
        rows.append(row)
        if tables[i] is not None:
            scc_rows += [{"case": i, **r} for r in score_sccs(case, tables[i], pipe, args.tol)]
    return meta, rows, scc_rows


def ratio(a, b):
    return float(a) / float(b) if b else float("nan")


def aggregate(rows):
    """Case means of the exact-match scores, ratios of sums of the point scores."""
    if not rows:
        return {"cases": 0}

    def total(key):
        return sum(r[key] for r in rows)

    n = len(rows)
    return {"cases": n, "count_exact": total("count_exact") / n, "set_exact": total("set_exact") / n,
            "recall": ratio(total("fp_hits"), total("n_gt")), "precision": ratio(total("fp_hits"), total("n_pred")),
            "stable_recall": ratio(total("stable_hits"), total("stable_gt")),
            "stable_precision": ratio(total("stable_hits"), total("stable_pred")),
            "class_accuracy": ratio(total("class_hits"), total("fp_hits")),
            "stable_acc": float(np.nanmean([r["stable_acc"] for r in rows])),
            "stable_count_exact": total("stable_count_exact") / n}


def bootstrap(rows, numerator, denominator=None, draws=2000, seed=0):
    """95 % interval of sum(numerator) / sum(denominator) (per case when None) over resampled cases."""
    a = np.array([r[numerator] for r in rows], dtype=np.float64)
    b = np.ones(len(rows)) if denominator is None else np.array([r[denominator] for r in rows], dtype=np.float64)
    idx = np.random.default_rng(seed).integers(0, len(rows), (draws, len(rows)))
    values = a[idx].sum(axis=1) / np.maximum(b[idx].sum(axis=1), 1.0)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def network_summary(meta, rows, scc_rows):
    s = {"name": meta["name"], "genes": meta["n_genes"],
         "scc_chain": " ".join(f"{len(c['genes'])}(L{c['level']})" for c in meta["scc_chain"]),
         "max_scc": meta["max_scc"], "surrogate_rules": len(meta["surrogate_rules"]),
         "acceptance": meta["acceptance"]["rate"],
         "thresholds_outside_switch_band": meta["thresholds_outside_switch_band"],
         "mean_fixed_points": float(np.mean([r["n_gt"] for r in rows]))}
    s.update(aggregate(rows))
    s["count_exact_low"], s["count_exact_high"] = bootstrap(rows, "count_exact")
    s["recall_low"], s["recall_high"] = bootstrap(rows, "fp_hits", "n_gt")
    s["recall_random"] = ratio(sum(r["fp_hits_random"] for r in rows), sum(r["n_gt"] for r in rows))
    s["pattern_recall"] = ratio(sum(r["pattern_hits"] for r in rows), sum(r["patterns"] for r in rows))
    s["pattern_precision"] = ratio(sum(r["pattern_hits"] for r in rows), sum(r["patterns_predicted"] for r in rows))
    for label, forced in (("scc_root", 0), ("scc_forced", 1)):
        a = aggregate([r for r in scc_rows if r["forced"] == forced])
        s[f"{label}_calls"] = a["cases"]
        s[f"{label}_count_exact"] = a.get("count_exact", float("nan"))
        s[f"{label}_recall"] = a.get("recall", float("nan"))
    s["median_seconds"] = float(np.median([r["seconds"] for r in rows]))
    s["overflow"] = int(sum(r["overflow"] for r in rows))
    return s


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def build_pipeline(root_ckpts, forced_ckpts, device, refine_steps, max_calls):
    """RealPipeline with optional --forced none (unified RootNet-only mode)."""
    if not forced_ckpts or [str(p).lower() for p in forced_ckpts] == ["none"]:
        pipe = object.__new__(real_grn.RealPipeline)
        recorder = CountRecorder()
        roots = [load_root_net(p, device) for p in root_ckpts]
        ens = Ensemble(roots, recorder).eval()
        pipe.root = pipe.forced = ens
        pipe.recorder = recorder
        pipe.device, pipe.refine_steps, pipe.max_calls, pipe.calls = device, refine_steps, max_calls, 0
        return pipe
    return real_grn.RealPipeline(root_ckpts, forced_ckpts, device, refine_steps, max_calls)


def run_score(args):
    device = torch_device(args.no_cuda)
    pipe = None if getattr(args, "workers", 1) > 1 else build_pipeline(
        args.root, args.forced, device, args.refine_steps, args.max_calls)
    gen = seeded_generator(device, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dirs = sorted(p.parent for p in args.data_dir.glob("*/meta.json"))
    if not dirs:
        raise SystemExit(f"no networks in {args.data_dir}; run build first")
    table, all_rows, all_scc = [], [], []
    for d in dirs:
        meta, rows, scc_rows = score_network(d, pipe, args, gen, device)
        write_csv(args.out_dir / f"{d.name}.csv", rows)
        write_csv(args.out_dir / f"{d.name}_scc.csv", scc_rows)
        s = network_summary(meta, rows, scc_rows)
        table.append(s)
        all_rows += rows
        all_scc += scc_rows
        print(f"{d.name:<40} {s['scc_chain']:<14} cases {s['cases']:4d} | count {s['count_exact']:.3f} "
              f"recall {s['recall']:.3f} precision {s['precision']:.3f} stable recall {s['stable_recall']:.3f} "
              f"patterns {s['pattern_recall']:.3f} | SCC count root {s['scc_root_count_exact']:.3f} "
              f"forced {s['scc_forced_count_exact']:.3f}", flush=True)
    keys = ("count_exact", "set_exact", "recall", "precision", "stable_recall", "stable_precision",
            "pattern_recall", "pattern_precision", "recall_random")
    result = {"networks": table,
              "macro": {k: float(np.nanmean([s[k] for s in table])) for k in keys},
              "pooled": aggregate(all_rows),
              "pooled_scc_root": aggregate([r for r in all_scc if r["forced"] == 0]),
              "pooled_scc_forced": aggregate([r for r in all_scc if r["forced"] == 1]),
              "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    write_csv(args.out_dir / "summary.csv", table)
    (args.out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    print(f"mean over {len(table)} networks: " + ", ".join(f"{k} {v:.3f}" for k, v in result["macro"].items()))
    print(f"wrote {args.out_dir / 'summary.csv'} and {args.out_dir / 'summary.json'}")


def main():
    ap = argparse.ArgumentParser(description="Zero-shot validation on published network logic")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build", help="draw, accept and solve the parameter sets")
    p.add_argument("--data_dir", type=Path, default=CASES_DIR)
    p.add_argument("--cases", type=int, default=200, help="accepted parameter sets per network")
    p.add_argument("--max_candidates", type=int, default=400000, help="drawn parameter sets per network")
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--margin", type=float, default=0.5, help="margin of every rule, fraction of its maximum")
    p.add_argument("--hill_min", type=int, default=2)
    p.add_argument("--hill_max", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_calls", type=int, default=5000, help="SCC solves per parameter set")
    p.add_argument("--max_solved", type=int, default=4000, help="solved parameter sets per network")
    p.add_argument("--networks", nargs="*", default=None, help="network names (default: all)")
    p.add_argument("--no_cuda", action="store_true")
    p = sub.add_parser("score", help="the pipeline against the ground truth")
    p.add_argument("--data_dir", type=Path, default=CASES_DIR)
    p.add_argument("--root", nargs="+", required=True)
    p.add_argument("--forced", nargs="+", default=["none"], help="forced checkpoints or 'none' for unified RootNet")
    p.add_argument("--refine_steps", type=int, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--tol", type=float, default=0.5, help="matching tolerance in decades")
    p.add_argument("--max_calls", type=int, default=20000, help="SCC calls per prediction")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--table_cache_dir", type=Path, default=None, help="optional cache dir for ground-truth SCC tables")
    p.add_argument("--workers", type=int, default=1, help="CPU scoring workers (1: use --no_cuda/device sequentially)")
    p.add_argument("--no_cuda", action="store_true")
    args = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    run_build(args) if args.command == "build" else run_score(args)


if __name__ == "__main__":
    main()