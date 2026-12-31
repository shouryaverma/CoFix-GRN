"""Zero-shot test on published gene regulatory networks: their signed interaction graphs, parameter
draws from the training prior, every fixed point from the label solver as ground truth, and the steady
states of the published Boolean model as a qualitative reference.

    git clone --depth 1 https://github.com/sybila/biodivine-boolean-models work/real/sources/bbm
    python real_grn.py build --sources work/real/sources/bbm --out_dir work/real/networks --draws 50 --workers 16
    python real_grn.py evaluate --data_dir work/real/networks \
        --ckpts release/ours_full_seed0.pt release/ours_full_seed1.pt release/ours_full_seed2.pt \
        --refine_steps 0 --out_dir logs/real/ensemble_r0

build
  Every .bnet file under --sources (the Biodivine Boolean Models, a curated set of published models; the
  pyboolnet repository mixes them with random and toy networks) and the textbook circuits of BUILTIN are
  parsed. The sign of a regulation j -> i comes from
  the truth table of i's update function: activation when switching j on never switches i off,
  repression when it never switches i on; a non-monotone regulation takes the sign of its majority effect
  and marks the network non-monotone; a regulator without effect is dropped. A node whose function is
  constant is a constant; a node whose function is its own value is an input. Constants and inputs have
  no regulators in the ODE; per draw an input is on or off at random, and the out-edge thresholds of
  constants and inputs are set 10^1.2 below (on) or above (off) their level, so their regulation is fully
  on or off. Networks isomorphic to an earlier one (topology.canonical_key) are skipped. A network is kept
  when it has at most --max_genes genes, every SCC has at most --max_scc genes, and some SCC has two or
  more (one-gene SCCs involve no network call). Its Boolean steady states (x = f(x), the same under every
  update scheme) are enumerated when it has at most --max_bool_genes genes.
  Per network, --draws parameter sets from the Corpus A switch-phase prior (generate.sample_params,
  phase 1) over the whole network. Ground truth (solve_reference): every SCC solved along the
  condensation DAG by the union of two independent label-solver runs (solver.LABEL_CONFIG and four times
  its seeds, solve_union), one-gene SCCs exactly (one_gene_points); certified when every SCC solve is.
  Networks of at most 12 genes are also solved whole by solve_union on up to 10 draws, a check of the
  decomposition. A draw whose DAG walk exceeds --max_calls SCC solves is skipped.
  Output: <out_dir>/<name>/ in the composition dataset format, input_on.npy and meta.json; networks.csv
  lists every parsed network with its sizes and whether it was selected.

evaluate
  The pipeline of assemble.py with one-gene SCCs solved exactly (their scalar equation has every root on a
  log grid; the networks are trained on SCCs of 2 to 6 genes and these calls are not network calls).
  Per network the per-case rows of evaluate.py plus n_calls, n_net_calls, confidence, seconds and overflow
  (prediction exceeded --max_calls SCC calls; counted as an empty prediction), and the Boolean comparison
  over all draws: stable fixed points binarised at the log-midpoint of each gene's expression range
  (inputs by their drawn value, constants left out); published steady states whose input values were
  drawn, recovered by the ground truth and by the prediction; predicted patterns against ground-truth
  patterns. The ODE uses products of Hill factors, not the published Boolean functions, so the Boolean
  comparison is qualitative. Output: <out_dir>/<name>.{csv,json}, <out_dir>/summary.{csv,json} with pooled
  results by network size.
"""
import os

# One thread per worker process; set before numpy and torch are imported.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import json
import multiprocessing as mp
import re
import time
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from assemble import (assemble_global_fps, decompose_grn, infer_scc, infer_scc_batch, load_ensemble,
                      walk_dag, walk_dag_batched)
from data import CASE_KEYS, N_MAX, case_fixed_points, load_composition, n_cases, save_composition
from evaluate import case_row, pick_device, seeded_generator, summarize
from generate import sample_params
from solver import LABEL_CONFIG, cluster_roots, prepare_params, root_properties, solve_draws
from topology import canonical_key

BUILTIN = {
    "toggle_switch": ("Gardner, Cantor and Collins 2000, Nature 403:339", "u, !v\nv, !u\n"),
    "repressilator": ("Elowitz and Leibler 2000, Nature 403:335", "lacI, !cI\ntetR, !lacI\ncI, !tetR\n"),
    "gata1_pu1": ("Huang, Guo, May and Enver 2007, Dev Biol 305:695", "GATA1, GATA1 & !PU1\nPU1, PU1 & !GATA1\n"),
    "p53_mdm2": ("Lahav et al. 2004, Nat Genet 36:147", "p53, !Mdm2\nMdm2, p53\n"),
    "lambda_switch": ("Ptashne 2004, A Genetic Switch: Phage Lambda Revisited", "CI, CI & !Cro\nCro, !CI\n"),
    "emt_core": ("Lu, Jolly, Levine, Onuchic and Ben-Jacob 2013, PNAS 110:18144",
                 "SNAIL, !miR34\nmiR34, !SNAIL & !ZEB\nZEB, (SNAIL | ZEB) & !miR200\nmiR200, !SNAIL & !ZEB\n"),
}
SIGN_SAMPLES = 1 << 16          # truth-table rows when a function has more than 16 regulators
BOOL_CHUNK = 1 << 18
LEVEL_SHIFT = 10.0 ** 1.2       # threshold below (on) or above (off) a constant or input's level
WHOLE_CHECK_GENES = 12
WHOLE_CHECK_DRAWS = 10
SIZE_BINS = ((2, 12), (13, 30), (31, 100), (101, 10 ** 9))


class TooManyCalls(Exception):
    pass


# ---------------------------------------------------------------------------
# 1. Boolean networks in bnet format
# ---------------------------------------------------------------------------
_TOKEN = re.compile(r"\s*(?:([A-Za-z0-9_]+)|(\S))")


def tokenize(s):
    out = []
    for m in _TOKEN.finditer(s):
        if m.group(1):
            out.append(m.group(1))
        elif m.group(2):
            if m.group(2) not in "()!&|":
                raise ValueError(f"unexpected character {m.group(2)!r}")
            out.append(m.group(2))
    return out


_PRECEDENCE = {"|": 1, "&": 2, "!": 3}
_OPERATOR = {"|": ("or",), "&": ("and",), "!": ("not",)}


def parse_expression(s):
    """Postfix form of a bnet expression by the shunting-yard algorithm (no recursion, so nesting depth is
    unlimited): ("var", name), ("const", value), ("not",), ("and",), ("or",)."""
    out, ops = [], []
    expect_operand = True
    for tok in tokenize(s):
        if tok == "(":
            if not expect_operand:
                raise ValueError("missing operator before (")
            ops.append(tok)
        elif tok == ")":
            if expect_operand:
                raise ValueError("unexpected )")
            while ops and ops[-1] != "(":
                out.append(_OPERATOR[ops.pop()])
            if not ops:
                raise ValueError("unbalanced )")
            ops.pop()
        elif tok == "!":
            if not expect_operand:
                raise ValueError("unexpected !")
            ops.append(tok)
        elif tok in ("&", "|"):
            if expect_operand:
                raise ValueError(f"unexpected {tok}")
            while ops and ops[-1] != "(" and _PRECEDENCE[ops[-1]] >= _PRECEDENCE[tok]:
                out.append(_OPERATOR[ops.pop()])
            ops.append(tok)
            expect_operand = True
        else:
            if not expect_operand:
                raise ValueError(f"missing operator before {tok!r}")
            low = tok.lower()
            out.append(("const", low in ("1", "true")) if low in ("0", "1", "true", "false") else ("var", tok))
            expect_operand = False
    if expect_operand:
        raise ValueError("expression ends without an operand")
    while ops:
        op = ops.pop()
        if op == "(":
            raise ValueError("unbalanced (")
        out.append(_OPERATOR[op])
    return out


def variables(e):
    return {t[1] for t in e if t[0] == "var"}


def evaluate_ast(e, env, size):
    """Value of a postfix expression for boolean arrays env[name] of length size."""
    stack = []
    for t in e:
        kind = t[0]
        if kind == "var":
            stack.append(env[t[1]])
        elif kind == "const":
            stack.append(np.full(size, t[1], dtype=bool))
        elif kind == "not":
            stack.append(~stack.pop())
        else:
            b, a = stack.pop(), stack.pop()
            stack.append((a & b) if kind == "and" else (a | b))
    return stack[0]


def parse_bnet(text):
    """(node names in file order, {name: expression}); names used only as regulators become inputs."""
    funcs, order = {}, []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "," not in line:
            raise ValueError(f"line without a comma: {line[:40]!r}")
        target, expr = (s.strip() for s in line.split(",", 1))
        if target.lower() == "targets":
            continue
        if target in funcs:
            raise ValueError(f"{target} defined twice")
        funcs[target] = parse_expression(expr)
        order.append(target)
    for name in list(order):
        for v in sorted(variables(funcs[name])):
            if v not in funcs:
                funcs[v] = [("var", v)]
                order.append(v)
    return order, funcs


def regulation_signs(f, regs, rng):
    """[(regulator, sign, monotone)] from the truth table over regs (sampled beyond 16 regulators)."""
    k = len(regs)
    if k <= 16:
        grid = ((np.arange(1 << k)[:, None] >> np.arange(k)[None]) & 1).astype(bool)
    else:
        grid = rng.random((SIGN_SAMPLES, k)) < 0.5
    size = grid.shape[0]
    out = []
    for c, r in enumerate(regs):
        env = {q: grid[:, m] for m, q in enumerate(regs)}
        env[r] = np.ones(size, dtype=bool)
        f1 = evaluate_ast(f, env, size)
        env[r] = np.zeros(size, dtype=bool)
        f0 = evaluate_ast(f, env, size)
        up, down = int((f1 & ~f0).sum()), int((~f1 & f0).sum())
        if up == 0 and down == 0:
            out.append((r, 0, True))
        elif down == 0:
            out.append((r, 1, True))
        elif up == 0:
            out.append((r, -1, True))
        else:
            out.append((r, 1 if up >= down else -1, False))
    return out


def network_from_bnet(order, funcs, rng):
    """Signed adjacency [source, target] int8, {constant index: value}, input indices, non-monotone count."""
    idx = {n: i for i, n in enumerate(order)}
    N = len(order)
    adj = np.zeros((N, N), dtype=np.int8)
    constants, inputs, n_nonmono = {}, [], 0
    for i, name in enumerate(order):
        f = funcs[name]
        regs = sorted(variables(f))
        if not regs:
            constants[i] = bool(evaluate_ast(f, {}, 1)[0])
            continue
        if f == [("var", name)]:
            inputs.append(i)
            continue
        for r, sign, mono in regulation_signs(f, regs, rng):
            if sign:
                adj[idx[r], i] = sign
                n_nonmono += not mono
        if not adj[:, i].any():                                   # every regulator without effect
            constants[i] = bool(evaluate_ast(f, {r: np.zeros(1, dtype=bool) for r in regs}, 1)[0])
    return adj, constants, inputs, n_nonmono


def boolean_steady_states(order, funcs):
    """Every state with x = f(x), as 0/1 strings in node order."""
    N = len(order)
    found = []
    for start in range(0, 1 << N, BOOL_CHUNK):
        idx = np.arange(start, min(start + BOOL_CHUNK, 1 << N), dtype=np.int64)
        env = {name: ((idx >> i) & 1).astype(bool) for i, name in enumerate(order)}
        ok = np.ones(idx.shape[0], dtype=bool)
        for name in order:
            ok &= evaluate_ast(funcs[name], env, idx.shape[0]) == env[name]
            if not ok.any():
                break
        found.extend(idx[ok].tolist())
    return ["".join("1" if (s >> i) & 1 else "0" for i in range(N)) for s in found]


def scc_sizes(adj):
    N = adj.shape[0]
    ones1, ones2 = np.ones(N), np.ones((N, N))
    return sorted((s.n for s in decompose_grn(adj, ones1, ones1, ones2, ones2, ones2).sccs), reverse=True)


# ---------------------------------------------------------------------------
# 2. One-gene SCCs and the reference solve
# ---------------------------------------------------------------------------
def one_gene_points(Pu, K, sign, T, nh, F):
    """Every fixed point of dx/dt = Pu H(x) - K x (H = 1 without a self-loop): sign changes on a log grid
    over 12 decades below the box bound, bisection in log x; class 0 stable node, 2 unstable node,
    5 non-hyperbolic."""
    Pu, K = float(Pu), float(K)
    if sign == 0:
        return [(np.array([Pu / K]), 0, 1.0)]
    T, nh, F = float(T), float(nh), float(F)
    xmax = 1.05 * Pu / K * max(F, 1.0)

    def g(lx):
        r = np.exp(nh * (lx - np.log(T)))
        return Pu * (F * r + 1.0) / (r + 1.0) - K * np.exp(lx)

    lx = np.linspace(np.log(xmax) - 12.0 * np.log(10.0), np.log(xmax), 6001)
    s = np.sign(g(lx))
    roots = []
    for i in np.nonzero(s[:-1] != s[1:])[0]:
        if s[i] == 0:
            roots.append(lx[i])
            continue
        a, b = lx[i], lx[i + 1]
        for _ in range(100):
            m = 0.5 * (a + b)
            if np.sign(g(m)) == s[i]:
                a = m
            else:
                b = m
        roots.append(0.5 * (a + b))
    if s[-1] == 0:
        roots.append(lx[-1])
    out = []
    for lr in roots:
        if out and abs(lr - np.log(out[-1][0][0])) < 1e-9:
            continue
        x = float(np.exp(lr))
        r = (x / T) ** nh
        slope = Pu * (F - 1.0) * nh * r / (x * (1.0 + r) ** 2) - K
        cls = 5 if abs(slope) <= 1e-9 * K else (0 if slope < 0 else 2)
        out.append((np.array([x]), cls, 1.0))
    return out


REFERENCE_CONFIGS = (LABEL_CONFIG, replace(LABEL_CONFIG, seeds=tuple(4 * s for s in LABEL_CONFIG.seeds)))


def solve_union(par, n, gen, device):
    """Every fixed point found by any of REFERENCE_CONFIGS (independent label-solver runs) for each of the
    B draws in par, merged by solver.cluster_roots; root_properties of the merged sets. One run misses a
    pair of fixed points now and then, which the index sum cannot reveal."""
    found = [[] for _ in range(np.asarray(par["P"]).shape[0])]
    for scfg in REFERENCE_CONFIGS:
        res = solve_draws(par, scfg, n, gen, device)
        for b, pts in enumerate(np.split(res["state"].reshape(-1, n), np.cumsum(res["counts"])[:-1])):
            found[b].append(pts)
    roots = [cluster_roots(np.concatenate(f, axis=0)) for f in found]
    return root_properties(roots, prepare_params(par, LABEL_CONFIG.eps_box, device))


def solve_reference(p, device, gen, max_calls):
    """Every fixed point of one draw: solve_union per SCC along the condensation DAG, one-gene SCCs exactly.
    Returns (fps [m, N], stab [m], certified)."""
    adj = np.asarray(p["adj"])
    P, K, T, nh, F = (np.asarray(p[k], dtype=np.float64) for k in ("P", "K", "T", "nh", "F"))
    dag = decompose_grn(adj, P, K, T, nh, F)
    calls, cert = [0], []

    def infer(scc, u):
        calls[0] += 1
        if calls[0] > max_calls:
            raise TooManyCalls()
        g = np.asarray(scc.genes)
        if scc.n == 1:
            i = int(g[0])
            return one_gene_points(P[i] * u[0], K[i], adj[i, i], T[i, i], nh[i, i], F[i, i])
        blk = np.ix_(g, g)
        sub = {"P": (P[g] * u)[None], "K": K[g][None], "adj": adj[blk][None], "T": T[blk][None],
               "nh": nh[blk][None], "F": F[blk][None]}
        pr = solve_union(sub, scc.n, gen, device)
        cert.append(bool(pr["cons"][0]))
        return [(pr["state"][j], int(pr["stab"][j]), 1.0) for j in range(int(pr["counts"][0]))]

    asm = assemble_global_fps(dag, walk_dag(dag, T, nh, F, infer, dtype=np.float64))
    return asm["fps"].astype(np.float64), asm["stab"], all(cert)


def draw_parameters(adj, constants, inputs, draws, phase, rng):
    """Switch-phase prior over the whole network; inputs on or off at random per draw; out-edges of
    constants and inputs fully on or off."""
    par = sample_params(phase, np.repeat(adj[None], draws, axis=0), rng)
    input_on = rng.random((draws, len(inputs))) < 0.5
    fixed = {c: np.full(draws, v) for c, v in constants.items()}
    fixed.update({g: input_on[:, k] for k, g in enumerate(inputs)})
    for c, on in fixed.items():
        level = par["P"][:, c] / par["K"][:, c]
        for j in np.nonzero(adj[c] != 0)[0]:
            par["T"][:, c, j] = level * np.where(on, 1.0 / LEVEL_SHIFT, LEVEL_SHIFT)
    par["T"] = par["T"].astype(np.float32).astype(np.float64)
    return par, input_on


def build_network(job):
    name, source, reference, order, funcs, adj, constants, inputs, n_nonmono, sizes, cfg = job
    out = Path(cfg["out_dir"]) / name
    if (out / "meta.json").exists():
        return name, "present"
    t0 = time.time()
    rng = np.random.default_rng([cfg["seed"], zlib.crc32(name.encode())])
    device = torch.device(cfg["device"])
    gen = torch.Generator(device=device)
    gen.manual_seed(int(rng.integers(0, 2 ** 62)))
    N = len(order)
    bool_states = boolean_steady_states(order, funcs) if N <= cfg["max_bool_genes"] else None
    D = cfg["draws"]
    par, input_on = draw_parameters(adj, constants, inputs, D, cfg["phase"], rng)
    keep, fps_all, stab_all, counts, cert = [], [], [], [], []
    for b in range(D):
        try:
            fps, stab, ok = solve_reference({k: v[b] for k, v in par.items()}, device, gen, cfg["max_calls"])
        except TooManyCalls:
            continue
        keep.append(b)
        fps_all.append(fps)
        stab_all.append(np.asarray(stab))
        counts.append(fps.shape[0])
        cert.append(ok)
    if not keep:
        return name, f"skipped: no draw within {cfg['max_calls']} SCC solves"
    k = np.array(keep)
    whole = None
    if N <= WHOLE_CHECK_GENES:
        m = min(WHOLE_CHECK_DRAWS, k.size)
        res = solve_union({key: par[key][k[:m]] for key in ("P", "K", "adj", "T", "nh", "F")}, N, gen, device)
        agree = res["counts"] == np.array(counts[:m])
        both = res["cons"] & np.array(cert[:m])
        whole = {"draws": m, "count_agree": int(agree.sum()), "both_certified": int(both.sum()),
                 "agree_when_both_certified": int((agree & both).sum())}
    ds = {"adj": np.repeat(adj[None], k.size, axis=0), "P": par["P"][k], "K": par["K"][k], "T": par["T"][k],
          "nh": par["nh"][k], "F": par["F"][k], "n_fp": np.array(counts), "fp_state": np.concatenate(fps_all),
          "fp_stab": np.concatenate(stab_all), "n_cert": np.array(cert, dtype=np.uint8)}
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "input_on.npy", input_on[k])
    meta = {"name": name, "source": source, "reference": reference, "genes": order, "n_genes": N,
            "n_edges": int((adj != 0).sum()), "scc_sizes": sizes, "n_sccs": len(sizes),
            "n_multi_sccs": int(sum(s >= 2 for s in sizes)), "max_scc": int(sizes[0]),
            "monotone": n_nonmono == 0, "n_nonmonotone": int(n_nonmono),
            "constants": {str(c): int(v) for c, v in constants.items()}, "inputs": [int(g) for g in inputs],
            "boolean_steady_states": bool_states, "draws_requested": D, "draws_kept": int(k.size),
            "phase": cfg["phase"], "seed": cfg["seed"], "max_calls": cfg["max_calls"], "whole_check": whole}
    save_composition(out, ds, meta)
    return name, (f"{k.size}/{D} draws, mean {np.mean(counts):.2f} fixed points, certified {np.mean(cert):.2f}, "
                  f"{time.time() - t0:.0f} s")


def network_name(path):
    """The file stem; for a model file named model or network, its folder: bbm<id>_<name> for a BBM folder
    [id-..][var-..][in-..][NAME], the folder name otherwise."""
    if path.stem.lower() not in ("model", "network"):
        name = path.stem
    else:
        parts = re.findall(r"\[([^\]]+)\]", path.parent.name)
        name = f"bbm{parts[0][3:]}_{parts[-1]}" if parts and parts[0].startswith("id-") else path.parent.name
    return re.sub(r"[^A-Za-z0-9_-]", "_", name).lower()


def collect(sources):
    items = [(name, "builtin", ref, text) for name, (ref, text) in BUILTIN.items()]
    for path in sorted(Path(sources).rglob("*.bnet")):
        items.append((network_name(path), str(path), "", path.read_text(errors="replace")))
    return items


def run_build(args):
    if args.max_scc > N_MAX:
        raise ValueError(f"max_scc must be at most {N_MAX}, the networks' gene limit")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"out_dir": str(out_dir), "draws": args.draws, "phase": args.phase, "seed": args.seed,
           "max_calls": args.max_calls, "max_bool_genes": args.max_bool_genes, "device": args.device}
    rows, jobs, seen, used = [], [], {}, set()
    for name, source, reference, text in collect(args.sources):
        row = {"name": name, "source": source, "genes": "", "edges": "", "sccs": "", "multi_sccs": "",
               "max_scc": "", "monotone": "", "status": ""}
        rows.append(row)
        try:
            order, funcs = parse_bnet(text)
        except (ValueError, RecursionError) as e:
            row["status"] = f"parse error: {e}"[:120]
            continue
        N = len(order)
        row["genes"] = N
        if N < 2:
            row["status"] = "fewer than two genes"
            continue
        if N > args.max_genes:
            row["status"] = "more genes than max_genes"
            continue
        adj, constants, inputs, n_nonmono = network_from_bnet(order, funcs, np.random.default_rng(0))
        sizes = scc_sizes(adj)
        row.update(edges=int((adj != 0).sum()), sccs=len(sizes), multi_sccs=sum(s >= 2 for s in sizes),
                   max_scc=sizes[0], monotone=int(n_nonmono == 0))
        if sizes[0] > args.max_scc:
            row["status"] = "SCC larger than max_scc"
            continue
        if sizes[0] < 2:
            row["status"] = "no SCC of two or more genes"
            continue
        key = canonical_key(adj)
        if key in seen:
            row["status"] = f"duplicate of {seen[key]}"
            continue
        unique = name
        while unique in used:
            unique += "_b"
        seen[key] = unique
        used.add(unique)
        row["name"] = unique
        row["status"] = "selected"
        jobs.append((unique, source, reference, order, funcs, adj, constants, inputs, n_nonmono, sizes, cfg))
    with open(out_dir / "networks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} networks parsed, {len(jobs)} selected (list: {out_dir / 'networks.csv'})", flush=True)
    done = 0
    if args.workers <= 1:
        results = map(build_network, jobs)
        for name, msg in results:
            done += 1
            print(f"[{done}/{len(jobs)}] {name}: {msg}", flush=True)
    else:
        with mp.get_context("spawn").Pool(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            for name, msg in pool.imap_unordered(build_network, jobs):
                done += 1
                print(f"[{done}/{len(jobs)}] {name}: {msg}", flush=True)


# ---------------------------------------------------------------------------
# 3. Zero-shot evaluation
# ---------------------------------------------------------------------------
class RealPipeline:
    """assemble.Pipeline with one-gene SCCs solved exactly, batched SCC contexts, and a call cap."""

    def __init__(self, ckpts, device, refine_steps, max_calls, verify_brouwer=True,
                 keep_converged=False, log_update=True):
        self.model, self.recorder = load_ensemble(ckpts, device)
        self.device, self.refine_steps, self.max_calls = device, refine_steps, max_calls
        self.verify_brouwer = verify_brouwer
        self.keep_converged = keep_converged
        self.log_update = log_update
        self.calls = 0

    def infer_batch(self, scc, u_batch):
        self.calls += len(u_batch)
        if self.calls > self.max_calls:
            raise TooManyCalls()
        if scc.n == 1:
            return [one_gene_points(scc.P[0] * u[0], scc.K[0], scc.adj_intra[0, 0],
                                    scc.T[0, 0], scc.nh[0, 0], scc.F[0, 0]) for u in u_batch]
        return infer_scc_batch(scc, u_batch, self.model, self.device, self.refine_steps,
                               verify_brouwer=self.verify_brouwer, keep_converged=self.keep_converged,
                               log_update=self.log_update)

    def predict(self, adj, P, K, T, nh, F):
        self.recorder.reset()
        self.calls = 0
        with torch.no_grad():
            dag = decompose_grn(adj, P, K, T, nh, F)
            asm = assemble_global_fps(dag, walk_dag_batched(dag, T, nh, F, self.infer_batch))
        return asm["fps"], asm["stab"]


def expression_midpoint(adj, P, K, F):
    """Log-midpoint of every gene's range [P/K prod min(F, 1), P/K prod max(F, 1)] over its regulators."""
    edge = np.asarray(adj) != 0
    lo = np.where(edge, np.minimum(F, 1.0), 1.0).prod(axis=0)
    hi = np.where(edge, np.maximum(F, 1.0), 1.0).prod(axis=0)
    return P / K * np.sqrt(lo * hi)


def stable_patterns(fps, stab, case, internal, inputs, input_on):
    """0/1 strings over the non-constant genes (sorted) of the stable fixed points."""
    adj, P, K, _, _, F = case
    mid = expression_midpoint(adj, np.asarray(P, dtype=np.float64), np.asarray(K, dtype=np.float64),
                              np.asarray(F, dtype=np.float64))
    genes = sorted(internal + inputs)
    fixed = {g: bool(v) for g, v in zip(inputs, input_on)}
    out = set()
    for x, s in zip(np.asarray(fps), np.asarray(stab)):
        if int(s) in (0, 1):
            out.add("".join("1" if (fixed[g] if g in fixed else x[g] > mid[g]) else "0" for g in genes))
    return out


def ratio(a, b):
    return a / b if b else ""


def evaluate_network(d, pipe, args, gen, device):
    meta = json.loads((d / "meta.json").read_text())
    ds = load_composition(d)
    input_on = np.load(d / "input_on.npy")
    N = n_cases(ds) if args.max_cases is None else min(n_cases(ds), args.max_cases)
    constants = {int(c) for c in meta["constants"]}
    inputs = meta["inputs"]
    internal = [g for g in range(meta["n_genes"]) if g not in constants and g not in inputs]
    rows, gt_on, pred_on = [], set(), set()
    for i in range(N):
        case = [ds[k][i] for k in CASE_KEYS]
        t0 = time.perf_counter()
        overflow = 0
        try:
            fps, stab = pipe.predict(*case)
        except TooManyCalls:
            fps, stab, overflow = np.zeros((0, meta["n_genes"])), np.zeros(0, dtype=np.int64), 1
        seconds = time.perf_counter() - t0
        row = case_row(ds, i, fps, stab, args, gen, device)
        row.update(confidence=pipe.recorder.confidence(), n_calls=pipe.calls, n_net_calls=pipe.recorder.count(),
                   seconds=seconds, overflow=overflow)
        rows.append(row)
        gt_fps, gt_stab = case_fixed_points(ds, i)
        gt_on |= stable_patterns(gt_fps, gt_stab, case, internal, inputs, input_on[i])
        pred_on |= stable_patterns(fps, stab, case, internal, inputs, input_on[i])
    with open(args.out / f"{d.name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    s_all = summarize(rows)
    s_cert = summarize([r for r in rows if r["certified"] == 1])
    summary = {"name": d.name, "source": meta["source"], "genes": meta["n_genes"], "edges": meta["n_edges"],
               "sccs": meta["n_sccs"], "multi_sccs": meta["n_multi_sccs"], "max_scc": meta["max_scc"],
               "monotone": int(meta["monotone"]), "cases": s_all["cases"],
               "certified": float(np.mean([r["certified"] == 1 for r in rows])),
               "count_exact": s_all["count_exact"], "set_exact": s_all["set_exact"],
               "fp_hd": s_all["fp_hd"], "stable_acc": s_all["stable_acc"],
               "stable_count_exact": s_all["stable_count_exact"], "fp_hd_random": s_all["fp_hd_random"],
               "count_exact_certified": s_cert.get("count_exact", ""), "fp_hd_certified": s_cert.get("fp_hd", ""),
               "mean_gt": float(np.mean([r["n_gt"] for r in rows])),
               "mean_pred": float(np.mean([r["n_pred"] for r in rows])),
               "net_calls": float(np.mean([r["n_net_calls"] for r in rows])),
               "overflow": int(sum(r["overflow"] for r in rows)),
               "median_seconds": float(np.median([r["seconds"] for r in rows]))}
    states = meta["boolean_steady_states"]
    summary.update(bool_states="", bool_states_drawn="", bool_recall_gt="", bool_recall_pred="")
    if states is not None:
        genes = sorted(internal + inputs)
        drawn = {tuple(bool(v) for v in row) for row in input_on[:N]}
        pos = {g: j for j, g in enumerate(genes)}
        B = {"".join(s[g] for g in genes) for s in states}
        B = {b for b in B if tuple(b[pos[g]] == "1" for g in inputs) in drawn}
        summary.update(bool_states=len(states), bool_states_drawn=len(B),
                       bool_recall_gt=ratio(len(B & gt_on), len(B)), bool_recall_pred=ratio(len(B & pred_on), len(B)))
    summary.update(pattern_recall=ratio(len(pred_on & gt_on), len(gt_on)),
                   pattern_precision=ratio(len(pred_on & gt_on), len(pred_on)))
    (args.out / f"{d.name}.json").write_text(json.dumps({"summary": summary, "config": vars_json(args)}, indent=2))
    return summary


def vars_json(args):
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}


def pooled(groups, out_dir):
    """Pooled metrics over the cases of each group of networks, and their macro averages."""
    res = {}
    for label, names in groups.items():
        rows = []
        for name in names:
            with open(out_dir / f"{name}.csv", newline="") as fh:
                rows += list(csv.DictReader(fh))
        s = summarize(rows) if rows else {"cases": 0}
        s["certified_only"] = summarize([r for r in rows if int(r["certified"]) == 1]) if rows else {"cases": 0}
        s["networks"] = len(names)
        res[label] = s
    return res


def run_evaluate(args):
    device = pick_device(args.no_cuda)
    pipe = RealPipeline(args.ckpts, device, args.refine_steps, args.max_calls,
                        verify_brouwer=not args.no_brouwer, keep_converged=args.keep_converged,
                        log_update=not args.update_x)
    gen = seeded_generator(device, args.baseline_seed)
    args.out = Path(args.out_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    nets = sorted(p.parent for p in Path(args.data_dir).glob("*/meta.json"))
    if args.networks:
        nets = [d for d in nets if d.name in set(args.networks)]
    table = []
    for j, d in enumerate(nets):
        done = args.out / f"{d.name}.json"
        if done.exists():
            s = json.loads(done.read_text())["summary"]
        else:
            s = evaluate_network(d, pipe, args, gen, device)
        table.append(s)
        print(f"[{j + 1}/{len(nets)}] {d.name:<40} genes {s['genes']:4d} max SCC {s['max_scc']:2d} "
              f"cases {s['cases']:3d} | count {s['count_exact']:.3f} fp_hd {s['fp_hd']:.3f} "
              f"stable_acc {s['stable_acc']:.3f} | Boolean recall gt {s['bool_recall_gt']} pred {s['bool_recall_pred']}",
              flush=True)
    if not table:
        print("no networks")
        return
    with open(args.out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    groups = {"all": [s["name"] for s in table]}
    monotone = [s["name"] for s in table if s["monotone"]]
    if monotone:
        groups["monotone"] = monotone
    for lo, hi in SIZE_BINS:
        names = [s["name"] for s in table if lo <= s["genes"] <= hi]
        if names:
            groups[f"genes_{lo}_{hi}" if hi < 10 ** 9 else f"genes_{lo}_up"] = names
    for lo, hi in ((2, 6), (7, 10)):                # SCC sizes trained on; larger SCCs, untrained
        names = [s["name"] for s in table if lo <= s["max_scc"] <= hi]
        if names:
            groups[f"max_scc_{lo}_{hi}"] = names
    res = pooled(groups, args.out)
    for label, names in groups.items():
        sub = [s for s in table if s["name"] in set(names)]
        res[label]["macro_count_exact"] = float(np.mean([s["count_exact"] for s in sub]))
        rec = [s for s in sub if s["bool_recall_gt"] != ""]
        res[label]["boolean_networks"] = len(rec)
        if rec:
            res[label]["macro_bool_recall_gt"] = float(np.mean([s["bool_recall_gt"] for s in rec]))
            res[label]["macro_bool_recall_pred"] = float(np.mean([s["bool_recall_pred"] for s in rec]))
    (args.out / "summary.json").write_text(json.dumps({"pooled": res, "config": vars_json(args)}, indent=2))
    for label, s in res.items():
        if s["cases"]:
            print(f"{label:<16} networks {s['networks']:3d} cases {s['cases']:5d} | count {s['count_exact']:.3f} "
                  f"(macro {s['macro_count_exact']:.3f}) fp_hd {s['fp_hd']:.3f} stable_acc {s['stable_acc']:.3f}")
    print(f"wrote {args.out / 'summary.csv'} and {args.out / 'summary.json'}")


# ---------------------------------------------------------------------------
# 4. Command line
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Zero-shot test on published GRNs")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build", help="parse, select, draw parameters, solve the ground truth")
    p.add_argument("--sources", required=True, help="directory searched for .bnet files")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--draws", type=int, default=50, help="parameter draws per network")
    p.add_argument("--phase", type=int, default=1, choices=(0, 1), help="generate.sample_params prior")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_genes", type=int, default=200)
    p.add_argument("--max_scc", type=int, default=10, help="largest SCC (networks take at most 10 genes)")
    p.add_argument("--max_bool_genes", type=int, default=22, help="largest network whose Boolean steady states are enumerated")
    p.add_argument("--max_calls", type=int, default=5000, help="SCC solves per draw")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p = sub.add_parser("evaluate", help="the pipeline against the ground truth, zero-shot")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--refine_steps", type=int, required=True)
    p.add_argument("--no_brouwer", action="store_true")
    p.add_argument("--keep_converged", action="store_true")
    p.add_argument("--update_x", action="store_true")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--networks", nargs="*", default=None, help="network names (default: all)")
    p.add_argument("--max_cases", type=int, default=None)
    p.add_argument("--max_calls", type=int, default=20000, help="SCC calls per prediction")
    p.add_argument("--hd_tol", type=float, default=0.5)
    p.add_argument("--baseline_seed", type=int, default=0)
    p.add_argument("--no_cuda", action="store_true")
    args = ap.parse_args(argv)
    run_build(args) if args.command == "build" else run_evaluate(args)


if __name__ == "__main__":
    main()