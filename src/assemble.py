"""Composition pipeline for GRNs of any size.

decompose_grn splits a GRN into SCCs ordered along the condensation DAG; walk_dag calls the unified
SCC operator (SCCNet) on every SCC in its exact forced frame P' = P * u (u = 1 on roots, and constant
upstream Hill product u per consistent choice of parent fixed points on downstream SCCs);
assemble_global_fps enumerates the consistent paths (the Jacobian is block lower-triangular, so global
stability combines the per-SCC classes). Ensembles merge their members per SCC call; a Pipeline is an
ensemble, one member being a single model. solve_dag runs the numerical solver along the same DAG.
extract_case_labels goes the other way: from the global fixed points of a GRN to the labels of every
branch (one SCC under one parent context).
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from data import EPS_BOX
from model import decode_position, decode_slots, hill_jacobian, load_scc_net, newton_refine_with_resid
from solver import HYPER_TOL, prepare_params, root_properties, solve_draws
from topology import feedback_loops, loop_class

STAB_STABLE_NODE, STAB_STABLE_SPIRAL, STAB_UNSTABLE_NODE, STAB_UNSTABLE_SPIRAL = 0, 1, 2, 3
STAB_SADDLE, STAB_NONHYP, STAB_UNKNOWN = 4, 5, 6
STABLE_CLASSES = {STAB_STABLE_NODE, STAB_STABLE_SPIRAL}
DEDUP_TOL = 0.01     # decades: refined slots this close in every gene are one fixed point
CONV_TOL = 1e-6      # max relative ODE residual for a refined slot to count as a verified root


def thomas_class(adj_intra):
    """(Thomas class 1 / 2 / 3, has a positive loop); a capped cycle search counts as class 3."""
    fb = feedback_loops(adj_intra)
    if fb is None:
        return 3, True
    return loop_class(fb[0], fb[1]), bool(fb[0])


# ---------------------------------------------------------------------------
# 1. Decomposition
# ---------------------------------------------------------------------------
@dataclass
class SccNode:
    scc_id: int               # topological index (roots first)
    genes: List[int]          # sorted global gene indices
    n: int
    adj_intra: np.ndarray     # [n, n] intra-SCC parameters
    P: np.ndarray
    K: np.ndarray
    T: np.ndarray
    nh: np.ndarray
    F: np.ndarray
    parents: List[int] = field(default_factory=list)
    children: List[int] = field(default_factory=list)
    tc: int = 0               # cached Thomas class (0 => lazy-computed once)
    has_pos_fb: bool = False


@dataclass
class Dag:
    n_genes: int
    sccs: List[SccNode]
    roots: List[int]
    # (parent scc, child scc) -> {child-local gene: [(global source, global target), ...]}
    inter_edges: Dict[Tuple[int, int], Dict[int, List[Tuple[int, int]]]] = field(default_factory=dict)


def _tarjan_scc(n, adj_bool):
    """SCCs in reverse topological order (iterative Tarjan)."""
    counter = 0
    stack, sccs = [], []
    lowlink, index = [0] * n, [0] * n
    on_stack, seen = [False] * n, [False] * n
    for v in range(n):
        if seen[v]:
            continue
        call_stack = [(v, iter(range(n)))]
        index[v] = lowlink[v] = counter
        counter += 1
        seen[v] = on_stack[v] = True
        stack.append(v)
        while call_stack:
            node, neighbors = call_stack[-1]
            w = next(neighbors, None)
            if w is not None:
                if not adj_bool[node, w]:
                    continue
                if not seen[w]:
                    index[w] = lowlink[w] = counter
                    counter += 1
                    seen[w] = on_stack[w] = True
                    stack.append(w)
                    call_stack.append((w, iter(range(n))))
                elif on_stack[w]:
                    lowlink[node] = min(lowlink[node], index[w])
                continue
            call_stack.pop()
            if call_stack:
                parent = call_stack[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index[node]:
                scc = []
                while True:
                    w = stack.pop()
                    on_stack[w] = False
                    scc.append(w)
                    if w == node:
                        break
                sccs.append(scc)
    return sccs


def decompose_grn(adj, P, K, T, nh, F):
    """Condensation DAG of a GRN; SCCs in topological order with their intra-SCC parameters."""
    N = adj.shape[0]
    adj_bool = adj != 0
    raw = _tarjan_scc(N, adj_bool)[::-1]
    gene_to_scc = np.zeros(N, dtype=int)
    for sid, genes in enumerate(raw):
        gene_to_scc[genes] = sid
    n_sccs = len(raw)
    cond = np.zeros((n_sccs, n_sccs), dtype=bool)
    pairs: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for i in range(N):
        for j in range(N):
            if adj_bool[i, j] and gene_to_scc[i] != gene_to_scc[j]:
                key = (int(gene_to_scc[i]), int(gene_to_scc[j]))
                cond[key] = True
                pairs.setdefault(key, []).append((i, j))
    nodes = []
    for sid, genes in enumerate(raw):
        g = sorted(genes)
        n = len(g)
        adj_intra = np.zeros((n, n), dtype=adj.dtype)
        T_i, nh_i, F_i = (np.ones((n, n), dtype=np.float32) for _ in range(3))
        for a, ga in enumerate(g):
            for b, gb in enumerate(g):
                adj_intra[a, b] = adj[ga, gb]
                T_i[a, b], nh_i[a, b], F_i[a, b] = T[ga, gb], nh[ga, gb], F[ga, gb]
        tc, has_pos = thomas_class(adj_intra)
        nodes.append(SccNode(scc_id=sid, genes=g, n=n, adj_intra=adj_intra,
                             P=P[g].astype(np.float32), K=K[g].astype(np.float32), T=T_i, nh=nh_i, F=F_i,
                             parents=[s for s in range(n_sccs) if cond[s, sid]],
                             children=[s for s in range(n_sccs) if cond[sid, s]],
                             tc=tc, has_pos_fb=has_pos))
    inter: Dict[Tuple[int, int], Dict[int, List[Tuple[int, int]]]] = {}
    for (sa, sb), edges in pairs.items():
        local_b = {g: i for i, g in enumerate(nodes[sb].genes)}
        for gi, gj in edges:
            inter.setdefault((sa, sb), {}).setdefault(local_b[gj], []).append((gi, gj))
    return Dag(n_genes=N, sccs=nodes, roots=[s.scc_id for s in nodes if not s.parents], inter_edges=inter)


# ---------------------------------------------------------------------------
# 2. Network calls along the DAG
# ---------------------------------------------------------------------------
@dataclass
class BranchNode:
    """One fixed point of one SCC under one choice of parent fixed points."""
    scc_id: int
    fp_idx: int
    x_local: np.ndarray
    stab: int
    exist_prob: float
    children: Dict[int, List["BranchNode"]] = field(default_factory=dict)
    # this node and the node chosen for every ancestor SCC, {scc_id: BranchNode}
    context: Dict[int, "BranchNode"] = field(default_factory=dict, repr=False, compare=False)


def _scc_thomas(scc):
    """Return cached (Thomas class, has_pos_fb) of an SccNode, computing once if unset."""
    if scc.tc == 0:
        scc.tc, scc.has_pos_fb = thomas_class(scc.adj_intra)
    return scc.tc, scc.has_pos_fb


def scc_batch_many(scc, u_batch, device):
    """Batched tensor dict [B, ...] of one SCC under B forcing vectors u_batch [B, n]."""
    u_arr = np.asarray(u_batch, dtype=np.float32)
    if u_arr.ndim == 1:
        u_arr = u_arr[None, :]
    B, n = u_arr.shape[0], scc.n
    P = scc.P[None, :] * u_arr[:, :n]
    gain = np.where(scc.adj_intra != 0, np.maximum(scc.F, 1.0), 1.0).prod(axis=0)
    xmax = np.maximum(1.05 * P / np.maximum(scc.K[None, :], 1e-6) * gain[None, :], 1e-6)
    tc, has_pos = _scc_thomas(scc)

    def rep1(a):
        return torch.as_tensor(np.asarray(a, dtype=np.float32), dtype=torch.float32,
                               device=device).unsqueeze(0).expand(B, -1).contiguous()

    def rep2(a):
        return torch.as_tensor(np.asarray(a, dtype=np.float32), dtype=torch.float32,
                               device=device).unsqueeze(0).expand(B, -1, -1).contiguous()

    return {
        "n": torch.full((B,), n, dtype=torch.long, device=device),
        "P": torch.as_tensor(P, dtype=torch.float32, device=device),
        "K": rep1(scc.K),
        "xmax": torch.as_tensor(xmax, dtype=torch.float32, device=device),
        "u": torch.as_tensor(u_arr[:, :n], dtype=torch.float32, device=device),
        "adj": rep2(scc.adj_intra), "T": rep2(scc.T), "nh": rep2(scc.nh), "F": rep2(scc.F),
        "tc": torch.full((B,), tc, dtype=torch.long, device=device),
        "has_pos_fb": torch.full((B,), has_pos, dtype=torch.bool, device=device),
        "node_mask": torch.ones(B, n, dtype=torch.bool, device=device),
    }


def scc_batch(scc, u, device):
    """One-sample batch of an SCC under forcing u: the network sees P * u and its invariant box."""
    return scc_batch_many(scc, np.asarray(u, dtype=np.float32)[None, :], device)


def compute_forcing(dag, parent_id, child_id, parent_x, T, nh, F, dtype=np.float32):
    """u [n_child]: product of the Hill factors of the parent's edges into the child at parent_x
    (float64 arithmetic, returned as dtype)."""
    u = np.ones(dag.sccs[child_id].n, dtype=np.float64)
    edge_map = dag.inter_edges.get((parent_id, child_id))
    if edge_map is None:
        return u.astype(dtype)
    local = {g: i for i, g in enumerate(dag.sccs[parent_id].genes)}
    for lj, edges in edge_map.items():
        for gi, gj in edges:
            r = (max(float(parent_x[local[gi]]), 1e-300) / float(T[gi, gj])) ** float(nh[gi, gj])
            u[lj] *= (float(F[gi, gj]) * r + 1.0) / (r + 1.0)
    return u.astype(dtype)


def _exact_jacobian_properties(x_np, P_np, K_np, adj_np, T_np, nh_np, F_np):
    """Exact float64 stability classes (0..5) and Brouwer indices (-1, 0, +1) from eigenvalues of J."""
    M, n = x_np.shape
    if M == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    X = torch.as_tensor(np.ascontiguousarray(x_np, dtype=np.float64)[None], dtype=torch.float64)
    P = torch.as_tensor(np.ascontiguousarray(P_np, dtype=np.float64)[None], dtype=torch.float64)
    K = torch.as_tensor(np.ascontiguousarray(K_np, dtype=np.float64)[None], dtype=torch.float64)
    adj = torch.as_tensor(np.ascontiguousarray(adj_np, dtype=np.float64)[None], dtype=torch.float64)
    T = torch.as_tensor(np.ascontiguousarray(T_np, dtype=np.float64)[None], dtype=torch.float64)
    nh = torch.as_tensor(np.ascontiguousarray(nh_np, dtype=np.float64)[None], dtype=torch.float64)
    F = torch.as_tensor(np.ascontiguousarray(F_np, dtype=np.float64)[None], dtype=torch.float64)
    J = hill_jacobian(X, P, K, adj, T, nh, F)[0].numpy()
    stabs = np.full(M, STAB_SADDLE, dtype=np.int64)
    bidx = np.zeros(M, dtype=np.int64)
    for i in range(M):
        if not np.isfinite(J[i]).all():
            stabs[i] = STAB_NONHYP
            continue
        ev = np.linalg.eigvals(J[i])
        re, im = ev.real, ev.imag
        rho = max(float(np.abs(ev).max()), 1e-300)
        tol = HYPER_TOL * rho
        if (np.abs(re) <= tol).any():
            stabs[i] = STAB_NONHYP
        else:
            cplx = bool((np.abs(im) > tol).any())
            if (re < 0).all():
                stabs[i] = STAB_STABLE_SPIRAL if cplx else STAB_STABLE_NODE
            elif (re > 0).all():
                stabs[i] = STAB_UNSTABLE_SPIRAL if cplx else STAB_UNSTABLE_NODE
            else:
                stabs[i] = STAB_SADDLE
            n_pos_real = int(((re > 0) & (np.abs(im) <= tol)).sum())
            bidx[i] = 1 - 2 * (n_pos_real % 2)
    return stabs, bidx


def _decode_pure_ml(x_row, xmax_row, stab_row, el_row, ep_row, k_head):
    """Pure-ML (R = 0) decoding: top k_head distinct slots in descending exist_logit order."""
    x_row = np.where(np.isfinite(x_row), x_row, 0.5 * xmax_row[None, :])
    picked, dups = [], []
    for k in np.argsort(-el_row).tolist():
        if len(picked) == k_head:
            break
        lx = np.log10(np.clip(x_row[k], 1e-30, None))
        if any(np.max(np.abs(lx - ly)) < DEDUP_TOL for _, ly in picked):
            dups.append((k, lx))
        else:
            picked.append((k, lx))
    picked += dups[:k_head - len(picked)]
    return [(x_row[k].copy(), int(stab_row[k]), float(ep_row[k])) for k, _ in picked]


def infer_scc_batch(scc, u_batch, model, device, refine_steps, verify_brouwer=True,
                    keep_converged=False, log_update=True):
    """Batched inference for one SCC across B forcing contexts u_batch [B, n].

    When refine_steps == 0: pure neural inference (top k_head distinct slots, neural stability).
    When refine_steps > 0: damped log-space relative Newton on all slots, exact Jacobian eigenvalue
    stability on ODE-converged roots (rel_resid < CONV_TOL), and (when verify_brouwer=True) accepting
    the complete deduplicated converged set whenever it is odd, hyperbolic, and Brouwer-certified
    (sum sgn det(-J) == +1), otherwise falling back to k_head converged-first slots.
    """
    batch = scc_batch_many(scc, u_batch, device)
    with torch.no_grad():
        out = model(batch)
        n = scc.n
        B = batch["P"].shape[0]
        P, Kd, xmax = batch["P"].double(), batch["K"].double(), batch["xmax"].double()
        T, nh, F = batch["T"].double(), batch["nh"].double(), batch["F"].double()
        k_heads = decode_slots(out).sum(dim=-1)
        x = decode_position(out["pos"].double(), xmax.unsqueeze(1))
        rel_res = None
        if refine_steps > 0:
            x, rel_res = newton_refine_with_resid(
                x, P, Kd, xmax, batch["adj"].double(), T, nh, F, batch["node_mask"], refine_steps,
                log_update=log_update,
            )
        # Single GPU -> CPU transfer for the entire SCC batch
        x_all = x[:, :, :n].cpu().numpy()
        xmax_all = xmax[:, :n].cpu().numpy()
        P_all = P[:, :n].cpu().numpy()
        k_heads_np = k_heads.cpu().numpy()
        stab_all = out["stab_logit"].float().argmax(-1).cpu().numpy()
        el_all = out["exist_logit"].float().cpu().numpy()
        ep_all = 1.0 / (1.0 + np.exp(-np.clip(el_all, -40.0, 40.0)))
        rel_all = rel_res.cpu().numpy() if rel_res is not None else None

    if refine_steps <= 0:
        return record_counts(model, out["count_logit"], [
            _decode_pure_ml(x_all[bi], xmax_all[bi], stab_all[bi], el_all[bi], ep_all[bi], int(k_heads_np[bi]))
            for bi in range(B)
        ])

    K_np = scc.K.astype(np.float64)
    adj_np = scc.adj_intra.astype(np.float64)
    T_np = scc.T.astype(np.float64)
    nh_np = scc.nh.astype(np.float64)
    F_np = scc.F.astype(np.float64)
    results = []
    for bi in range(B):
        k_head = int(k_heads_np[bi])
        xb = x_all[bi]
        finite_slot = np.isfinite(xb).all(axis=-1)
        xb = np.where(np.isfinite(xb), xb, 0.5 * xmax_all[bi][None, :])
        el = el_all[bi]
        ep = ep_all[bi]
        st_nn = stab_all[bi]
        conv = finite_slot & np.isfinite(rel_all[bi]) & (rel_all[bi] < CONV_TOL)
        order = np.argsort(-el).tolist()

        # Deduplicate all ODE-converged roots in descending exist_logit order
        conv_uniq = []
        for k in order:
            if not conv[k]:
                continue
            lx = np.log10(np.clip(xb[k], 1e-30, None))
            if not any(np.max(np.abs(lx - ly)) < DEDUP_TOL for _, ly in conv_uniq):
                conv_uniq.append((k, lx))

        conv_idx = [k for k, _ in conv_uniq]
        conv_stabs, conv_bidx = _exact_jacobian_properties(xb[conv_idx], P_all[bi], K_np, adj_np, T_np, nh_np, F_np)
        stab_map = {k: int(s) for k, s in zip(conv_idx, conv_stabs)}
        n_conv = len(conv_uniq)
        brouwer_ok = (n_conv > 0) and (n_conv % 2 == 1) and bool((conv_bidx != 0).all()) and (int(conv_bidx.sum()) == 1)

        if (keep_converged and n_conv > 0) or (verify_brouwer and brouwer_ok):
            results.append([(xb[k].copy(), stab_map[k], float(ep[k])) for k in conv_idx])
            continue

        # Fallback: k_head slots prioritizing unique converged roots, then remaining distinct high-prob slots
        picked = list(conv_uniq[:k_head])
        dups = []
        if len(picked) < k_head:
            for k in order:
                if len(picked) == k_head:
                    break
                lx = np.log10(np.clip(xb[k], 1e-30, None))
                if any(np.max(np.abs(lx - ly)) < DEDUP_TOL for _, ly in picked):
                    dups.append((k, lx))
                else:
                    picked.append((k, lx))
            picked += dups[:k_head - len(picked)]
        pts = []
        for k, _ in picked:
            if k in stab_map:
                st = stab_map[k]
            elif conv[k]:
                st_arr, _ = _exact_jacobian_properties(xb[k:k + 1], P_all[bi], K_np, adj_np, T_np, nh_np, F_np)
                st = int(st_arr[0])
            else:
                st = int(st_nn[k])
            pts.append((xb[k].copy(), st, float(ep[k])))
        results.append(pts)
    return record_counts(model, out["count_logit"], results)


def infer_scc(scc, u, model, device, refine_steps, verify_brouwer=True, keep_converged=False, log_update=True):
    """Single-context SCC inference; thin wrapper around infer_scc_batch."""
    return infer_scc_batch(scc, np.asarray(u, dtype=np.float32)[None, :], model, device, refine_steps,
                           verify_brouwer=verify_brouwer, keep_converged=keep_converged,
                           log_update=log_update)[0]


def parent_contexts(parent_nodes):
    """Choices of one node per parent SCC whose ancestor assignments agree (in a diamond A -> B,
    A -> C, (B, C) -> D, B and C must descend from the same fixed point of A). Returns
    (nodes, merged context) pairs, first parent outermost."""
    combos = [((), {})]
    for nodes in parent_nodes:
        extended = []
        for chosen, ctx in combos:
            for node in nodes:
                if all(ctx.get(s, b) is b for s, b in node.context.items()):
                    merged = dict(ctx)
                    merged.update(node.context)
                    extended.append((chosen + (node,), merged))
        combos = extended
    return combos


def walk_dag(dag, T, nh, F, infer: Callable, dtype=np.float32):
    """Calls infer(scc, u) once per root SCC and once per consistent parent context of every forced
    SCC, in topological order. Returns scc_id -> every BranchNode of that SCC."""
    branches: Dict[int, List[BranchNode]] = {s.scc_id: [] for s in dag.sccs}
    for scc in dag.sccs:
        contexts = parent_contexts([branches[p] for p in scc.parents]) if scc.parents else [((), {})]
        for parents, ctx in contexts:
            u = np.ones(scc.n, dtype=dtype)
            for pn in parents:
                u *= compute_forcing(dag, pn.scc_id, scc.scc_id, pn.x_local, T, nh, F, dtype=dtype)
            for fp_idx, (x, stab, prob) in enumerate(infer(scc, u)):
                node = BranchNode(scc_id=scc.scc_id, fp_idx=fp_idx, x_local=x, stab=stab, exist_prob=prob)
                node.context = dict(ctx)
                node.context[scc.scc_id] = node
                for pn in parents:
                    pn.children.setdefault(scc.scc_id, []).append(node)
                branches[scc.scc_id].append(node)
    return branches


def walk_dag_batched(dag, T, nh, F, infer_batch: Callable, dtype=np.float32):
    """Batched topological DAG walk: collects all consistent parent contexts of each SCC into one
    u_batch [B, n] and executes infer_batch(scc, u_batch) in a single batched call per SCC."""
    branches: Dict[int, List[BranchNode]] = {s.scc_id: [] for s in dag.sccs}
    for scc in dag.sccs:
        contexts = parent_contexts([branches[p] for p in scc.parents]) if scc.parents else [((), {})]
        if not contexts:
            continue
        u_batch = np.ones((len(contexts), scc.n), dtype=np.float64)
        for bi, (parents, _) in enumerate(contexts):
            for pn in parents:
                u_batch[bi] *= compute_forcing(dag, pn.scc_id, scc.scc_id, pn.x_local, T, nh, F, dtype=np.float64)
        batch_pts = infer_batch(scc, u_batch.astype(dtype))
        for (parents, ctx), pts in zip(contexts, batch_pts):
            for fp_idx, (x, stab, prob) in enumerate(pts):
                node = BranchNode(scc_id=scc.scc_id, fp_idx=fp_idx, x_local=x, stab=stab, exist_prob=prob)
                node.context = dict(ctx)
                node.context[scc.scc_id] = node
                for pn in parents:
                    pn.children.setdefault(scc.scc_id, []).append(node)
                branches[scc.scc_id].append(node)
    return branches


def run_inference(dag, T, nh, F, model, device, refine_steps, verify_brouwer=True,
                  keep_converged=False, log_update=True):
    return walk_dag_batched(
        dag, T, nh, F,
        lambda scc, u_batch: infer_scc_batch(scc, u_batch, model, device, refine_steps,
                                             verify_brouwer=verify_brouwer, keep_converged=keep_converged,
                                             log_update=log_update),
    )


# ---------------------------------------------------------------------------
# 3. Assembly
# ---------------------------------------------------------------------------
def global_stability(stabs):
    """Global class from per-SCC classes (block-triangular Jacobian)."""
    if any(s in (STAB_NONHYP, STAB_UNKNOWN) for s in stabs):
        return STAB_NONHYP
    if any(s == STAB_SADDLE for s in stabs):
        return STAB_SADDLE
    unstable = any(s in (STAB_UNSTABLE_NODE, STAB_UNSTABLE_SPIRAL) for s in stabs)
    stable = any(s in (STAB_STABLE_NODE, STAB_STABLE_SPIRAL) for s in stabs)
    if unstable and stable:
        return STAB_SADDLE
    if unstable:
        return STAB_UNSTABLE_SPIRAL if STAB_UNSTABLE_SPIRAL in stabs else STAB_UNSTABLE_NODE
    return STAB_STABLE_SPIRAL if STAB_STABLE_SPIRAL in stabs else STAB_STABLE_NODE


def assemble_global_fps(dag, branches):
    """Global fixed points: every path with one node per SCC in which each forced node was
    generated under all of its chosen parents. Returns fps [m, N] float32, stab [m] int32,
    exist_probs [m] float32 (product over the path) and n_fps."""
    N, n_scc = dag.n_genes, len(dag.sccs)
    fps, stab, prob = [], [], []

    def recurse(path, i):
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
    return {"fps": np.stack(fps) if fps else np.zeros((0, N), dtype=np.float32),
            "stab": np.array(stab, dtype=np.int32),
            "exist_probs": np.array(prob, dtype=np.float32),
            "n_fps": len(fps)}


def solve_dag(adj, P, K, T, nh, F, scfg, gen, device):
    """The numerical solver SCC by SCC along the DAG (float64), assembled like the pipeline.
    Returns (fps, stab, certified): certified when every SCC solve passed the Brouwer certificate."""
    adj, P, K, T, nh, F = (np.asarray(a, dtype=np.float64) for a in (adj, P, K, T, nh, F))
    dag = decompose_grn(adj, P, K, T, nh, F)
    certified = []

    def infer(scc, u):
        g = np.asarray(scc.genes)
        blk = np.ix_(g, g)
        par = {"P": (P[g] * u)[None], "K": K[g][None], "adj": adj[blk][None],
               "T": T[blk][None], "nh": nh[blk][None], "F": F[blk][None]}
        res = solve_draws(par, scfg, scc.n, gen, device)
        certified.append(bool(res["cons"][0]))
        k = int(res["counts"][0])
        states = res["state"][:k].reshape(k, scc.n)
        return [(states[i], int(res["stab"][i]), 1.0) for i in range(k)]

    asm = assemble_global_fps(dag, walk_dag(dag, T, nh, F, infer, dtype=np.float64))
    return asm["fps"], asm["stab"], all(certified)


# ---------------------------------------------------------------------------
# 4. Ensembles: slots of every member are matched to member 0 (Hungarian on position and existence)
#    and averaged; counts and stability by the log of the mean probabilities. The confidence of a
#    call is the probability of the decoded odd count; a network's is the product over its calls.
# ---------------------------------------------------------------------------
class CountRecorder:
    """Count confidences of the SCC contexts since the last reset, kept on the device until read."""

    def __init__(self):
        self.values = []

    def reset(self):
        self.values = []

    def count(self):
        return sum(int(v.numel()) for v in self.values)

    def confidence(self):
        if not self.values:
            return float("nan")
        return float(torch.cat([v.reshape(-1) for v in self.values]).prod().item())


def odd_confidence(count_logit):
    """Probability of the decoded (odd) count of count_logit [B, C], returning [B]."""
    p = torch.softmax(count_logit.float(), dim=-1)
    odd = p[:, 1::2]
    return odd.max(dim=-1).values / odd.sum(dim=-1).clamp_min(1e-30)


def count_confidence(count_logit, counts):
    """Probability of the returned counts [B] among the odd counts of count_logit [B, C], 0 for an even count."""
    p = torch.softmax(count_logit.float(), dim=-1)
    odd = p[:, 1::2].sum(dim=-1).clamp_min(1e-30)
    conf = p.gather(1, counts.clamp(0, p.shape[1] - 1).unsqueeze(1)).squeeze(1) / odd
    return torch.where((counts % 2 == 1) & (counts < p.shape[1]), conf, torch.zeros_like(conf))


def record_counts(model, count_logit, results):
    """Replace the confidence of the last model call by that of the counts returned."""
    recorder = getattr(model, "recorder", None)
    if recorder is not None:
        counts = torch.tensor([len(r) for r in results], device=count_logit.device)
        recorder.values[-1] = count_confidence(count_logit, counts)
    return results


def mean_log_prob(logits):
    lp = torch.stack([torch.log_softmax(l.float(), dim=-1) for l in logits])
    return torch.logsumexp(lp, dim=0) - float(np.log(len(logits)))


def _slot_cost_batch(anchor, other, node_mask):
    """Pairwise slot cost matrix [B, K, K] between anchor and other."""
    nm = node_mask.float()                                               # [B, N]
    pa, po = anchor["pos"].float(), other["pos"].float()                 # [B, K, N]
    d_pos = ((pa[:, :, None, :] - po[:, None, :, :]).abs() * nm[:, None, None, :]).sum(-1)
    d_pos = d_pos / nm.sum(-1).clamp_min(1.0)[:, None, None]
    ea = torch.sigmoid(anchor["exist_logit"].float())                    # [B, K]
    eo = torch.sigmoid(other["exist_logit"].float())                     # [B, K]
    return d_pos + (ea[:, :, None] - eo[:, None, :]).abs()


def match_to_anchor(anchor, other, node_mask):
    """For every slot of anchor, the matched slot of other ([K] for B=1, [B, K] for B>1)."""
    cost = _slot_cost_batch(anchor, other, node_mask).cpu().numpy()
    B, K, _ = cost.shape
    perms = np.empty((B, K), dtype=np.int64)
    for bi in range(B):
        rows, cols = linear_sum_assignment(cost[bi])
        perms[bi, rows] = cols
    t = torch.as_tensor(perms, device=anchor["pos"].device)
    return t[0] if B == 1 else t


def merge_outputs(outs, node_mask):
    """Merged output of M members for a batch of B SCC contexts; the member's own output when M = 1."""
    if len(outs) == 1:
        return outs[0]
    anchor = outs[0]
    B, K = anchor["exist_logit"].shape
    dev = anchor["exist_logit"].device
    costs = torch.stack([_slot_cost_batch(anchor, o, node_mask) for o in outs[1:]], dim=0).cpu().numpy()
    perms = np.empty((len(outs), B, K), dtype=np.int64)
    perms[0] = np.arange(K, dtype=np.int64)[None, :]
    for mi in range(1, len(outs)):
        for bi in range(B):
            rows, cols = linear_sum_assignment(costs[mi - 1, bi])
            perms[mi, bi, rows] = cols
    perms_t = torch.as_tensor(perms, dtype=torch.long, device=dev)
    b_idx = torch.arange(B, device=dev)[:, None]
    return {
        "count_logit": mean_log_prob([o["count_logit"] for o in outs]),
        "exist_logit": torch.stack([o["exist_logit"].float()[b_idx, perms_t[mi]] for mi, o in enumerate(outs)]).mean(0),
        "pos": torch.stack([o["pos"].float()[b_idx, perms_t[mi]] for mi, o in enumerate(outs)]).mean(0),
        "stab_logit": mean_log_prob([o["stab_logit"][b_idx, perms_t[mi]] for mi, o in enumerate(outs)]),
    }


class Ensemble(nn.Module):
    """Unified SCCNet members called on a batch of B contexts of one SCC; records count confidences."""

    def __init__(self, members, recorder):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.recorder = recorder

    def forward(self, batch):
        out = merge_outputs([m(batch) for m in self.members], batch["node_mask"])
        self.recorder.values.append(odd_confidence(out["count_logit"]))
        return out


def load_ensemble(ckpts, device):
    """(SCCNet ensemble, recorder) from one or more checkpoints."""
    if not ckpts:
        raise ValueError("give at least one checkpoint")
    recorder = CountRecorder()
    members = [load_scc_net(p, device) for p in ckpts]
    return Ensemble(members, recorder).eval(), recorder


class Pipeline:
    """Unified SCCNet ensemble with refine_steps damped log-space Newton steps per SCC (0: pure ML)."""

    def __init__(self, ckpts, device, refine_steps, verify_brouwer=True, keep_converged=False, log_update=True):
        self.model, self.recorder = load_ensemble(ckpts, device)
        self.device = device
        self.refine_steps = refine_steps
        self.verify_brouwer = verify_brouwer
        self.keep_converged = keep_converged
        self.log_update = log_update

    def predict(self, adj, P, K, T, nh, F, confidence=True):
        """assemble_global_fps of the GRN plus the DAG, the branches, the number of SCC contexts
        and (unless confidence=False, which saves one device sync) the confidence."""
        self.recorder.reset()
        with torch.no_grad():
            dag = decompose_grn(adj, P, K, T, nh, F)
            branches = run_inference(dag, T, nh, F, self.model, self.device, self.refine_steps,
                                     verify_brouwer=self.verify_brouwer, keep_converged=self.keep_converged,
                                     log_update=self.log_update)
            out = assemble_global_fps(dag, branches)
        out.update(dag=dag, branches=branches, n_calls=self.recorder.count())
        if confidence:
            out["confidence"] = self.recorder.confidence()
        return out


# ---------------------------------------------------------------------------
# 5. Branch labels from global fixed points. For every SCC the global fixed points are grouped by
#    the state of the SCC's parent genes (the context); the distinct SCC states within a context
#    are the fixed points of that branch, with the spectral properties of its own block under the
#    forcing of the ground-truth parent states.
# ---------------------------------------------------------------------------
@dataclass
class Branch:
    scc_id: int
    parent_states: Dict[int, np.ndarray]   # parent scc_id -> ground-truth parent state (parent-local genes)
    parent_branch: Dict[int, int]          # parent scc_id -> index of the parent's branch
    u: np.ndarray                          # [n_scc] float32 forcing of the parent states
    k: int
    fps: np.ndarray                        # [k, n_scc] float64
    stab: np.ndarray                       # [k] int64
    charpoly: np.ndarray                   # [k, n_scc] float32
    hopf: np.ndarray                       # [k] float32
    zeroeig: np.ndarray                    # [k] float32
    resid: np.ndarray                      # [k] float32, relative block-ODE residual
    bsum: int                              # Brouwer index sum of the block
    consistent: bool                       # bsum == 1 and every point hyperbolic


@dataclass
class CaseLabels:
    branches: List[Branch]                 # topological order, parents before children
    valid: bool
    reason: str


def _cluster_labels(points, tol):
    """Cluster index of every row of points [m, d]: a row joins the nearest representative within
    tol in every coordinate, else starts a cluster."""
    labels = np.empty(points.shape[0], dtype=np.int64)
    reps = np.empty((0, points.shape[1]))
    for i in range(points.shape[0]):
        if reps.shape[0] > 0:
            d = np.abs(reps - points[i]).max(axis=1)
            j = int(d.argmin())
            if d[j] < tol:
                labels[i] = j
                continue
        labels[i] = reps.shape[0]
        reps = np.vstack([reps, points[i][None]])
    return labels


def block_properties(scc, u, fps):
    par = {"P": (scc.P.astype(np.float64) * u.astype(np.float64))[None], "K": scc.K.astype(np.float64)[None],
           "adj": scc.adj_intra.astype(np.float64)[None], "T": scc.T.astype(np.float64)[None],
           "nh": scc.nh.astype(np.float64)[None], "F": scc.F.astype(np.float64)[None]}
    pr = root_properties([np.ascontiguousarray(fps, dtype=np.float64)], prepare_params(par, EPS_BOX, torch.device("cpu")))
    return {"stab": pr["stab"].astype(np.int64), "charpoly": np.nan_to_num(pr["charpoly"]).astype(np.float32),
            "hopf": np.nan_to_num(pr["hopf"]).astype(np.float32), "zeroeig": pr["zeroeig"].astype(np.float32),
            "resid": pr["resid"].astype(np.float32), "bsum": int(pr["bsum"][0]), "cons": bool(pr["cons"][0])}


def extract_case_labels(case, dag, log_tol, max_k, resid_tol=1e-5):
    """Per-branch labels of one case (adj, T, nh, F, fp_state [m, N], optional n_cert). Valid when the
    solve is certified, the labels satisfy the block ODE, every branch count is odd and <= max_k,
    every block is Brouwer-consistent and the ground truth has no duplicate rows."""
    if case.get("n_cert") is not None and not case["n_cert"]:
        return CaseLabels([], False, "ground-truth solve not Brouwer-certified")
    X = np.asarray(case["fp_state"], dtype=np.float64)
    m = X.shape[0]
    if m == 0:
        return CaseLabels([], False, "no ground-truth fixed points")
    LX = np.log(np.maximum(X, 1e-300))
    branches: List[Branch] = []
    branch_of: Dict[int, np.ndarray] = {}
    for scc in dag.sccs:
        par_genes = sorted(g for pid in scc.parents for g in dag.sccs[pid].genes)
        ctx = _cluster_labels(LX[:, par_genes], log_tol) if par_genes else np.zeros(m, dtype=np.int64)
        owner = np.full(m, -1, dtype=np.int64)
        for c in range(int(ctx.max()) + 1):
            members = np.nonzero(ctx == c)[0]
            own = _cluster_labels(LX[members][:, scc.genes], log_tol)
            reps = [int(members[np.argmax(own == j)]) for j in range(int(own.max()) + 1)]
            fps = X[reps][:, scc.genes]
            i0 = int(members[0])
            parent_states = {pid: X[i0, dag.sccs[pid].genes].copy() for pid in scc.parents}
            u = np.ones(scc.n, dtype=np.float32)
            for pid, x in parent_states.items():
                u = u * compute_forcing(dag, pid, scc.scc_id, x, case["T"], case["nh"], case["F"])
            bp = block_properties(scc, u, fps)
            owner[members] = len(branches)
            branches.append(Branch(scc_id=scc.scc_id, parent_states=parent_states,
                                   parent_branch={pid: int(branch_of[pid][i0]) for pid in scc.parents},
                                   u=u, k=len(reps), fps=fps, stab=bp["stab"], charpoly=bp["charpoly"],
                                   hopf=bp["hopf"], zeroeig=bp["zeroeig"], resid=bp["resid"],
                                   bsum=bp["bsum"], consistent=bp["cons"]))
        branch_of[scc.scc_id] = owner
    if int(_cluster_labels(LX, log_tol).max()) + 1 != m:
        return CaseLabels(branches, False, "duplicate ground-truth rows")
    for b in branches:
        if b.resid.size and float(b.resid.max()) > resid_tol:
            return CaseLabels(branches, False, "labels violate the block ODE")
        if b.k % 2 == 0:
            return CaseLabels(branches, False, "even branch count")
        if b.k > max_k:
            return CaseLabels(branches, False, "branch count above max_k")
        if not b.consistent:
            return CaseLabels(branches, False, "block not Brouwer-consistent")
    return CaseLabels(branches, True, "")
