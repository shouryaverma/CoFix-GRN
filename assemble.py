"""Composition pipeline for GRNs of any size.

decompose_grn splits a GRN into SCCs ordered along the condensation DAG; walk_dag calls the root
network on root SCCs and the forced network on every forced SCC once per consistent choice of
parent fixed points; assemble_global_fps enumerates the consistent paths (the Jacobian is block
lower-triangular, so global stability combines the per-SCC classes). Ensembles merge their members
per SCC call; a Pipeline is an ensemble, one member being a single model. solve_dag runs the
numerical solver along the same DAG. extract_case_labels goes the other way: from the global fixed
points of a GRN to the labels of every branch (one SCC under one parent context).
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from data import EPS_BOX
from model import FORCED_TOL, decode_position, decode_slots, load_forced_net, load_root_net, newton_refine
from solver import prepare_params, root_properties, solve_draws
from topology import feedback_loops, loop_class

STAB_STABLE_NODE, STAB_STABLE_SPIRAL, STAB_UNSTABLE_NODE, STAB_UNSTABLE_SPIRAL = 0, 1, 2, 3
STAB_SADDLE, STAB_NONHYP, STAB_UNKNOWN = 4, 5, 6
STABLE_CLASSES = {STAB_STABLE_NODE, STAB_STABLE_SPIRAL}
DEDUP_TOL = 0.01     # decades: refined slots this close in every gene are one fixed point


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
        nodes.append(SccNode(scc_id=sid, genes=g, n=n, adj_intra=adj_intra,
                             P=P[g].astype(np.float32), K=K[g].astype(np.float32), T=T_i, nh=nh_i, F=F_i,
                             parents=[s for s in range(n_sccs) if cond[s, sid]],
                             children=[s for s in range(n_sccs) if cond[sid, s]]))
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


def scc_batch(scc, u, device):
    """One-sample batch of an SCC under forcing u: the network sees P * u and its invariant box."""
    def t(a):
        return torch.as_tensor(np.asarray(a, dtype=np.float32), dtype=torch.float32, device=device).unsqueeze(0)

    n = scc.n
    P = scc.P * u[:n]
    gain = np.where(scc.adj_intra != 0, np.maximum(scc.F, 1.0), 1.0).prod(axis=0)
    xmax = np.maximum(1.05 * P / np.maximum(scc.K, 1e-6) * gain, 1e-6)
    tc, has_pos = thomas_class(scc.adj_intra)
    return {
        "n": torch.tensor([n], dtype=torch.long, device=device),
        "P": t(P), "K": t(scc.K), "xmax": t(xmax), "u": t(u[:n]),
        "adj": t(scc.adj_intra), "T": t(scc.T), "nh": t(scc.nh), "F": t(scc.F),
        "tc": torch.tensor([tc], dtype=torch.long, device=device),
        "has_pos_fb": torch.tensor([has_pos], dtype=torch.bool, device=device),
        "node_mask": torch.ones(1, n, dtype=torch.bool, device=device),
    }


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


def infer_scc(scc, u, root, forced, device, refine_steps):
    """(x [n], stability class, existence probability) of every predicted fixed point: exactly the
    count head's k slots, filled in existence order with refined points distinct within DEDUP_TOL
    (a duplicate is kept only when fewer than k are distinct)."""
    batch = scc_batch(scc, u, device)
    with torch.no_grad():
        out = root(batch) if np.all(np.abs(u - 1.0) < FORCED_TOL) else forced(batch)
    n = scc.n
    P, Kd, xmax = batch["P"].double(), batch["K"].double(), batch["xmax"].double()
    T, nh, F = batch["T"].double(), batch["nh"].double(), batch["F"].double()
    k_head = int(decode_slots(out)[0].sum().item())
    x = decode_position(out["pos"].double(), xmax.unsqueeze(1))
    # float64 Newton: genes sit decades below their bound, float32 Jacobians are too ill-conditioned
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


def run_inference(dag, T, nh, F, root, forced, device, refine_steps):
    return walk_dag(dag, T, nh, F, lambda scc, u: infer_scc(scc, u, root, forced, device, refine_steps))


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
    """Count confidences of the calls since the last reset, kept on the device until read."""

    def __init__(self):
        self.values = []

    def reset(self):
        self.values = []

    def confidence(self):
        return float(np.prod([float(v.item()) for v in self.values])) if self.values else float("nan")


def odd_confidence(count_logit):
    """Probability of the decoded (odd) count of a one-sample count_logit [1, C], a 0-d tensor."""
    p = torch.softmax(count_logit.float(), dim=-1)[0]
    odd = p[torch.arange(p.shape[0], device=p.device) % 2 == 1]
    return odd.max() / odd.sum().clamp_min(1e-30)


def mean_log_prob(logits):
    lp = torch.stack([torch.log_softmax(l.float(), dim=-1) for l in logits])
    return torch.logsumexp(lp, dim=0) - float(np.log(len(logits)))


def match_to_anchor(anchor, other, node_mask):
    """For every slot of anchor, the matched slot of other, [K]."""
    nm = node_mask[0].float()
    pa, po = anchor["pos"][0].float(), other["pos"][0].float()
    d_pos = ((pa[:, None, :] - po[None, :, :]).abs() * nm).sum(-1) / nm.sum().clamp_min(1.0)
    ea = torch.sigmoid(anchor["exist_logit"][0].float())
    eo = torch.sigmoid(other["exist_logit"][0].float())
    rows, cols = linear_sum_assignment((d_pos + (ea[:, None] - eo[None, :]).abs()).cpu().numpy())
    idx = np.empty(rows.shape[0], dtype=np.int64)
    idx[rows] = cols
    return torch.as_tensor(idx, device=pa.device)


def merge_outputs(outs, node_mask):
    """Merged output of M members for one SCC; the member's own output when M = 1."""
    if len(outs) == 1:
        return outs[0]
    anchor = outs[0]
    K = anchor["exist_logit"].shape[1]
    perms = [torch.arange(K, device=anchor["exist_logit"].device)]
    perms += [match_to_anchor(anchor, o, node_mask) for o in outs[1:]]
    return {
        "count_logit": mean_log_prob([o["count_logit"] for o in outs]),
        "exist_logit": torch.stack([o["exist_logit"][:, p].float() for o, p in zip(outs, perms)]).mean(0),
        "pos": torch.stack([o["pos"][:, p].float() for o, p in zip(outs, perms)]).mean(0),
        "stab_logit": mean_log_prob([o["stab_logit"][:, p] for o, p in zip(outs, perms)]),
    }


class Ensemble(nn.Module):
    """Root or forced members called on one SCC; records the count confidence of every call."""

    def __init__(self, members, recorder):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.recorder = recorder

    def forward(self, batch):
        if batch["node_mask"].shape[0] != 1:
            raise ValueError("an ensemble merges one SCC at a time")
        out = merge_outputs([m(batch) for m in self.members], batch["node_mask"])
        self.recorder.values.append(odd_confidence(out["count_logit"]))
        return out


def load_ensemble(root_ckpts, forced_ckpts, device):
    """(root ensemble, forced ensemble, recorder); forced member i runs on root member i."""
    if len(root_ckpts) != len(forced_ckpts) or not root_ckpts:
        raise ValueError("give as many forced checkpoints as root checkpoints")
    recorder = CountRecorder()
    roots = [load_root_net(p, device) for p in root_ckpts]
    forced = [load_forced_net(q, r, device) for q, r in zip(forced_ckpts, roots)]
    return Ensemble(roots, recorder).eval(), Ensemble(forced, recorder).eval(), recorder


class Pipeline:
    """Root and forced ensembles with refine_steps Newton steps per SCC (0: pure ML)."""

    def __init__(self, root_ckpts, forced_ckpts, device, refine_steps):
        self.root, self.forced, self.recorder = load_ensemble(root_ckpts, forced_ckpts, device)
        self.device = device
        self.refine_steps = refine_steps

    def predict(self, adj, P, K, T, nh, F, confidence=True):
        """assemble_global_fps of the GRN plus the DAG, the branches, the number of network calls
        and (unless confidence=False, which saves one device sync per call) the confidence."""
        self.recorder.reset()
        with torch.no_grad():
            dag = decompose_grn(adj, P, K, T, nh, F)
            branches = run_inference(dag, T, nh, F, self.root, self.forced, self.device, self.refine_steps)
            out = assemble_global_fps(dag, branches)
        out.update(dag=dag, branches=branches, n_calls=len(self.recorder.values))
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
