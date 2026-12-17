"""Signed strongly connected digraphs for Corpus A.

A gene regulation graph has an edge i -> j with sign +1 (activation) or -1 (repression); self-loops
are allowed, multi-edges are not. Every SCC of a GRN is strongly connected, so only strongly
connected graphs are generated: exhaustively for n <= 3, by ear decomposition for n >= 4.

Thomas class (tc): 1 negative loops only, 2 positive loops only, 3 both. A strongly connected graph
on two or more genes has a loop, so there is no class 0.
Density tier (dt): mean in-degree m / n, 1 sparse (<= 1.5), 2 medium (<= 3.5), 3 dense (above 3.5,
capped at 5.0).
Edge order: row-major (source, target), the order of boolean masking of a dense [source, target]
array; the generator, the cache and the datasets rely on it.
"""
import hashlib

import numpy as np

N_MIN, N_MAX = 2, 10
TC_NEG, TC_POS, TC_BOTH = 1, 2, 3
CLASS_FRACS = {TC_NEG: 0.15, TC_POS: 0.25, TC_BOTH: 0.60}
DENSITY_FRACS = {1: 0.40, 2: 0.35, 3: 0.25}
P_SELF_LOOP = 0.25            # chance that an extra edge is a self-loop
P_REPRESSION = 0.40           # chance that an unconstrained edge is repressive
SPLIT_FRACS = (0.70, 0.15, 0.15)
DFS_STEP_CAP = 200000         # candidates whose loop search exceeds this are discarded


# ---------------------------------------------------------------------------
# 1. Predicates
# ---------------------------------------------------------------------------
class _Done(Exception):
    pass


class _Cap(Exception):
    pass


def strongly_connected(adj):
    """adj: [M, n, n] bool. Reachability by repeated squaring of (A or I)."""
    n = adj.shape[-1]
    reach = (adj | np.eye(n, dtype=bool)).astype(np.float32)
    for _ in range(int(np.ceil(np.log2(max(n, 2)))) + 1):
        reach = (np.matmul(reach, reach) > 0).astype(np.float32)
    return reach.reshape(reach.shape[0], -1).min(axis=1) > 0


def feedback_loops(sign, step_cap=DFS_STEP_CAP):
    """(has a positive simple cycle, has a negative simple cycle), or None past the step cap.

    Depth-first enumeration of elementary cycles, each rooted at its smallest node, stopping once
    both kinds are found. Closed walks are not used: two negative cycles joined at a node form a
    positive walk but not a positive feedback loop."""
    n = sign.shape[0]
    out = [[(j, int(sign[i, j])) for j in range(n) if sign[i, j] != 0] for i in range(n)]
    found = [False, False]
    steps = [0]
    on_path = [False] * n

    def dfs(start, u, s):
        for v, e in out[u]:
            steps[0] += 1
            if steps[0] > step_cap:
                raise _Cap
            ns = s * e
            if v == start:
                found[0 if ns > 0 else 1] = True
                if found[0] and found[1]:
                    raise _Done
            elif v > start and not on_path[v]:
                on_path[v] = True
                dfs(start, v, ns)
                on_path[v] = False

    try:
        for start in range(n):
            on_path[start] = True
            dfs(start, start, 1)
            on_path[start] = False
    except _Done:
        pass
    except _Cap:
        return None
    return found[0], found[1]


def loop_class(has_pos, has_neg):
    if has_pos and has_neg:
        return TC_BOTH
    return TC_POS if has_pos else TC_NEG


def canonical_key(sign):
    """Isomorphism-invariant 64-bit key (Weisfeiler-Lehman refinement). Isomorphic graphs share a
    key, so splitting by key never leaks a graph across splits; the rare non-isomorphic graphs that
    refinement cannot separate also share one, and all but one of them are dropped."""
    n = sign.shape[0]
    ins = [[(j, int(sign[j, i])) for j in range(n) if j != i and sign[j, i] != 0] for i in range(n)]
    outs = [[(j, int(sign[i, j])) for j in range(n) if j != i and sign[i, j] != 0] for i in range(n)]
    colors = [(int(sign[i, i]), len(ins[i]), len(outs[i]),
               sum(e > 0 for _, e in ins[i]), sum(e > 0 for _, e in outs[i])) for i in range(n)]
    for _ in range(n):
        colors = [hash((colors[i],
                        tuple(sorted((colors[j], e) for j, e in ins[i])),
                        tuple(sorted((colors[j], e) for j, e in outs[i]))))
                  for i in range(n)]
    digest = hashlib.blake2b(repr((n, sorted(colors))).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def tier_of(m, n):
    d = m / n
    return 1 if d <= 1.5 else (2 if d <= 3.5 else 3)


def edge_range(n, tier):
    """Edge counts m of a density tier, bounded by n * n slots and mean in-degree 5."""
    lo, hi = {1: (n, int(1.5 * n)),
              2: (int(1.5 * n) + 1, int(3.5 * n)),
              3: (int(3.5 * n) + 1, min(n * n, int(5.0 * n)))}[tier]
    return lo, min(hi, n * n)


def make_graph(sign, loops, key):
    n = sign.shape[0]
    m = int(np.count_nonzero(sign))
    return {"n": n, "sign": sign, "tc": loop_class(*loops), "dt": tier_of(m, n),
            "pos": bool(loops[0]), "neg": bool(loops[1]), "key": key, "split": 0}


# ---------------------------------------------------------------------------
# 2. Construction
# ---------------------------------------------------------------------------
def enumerate_exhaustive(n, seen):
    """Every strongly connected signed digraph on n <= 3 genes, one per isomorphism class."""
    slots = n * n
    codes = np.arange(3 ** slots, dtype=np.int64)
    digits = (codes[:, None] // (3 ** np.arange(slots, dtype=np.int64))[None, :]) % 3
    sign = np.where(digits == 1, 1, np.where(digits == 2, -1, 0)).astype(np.int8).reshape(-1, n, n)
    sign = sign[strongly_connected(sign != 0)]
    out = []
    for s in sign:
        key = canonical_key(s)
        if key in seen:
            continue
        seen.add(key)
        loops = feedback_loops(s)
        if loops is None:
            continue
        out.append(make_graph(s, loops, key))
    return out


def random_sc_edges(n, m, p_self, rng):
    """A strongly connected digraph with n nodes and exactly m distinct edges, by ear decomposition
    (which reaches every strongly connected digraph): the first ear is a cycle through node 0, every
    later ear a path between existing nodes through new ones, the remaining edges chords. Returns
    (source, target) pairs after a random relabelling, or None if no chord fits."""
    n_ears = m - (n - 1)
    if n_ears < 1:
        return None
    c = int(rng.integers(1, min(n_ears, n - 1) + 1))
    cuts = np.sort(rng.choice(np.arange(1, n - 1), size=c - 1, replace=False)) if c > 1 else []
    sizes = np.diff(np.concatenate([[0], cuts, [n - 1]])).astype(int)
    edges, used = set(), 1
    for k in sizes:
        u = int(rng.integers(0, used))
        v = u if used == 1 else int(rng.integers(0, used))
        path = [u] + list(range(used, used + int(k))) + [v]
        edges.update(zip(path[:-1], path[1:]))
        used += int(k)
    for _ in range(n_ears - c):
        for _attempt in range(60):
            u, v = int(rng.integers(0, n)), int(rng.integers(0, n))
            if u == v and rng.random() >= p_self:
                continue
            if (u, v) not in edges:
                edges.add((u, v))
                break
        else:
            return None
    perm = rng.permutation(n)
    return [(int(perm[a]), int(perm[b])) for a, b in edges]


def signed_matrix(n, edges, balanced, p_rep, rng):
    """Dense sign matrix [source, target]. balanced: hidden gene signs s_i and edge signs s_i * s_j,
    so every cycle is positive; otherwise independent signs."""
    sign = np.zeros((n, n), dtype=np.int8)
    if balanced:
        node = rng.choice(np.array([-1, 1], dtype=np.int8), size=n)
        for a, b in edges:
            sign[a, b] = node[a] * node[b]
    else:
        neg = rng.random(len(edges)) < p_rep
        for (a, b), r in zip(edges, neg):
            sign[a, b] = -1 if r else 1
    return sign


def sample_cell(n, tier, tc, want, seen, rng, attempts):
    """Up to `want` new graphs of one (density tier, Thomas class) cell."""
    lo, hi = edge_range(n, tier)
    out = []
    if lo > hi or want <= 0:
        return out
    for _ in range(attempts * want):
        if len(out) >= want:
            break
        edges = random_sc_edges(n, int(rng.integers(lo, hi + 1)), P_SELF_LOOP, rng)
        if edges is None:
            continue
        sign = signed_matrix(n, edges, tc == TC_POS, P_REPRESSION, rng)
        assert strongly_connected((sign != 0)[None])[0], "ear construction must be strongly connected"
        loops = (True, False) if tc == TC_POS else feedback_loops(sign)
        if loops is None or loop_class(*loops) != tc:
            continue
        key = canonical_key(sign)
        if key in seen:
            continue
        seen.add(key)
        out.append(make_graph(sign, loops, key))
    return out


# ---------------------------------------------------------------------------
# 3. Stratified selection and splits
# ---------------------------------------------------------------------------
def sample_graphs(n, quota, seen, rng):
    """Quota split over (Thomas class x density tier) cells; shortfalls, mostly in the rare
    negative-only cells, are filled with graphs of both loop kinds."""
    out = []
    for tc, cf in CLASS_FRACS.items():
        for tier, df in DENSITY_FRACS.items():
            want = int(round(quota * cf * df))
            out += sample_cell(n, tier, tc, want, seen, rng, attempts=300 if tc == TC_NEG else 80)
    deficit = quota - len(out)
    if deficit > 0:
        tiers = rng.choice(list(DENSITY_FRACS), size=deficit, p=list(DENSITY_FRACS.values()))
        for tier in tiers:
            out += sample_cell(n, int(tier), TC_BOTH, 1, seen, rng, attempts=200)
    return out


def assign_splits(graphs, rng):
    """Split by graph within each n: 1 train, 2 validation, 3 test."""
    by_n = {}
    for i, g in enumerate(graphs):
        by_n.setdefault(g["n"], []).append(i)
    for idx in by_n.values():
        idx = [int(i) for i in rng.permutation(idx)]
        n_va = int(round(SPLIT_FRACS[1] * len(idx)))
        n_tr = int(round(SPLIT_FRACS[0] * len(idx)))
        if len(idx) >= 3:
            n_va = max(n_va, 1)
            n_tr = min(n_tr, len(idx) - n_va - 1)
        for j, i in enumerate(idx):
            graphs[i]["split"] = 1 if j < n_tr else (2 if j < n_tr + n_va else 3)


def build_graphs(topos_per_n, seed, n_max=N_MAX):
    """n = 2, 3 enumerated exhaustively; topos_per_n holds the quota for n = 4 .. n_max."""
    rng = np.random.default_rng(seed)
    graphs = []
    for n in range(N_MIN, min(n_max, N_MAX) + 1):
        seen = set()
        found = enumerate_exhaustive(n, seen) if n <= 3 else sample_graphs(n, topos_per_n[n - 4], seen, rng)
        graphs.extend(found)
        print(f"  n={n:2d}: {len(found):6d} graphs", flush=True)
    assign_splits(graphs, rng)
    return graphs


def report_graphs(graphs):
    print(f"graphs: {len(graphs)}")
    print("per n:  graphs |  neg-only  pos-only  both |  sparse  medium  dense | train/val/test")
    for n in range(N_MIN, N_MAX + 1):
        sub = [g for g in graphs if g["n"] == n]
        if not sub:
            continue
        tc = [sum(g["tc"] == c for g in sub) for c in (TC_NEG, TC_POS, TC_BOTH)]
        dt = [sum(g["dt"] == c for g in sub) for c in (1, 2, 3)]
        sp = [sum(g["split"] == c for g in sub) for c in (1, 2, 3)]
        print(f"  n={n:2d}: {len(sub):6d} | {tc[0]:8d} {tc[1]:8d} {tc[2]:5d} | "
              f"{dt[0]:6d} {dt[1]:7d} {dt[2]:6d} | {sp[0]}/{sp[1]}/{sp[2]}")


# ---------------------------------------------------------------------------
# 4. Storage and validation
# ---------------------------------------------------------------------------
def save_topologies(graphs, path):
    ptr = [0]
    src, tgt, sgn = [], [], []
    for g in graphs:
        a, b = np.nonzero(g["sign"])                    # row-major (source, target) order
        src.append(a)
        tgt.append(b)
        sgn.append(g["sign"][a, b])
        ptr.append(ptr[-1] + a.size)
    np.savez(path,
             t_n=np.array([g["n"] for g in graphs], dtype=np.uint8),
             t_edge_ptr=np.array(ptr, dtype=np.int64),
             t_src=np.concatenate(src).astype(np.uint8),
             t_tgt=np.concatenate(tgt).astype(np.uint8),
             t_sgn=np.concatenate(sgn).astype(np.int8),
             t_tc=np.array([g["tc"] for g in graphs], dtype=np.int8),
             t_dt=np.array([g["dt"] for g in graphs], dtype=np.uint8),
             t_pos=np.array([g["pos"] for g in graphs], dtype=bool),
             t_neg=np.array([g["neg"] for g in graphs], dtype=bool),
             t_split=np.array([g["split"] for g in graphs], dtype=np.uint8),
             t_key=np.array([g["key"] for g in graphs], dtype=np.uint64))


def load_topologies(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def dense_adjacency(topo, graph_ids, n):
    """Signed adjacency [len(graph_ids), n, n] int8, indexed [source, target]."""
    adj = np.zeros((len(graph_ids), n, n), dtype=np.int8)
    ptr = topo["t_edge_ptr"]
    for i, g in enumerate(graph_ids):
        lo, hi = int(ptr[g]), int(ptr[g + 1])
        adj[i, topo["t_src"][lo:hi].astype(np.int64), topo["t_tgt"][lo:hi].astype(np.int64)] = topo["t_sgn"][lo:hi]
    return adj


def _balanced(sign):
    """True if gene signs exist with sign[i, j] = s_i * s_j on every edge (two-colouring)."""
    n = sign.shape[0]
    color = [0] * n
    for root in range(n):
        if color[root]:
            continue
        color[root] = 1
        stack = [root]
        while stack:
            u = stack.pop()
            for v in range(n):
                e = int(sign[u, v]) if sign[u, v] != 0 else int(sign[v, u])
                if e == 0 or v == u:
                    continue
                want = color[u] * e
                if color[v] == 0:
                    color[v] = want
                    stack.append(v)
                elif color[v] != want:
                    return False
    return True


def validate_graphs(graphs):
    """Re-checks strong connectivity, loop flags (sampled positive-only graphs: balance, which proves
    that no cycle is negative), unique keys within each n, tiers and splits; raises on the first
    violation."""
    for n in range(N_MIN, N_MAX + 1):
        sub = [g for g in graphs if g["n"] == n]
        if not sub:
            continue
        if not strongly_connected(np.stack([g["sign"] for g in sub]) != 0).all():
            raise RuntimeError(f"n={n}: a graph is not strongly connected")
        keys = [g["key"] for g in sub]
        if len(set(keys)) != len(keys):
            raise RuntimeError(f"n={n}: duplicate canonical keys")
        for g in sub:
            if g["tc"] == TC_POS and n >= 4:
                if not _balanced(g["sign"]) or not g["pos"] or g["neg"]:
                    raise RuntimeError(f"n={n}: positive-only graph is not balanced")
            else:
                loops = feedback_loops(g["sign"])
                if loops is None or (g["pos"], g["neg"]) != loops or g["tc"] != loop_class(*loops):
                    raise RuntimeError(f"n={n}: stored loop flags disagree with the sign matrix")
            if g["dt"] != tier_of(int(np.count_nonzero(g["sign"])), n):
                raise RuntimeError(f"n={n}: density tier disagrees with the edge count")
            if g["split"] not in (1, 2, 3):
                raise RuntimeError(f"n={n}: split not assigned")


def build_and_save(topos_per_n, seed, path, n_max=N_MAX):
    print("building topologies", flush=True)
    graphs = build_graphs(topos_per_n, seed, n_max=n_max)
    validate_graphs(graphs)
    report_graphs(graphs)
    save_topologies(graphs, path)
    print(f"wrote {path}", flush=True)
