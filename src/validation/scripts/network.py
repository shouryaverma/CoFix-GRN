"""Published models of the validation networks: rules, conditions, reduced networks, SCC structure,
Boolean fixed points, the linear-threshold form of every rule, and checks of the transcribed rules
against the published attractors and stimulus protocols.

    python validation/scripts/network.py structure
    python validation/scripts/network.py check --states 100000
    python validation/scripts/network.py protocols

structure  every condition: genes, SCC chain, depth, rules without a threshold form in the training
           ranges, Boolean fixed points, whether the networks can take it
check      Boolean fixed points (mpbn) and SQUAD basins against the published attractor tables
protocols  stimulus protocols of Mendoza and Mendez 2015, Figs. A.2 and A.3

validate.py builds on gnn_networks and threshold_network. Output: logs/validation/.
"""
import argparse
import ast
import csv
import functools
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

HERE = Path(__file__).resolve().parent
VALIDATION = HERE.parent
ROOT = VALIDATION.parent.parent
MODELS = VALIDATION / "models"
TABLES = VALIDATION / "published_tables"
LOGS = ROOT / "logs" / "validation"

SCC_MAX = 10                  # data.N_MAX, the networks' gene limit per SCC
ENUM_MAX = 24                 # genes whose 2^n states are enumerated
CHUNK = 1 << 18
V_MIN, V_MAX = np.log(2.0), np.log(100.0)      # |ln F| range of the training prior
SURROGATE_MARGIN = 0.1
SQUAD_H, SQUAD_GAMMA = 50.0, 1.0


# ---------------------------------------------------------------------------
# 1. Published models and conditions
# ---------------------------------------------------------------------------
MODEL_FILES = {"tlym2013": "tlym2013_rules.R", "lymph2015": "lymph2015_rules.R",
               "lymph2025": "lymph2025_model.jl"}
TABLE_FILES = {"tlym2013": "tlym2013_Table1.json", "lymph2015": "lymph2015_TableA3.json"}

# Krumsiek et al. 2011, PLoS ONE 6:e22649, Table 1 (min = AND, max = OR, 1-x = NOT)
KRUMSIEK = {
    "Gata2": "min(Gata2, 1-min(Gata1, Fog1), 1-Pu1)",
    "Gata1": "min(max(Gata1, Gata2, Fli1), 1-Pu1)",
    "Fog1": "Gata1",
    "EKLF": "min(Gata1, 1-Fli1)",
    "Fli1": "min(Gata1, 1-EKLF)",
    "SCL": "min(Gata1, 1-Pu1)",
    "Cebpa": "min(Cebpa, 1-min(Gata1, Fog1, SCL))",
    "Pu1": "min(max(Cebpa, Pu1), 1-max(Gata1, Gata2))",
    "cJun": "min(Pu1, 1-Gfi1)",
    "EgrNab": "min(Pu1, cJun, 1-Gfi1)",
    "Gfi1": "min(Cebpa, 1-EgrNab)",
}

# Negative circuit without outputs and without a Boolean fixed point (SQUAD value 1/2).
LOOP = {"lymph2015": ("Gfi1", "Ikaros", "PU1"), "lymph2025": ("Gfi1", "Ikaros", "PU1")}

SECRETED = {"lymph2015": ("IFNg", "IL4", "IL6", "IL10", "TGFb", "TNFa"),
            "lymph2025": ("IFNg", "IL4", "IL6", "IL10", "TGFb", "TNFa"),
            "tlym2013": ("IFNg", "IL4", "IL6", "IL10", "TGFB")}


def clamp_cytokines(model, **on):
    """Secreted cytokines held at 0 (antibody neutralisation) except those given in `on`."""
    clamp = {c: 0 for c in SECRETED[model]}
    clamp.update(on)
    return clamp


CONDITIONS = {
    "krumsiek2011": {"published (no inputs)": {}},
    "tlym2013": {
        "published wild type": {},
        "N0: neutralized": clamp_cytokines("tlym2013"),
        "N-TCR: neutralized + TCR": clamp_cytokines("tlym2013", TCR=1),
        "N-Th1: IFNg = 1": clamp_cytokines("tlym2013", IFNg=1),
        "N-Th2: IL4 = 1": clamp_cytokines("tlym2013", IL4=1),
        "N-Th17: TGFb = IL6 = 1": clamp_cytokines("tlym2013", TGFB=1, IL6=1),
        "N-Treg: TGFb = 1": clamp_cytokines("tlym2013", TGFB=1),
        "N-IL27: IL27 = 1": clamp_cytokines("tlym2013", IL27=1),
    },
    "lymph2015": {
        "published wild type": {},
        "published Flt3L = 1": {"Flt3L": 1},
        "N0: neutralized": clamp_cytokines("lymph2015"),
        "N-BM: Flt3L = 1": clamp_cytokines("lymph2015", Flt3L=1),
        "N-proB: Flt3L = IL7 = 1": clamp_cytokines("lymph2015", Flt3L=1, IL7=1),
        "N-thy: Dll1 = 1": clamp_cytokines("lymph2015", Dll1=1),
        "N-TCR: TCR = 1": clamp_cytokines("lymph2015", TCR=1),
        "N-Th1: IFNg = 1": clamp_cytokines("lymph2015", IFNg=1),
        "N-Th2: IL4 = 1": clamp_cytokines("lymph2015", IL4=1),
        "N-Th17: TGFb = IL6 = 1": clamp_cytokines("lymph2015", TGFb=1, IL6=1),
        "N-Treg: TGFb = 1": clamp_cytokines("lymph2015", TGFb=1),
        "N-IL27: IL27 = 1": clamp_cytokines("lymph2015", IL27=1),
        "N-BCR: BCR = 1": clamp_cytokines("lymph2015", BCR=1),
    },
    "lymph2025": {
        "published wild type": {},
        "N0: neutralized": clamp_cytokines("lymph2025"),
        "N-BM: Flt3L = 1": clamp_cytokines("lymph2025", Flt3L=1),
        "N-thy: Dll1 = 1": clamp_cytokines("lymph2025", Dll1=1),
        "N-TCR: TCR = 1": clamp_cytokines("lymph2025", TCR=1),
        "N-NK: IL15 = 1": clamp_cytokines("lymph2025", IL15=1),
    },
}

# Table columns published under a clamped condition; every other column is wild type.
TABLE_CONDITIONS = {"lymph2015": {"CLP": "published Flt3L = 1", "pro-B": "N-proB: Flt3L = IL7 = 1"}}

PUBLISHED_BASINS = {
    "tlym2013": {"DN": 0.016, "DP": 0.080, "CD4n": 1.124, "Th1": 18.588, "Th2": 16.463, "Th17": 56.683,
                 "Treg": 4.414, "CD8n": 0.150, "CTL": 2.482},
    "lymph2015": {"Th17": 58.931, "Th1": 23.915, "Th2": 7.914, "Treg": 4.120, "CD4n": 2.455, "CTL": 2.257,
                  "CD8n": 0.219, "B naive": 0.115, "DP": 0.056, "PC": 0.018},
}

# Mendoza and Mendez 2015, Figs. A.2 and A.3: (duration, clamp) from the CLP state.
PROTOCOLS = {
    "A2: CLP to plasma cell": [(10, {"Flt3L": 1}), (5, {"Flt3L": 1, "IL7": 1}), (15, {"Flt3L": 1}), (15, {}),
                               (5, {"BCR": 1}), (20, {})],
    "A3: CLP to CTL": [(10, {"Flt3L": 1}), (5, {"Dll1": 1}), (15, {}), (2.5, {"IL7": 1, "TCR": 0.5}),
                       (2.5, {"IL7": 1}), (15, {}), (5, {"IL27": 1}), (20, {})],
}


def load_rules(model):
    """{node: expression in min, max, 1-x}; an input has the expression 0."""
    if model == "krumsiek2011":
        return dict(KRUMSIEK)
    text = (MODELS / MODEL_FILES[model]).read_text()
    if MODEL_FILES[model].endswith(".jl"):
        lines = re.findall(r"du\[(\d+)\]\s*=\s*squad\(u\[\d+\],(.*)\)\s*#\s*(\S+)", text)
        name = {int(i): n for i, _, n in lines}
        rules = {n: re.sub(r"u\[(\d+)\]", lambda m: name[int(m.group(1))], e).strip() for _, e, n in lines}
    else:
        rules = {m.group(1): m.group(2).strip() for m in re.finditer(r"w_(\w+)\s*=\s*(.+)", text)}
    if not rules:
        raise ValueError(f"no rules found in {MODEL_FILES[model]}")
    return rules


# ---------------------------------------------------------------------------
# 2. Rule evaluation and reduced networks
# ---------------------------------------------------------------------------
def variables(expr):
    names = {n.id for n in ast.walk(ast.parse(expr, mode="eval")) if isinstance(n, ast.Name)}
    return sorted(names - {"min", "max"})


def evaluate(code, env, lo, hi):
    """Rule value with min and max taken elementwise by lo and hi (numpy or torch)."""
    scope = {"__builtins__": {}, "min": lambda *a: functools.reduce(lo, a),
             "max": lambda *a: functools.reduce(hi, a)}
    return eval(code, scope, env)


def assignments(k):
    """[2^k, k] 0/1 matrix; bit j of the row index is variable j."""
    return (np.arange(1 << k)[:, None] >> np.arange(k)) & 1


def truth_table(expr, free, const):
    """bool [2^len(free)] value of expr with the other variables fixed by const."""
    rows = assignments(len(free)).astype(np.float64)
    env = {v: rows[:, j] for j, v in enumerate(free)}
    for v in variables(expr):
        if v in const:
            env[v] = np.full(len(rows), const[v], dtype=np.float64)
    value = evaluate(compile(expr, "<rule>", "eval"), env, np.minimum, np.maximum)
    return np.broadcast_to(value, len(rows)) >= 0.5


def dependence(table, j):
    """(activates, represses) of regulator j over a truth table."""
    rows = np.arange(table.size)
    low = rows[((rows >> j) & 1) == 0]
    f0, f1 = table[low], table[low | (1 << j)]
    return bool((f1 & ~f0).any()), bool((f0 & ~f1).any())


@dataclass
class Network:
    model: str
    condition: str
    genes: list        # names
    regulators: list   # per gene: indices of its functional regulators
    signs: list        # per gene: +1 / -1 / 0 (non-monotone), aligned with regulators
    tables: list       # per gene: bool [2^k]; bit j of the row index is regulator j

    def adjacency(self):
        """int8 [source, target]."""
        adj = np.zeros((len(self.genes), len(self.genes)), dtype=np.int8)
        for i, (regs, signs) in enumerate(zip(self.regulators, self.signs)):
            for j, s in zip(regs, signs):
                adj[j, i] = s
        return adj


def reduce_network(model, condition):
    """The nodes the condition leaves undetermined, after constant propagation, with their functional
    regulators. Inputs the condition does not set are 0; a clamped node overrides its rule."""
    rules = load_rules(model)
    const = {v: 0 for v, e in rules.items() if e == "0"}
    const.update(CONDITIONS[model][condition])
    changed = True
    while changed:
        changed = False
        for v, e in rules.items():
            if v in const:
                continue
            table = truth_table(e, [u for u in variables(e) if u not in const], const)
            if table.all() or not table.any():
                const[v] = int(table[0])
                changed = True
    genes = sorted(v for v in rules if v not in const)
    index = {v: i for i, v in enumerate(genes)}
    regulators, signs, tables = [], [], []
    for v in genes:
        free = [u for u in variables(rules[v]) if u not in const]
        table = truth_table(rules[v], free, const)
        used, kinds = [], []
        for j in range(len(free)):
            up, down = dependence(table, j)
            if up or down:
                used.append(j)
                kinds.append(0 if up and down else 1 if up else -1)
        rows = assignments(len(used)) @ (1 << np.asarray(used, dtype=np.int64))
        regulators.append([index[free[j]] for j in used])
        signs.append(kinds)
        tables.append(table[rows])
    return Network(model, condition, genes, regulators, signs, tables)


def graph(net):
    G = nx.DiGraph()
    G.add_nodes_from(range(len(net.genes)))
    G.add_edges_from((j, i) for i, regs in enumerate(net.regulators) for j in regs)
    return G


def components(net):
    """[(genes, level)] of the SCCs that contain a cycle (two or more genes, or a self-loop) in
    topological order; level = number of such SCCs on the longest chain ending there."""
    G = graph(net)
    C = nx.condensation(G)
    level, out = {}, []
    for c in nx.topological_sort(C):
        genes = sorted(C.nodes[c]["members"])
        cyclic = len(genes) > 1 or G.has_edge(genes[0], genes[0])
        level[c] = max((level[p] for p in C.predecessors(c)), default=0) + int(cyclic)
        if cyclic:
            out.append((genes, level[c]))
    return out


def depth(net):
    return max((level for _, level in components(net)), default=0)


def subnetwork(net, keep):
    """net restricted to a set of genes that is closed under regulators."""
    keep = sorted(keep)
    new = {g: i for i, g in enumerate(keep)}
    return replace(net, genes=[net.genes[g] for g in keep],
                   regulators=[[new[j] for j in net.regulators[g]] for g in keep],
                   signs=[net.signs[g] for g in keep], tables=[net.tables[g] for g in keep])


# ---------------------------------------------------------------------------
# 3. Boolean fixed points
# ---------------------------------------------------------------------------
def state_chunks(n):
    for start in range(0, 1 << n, CHUNK):
        idx = np.arange(start, min(start + CHUNK, 1 << n), dtype=np.int64)
        yield ((idx[:, None] >> np.arange(n)) & 1).astype(bool)


def table_rows(states, regs):
    row = np.zeros(len(states), dtype=np.int64)
    for j, r in enumerate(regs):
        row |= states[:, r].astype(np.int64) << j
    return row


def rule_outputs(net, states):
    """f(x) [S, N] for states x [S, N]."""
    return np.stack([net.tables[i][table_rows(states, regs)] for i, regs in enumerate(net.regulators)], axis=1)


def fixed_points(net):
    """Every state x = f(x), bool [m, N]."""
    if not net.genes:
        return np.zeros((1, 0), dtype=bool)
    found = [s[(rule_outputs(net, s) == s).all(axis=1)] for s in state_chunks(len(net.genes))]
    return np.concatenate(found)


def condition_network(model, condition):
    """(network on the genes that lie in or upstream of a cycle, dropped genes). Genes downstream of every
    cycle only read the state out and are left out. A disconnected part without any Boolean fixed point
    (the PU.1 loop) is dropped and reported."""
    net = reduce_network(model, condition)
    G = graph(net)
    cyclic = {g for genes, _ in components(net) for g in genes}
    keep = set(cyclic)
    for g in cyclic:
        keep |= nx.ancestors(G, g)
    dropped = []
    for part in list(nx.weakly_connected_components(G.subgraph(keep))):
        if len(part) <= ENUM_MAX and not len(fixed_points(subnetwork(net, part))):
            keep -= part
            dropped += sorted(net.genes[g] for g in part)
    return subnetwork(net, keep), dropped


# ---------------------------------------------------------------------------
# 4. Threshold form of a rule. A product-Hill node in the saturated limit is on when
#    sum_j s_j v_j a_j > t with v_j = |ln F_j|, so only linear-threshold rules can be represented.
# ---------------------------------------------------------------------------
def threshold_form(signs, table):
    """(v [k], t, margin) maximising margin subject to sum_j s_j v_j a_j - t >= margin where the rule is on
    and <= -margin where it is off, v_j in the training range; None if no positive margin exists."""
    if 0 in signs:
        return None
    k = len(signs)
    A = assignments(k) * np.asarray(signs, dtype=np.float64)
    y = np.where(table, 1.0, -1.0)
    A_ub = np.column_stack([-y[:, None] * A, y, np.ones(y.size)])
    res = linprog(np.r_[np.zeros(k + 1), -1.0], A_ub=A_ub, b_ub=np.zeros(y.size),
                  bounds=[(V_MIN, V_MAX)] * k + [(None, None), (None, None)], method="highs")
    if not res.success:
        raise RuntimeError(f"threshold LP failed: {res.message}")
    if res.x[-1] <= 1e-9:
        return None
    return res.x[:k].copy(), float(res.x[k]), float(res.x[-1])


def rows_without_effect(net, i):
    """Rows of rule i that no state satisfying all the other rules reaches: changing their output leaves the
    Boolean fixed-point set of the network unchanged."""
    reached = np.zeros(net.tables[i].size, dtype=bool)
    for states in state_chunks(len(net.genes)):
        ok = rule_outputs(net, states) == states
        ok[:, i] = True
        reached[table_rows(states[ok.all(axis=1)], net.regulators[i])] = True
    return ~reached


def surrogate_table(net, i):
    """The threshold rule of largest margin that keeps the fixed-point set, and among those the one with the
    fewest changed rows (two mixed-integer programs over the rows that may change)."""
    signs, table = net.signs[i], net.tables[i]
    if 0 in signs:
        raise ValueError(f"{net.genes[i]}: a non-monotone rule has no threshold surrogate")
    k, rows = len(signs), table.size
    A = assignments(k) * np.asarray(signs, dtype=np.float64)
    y = np.where(table, 1.0, -1.0)
    big = 4 * k * V_MAX + 1.0
    # variables v [k], t, m, b [rows]; b = 1 changes the output of the row, y (A v - t) >= m for the output used
    side = np.column_stack([y[:, None] * A, -y])
    one = np.ones((rows, 1))
    same = np.hstack([side, -one, big * np.eye(rows)])
    flip = np.hstack([-side, -one, -big * np.eye(rows)])
    # the used rule is monotone: raising an activator or lowering a repressor cannot switch the gene off
    index = np.arange(rows)
    lo = np.concatenate([index[((index >> j) & 1) == int(signs[j] < 0)] for j in range(k)])
    hi = lo ^ np.repeat(1 << np.arange(k), rows // 2)
    order = np.zeros((lo.size, k + 2 + rows))
    order[np.arange(lo.size), k + 2 + hi] = -y[hi]
    order[np.arange(lo.size), k + 2 + lo] = y[lo]
    constraints = [LinearConstraint(np.vstack([same, flip]), np.r_[np.zeros(rows), np.full(rows, -big)], np.inf),
                   LinearConstraint(order, table[lo].astype(float) - table[hi].astype(float), np.inf)]
    t_max = k * V_MAX + 1.0
    lb = np.r_[np.full(k, V_MIN), -t_max, 0.0, np.zeros(rows)]
    ub = np.r_[np.full(k, V_MAX), t_max, V_MAX, rows_without_effect(net, i).astype(float)]
    integer = np.r_[np.zeros(k + 2), np.ones(rows)]
    widest = np.r_[np.zeros(k + 1), -1.0, np.zeros(rows)]
    fewest = np.r_[np.zeros(k + 2), np.ones(rows)]
    for _ in range(200):
        res = milp(widest, constraints=constraints, integrality=integer, bounds=Bounds(lb, ub))
        if not res.success or res.x[k + 1] <= 1e-6:
            break
        floor = lb.copy()
        floor[k + 1] = res.x[k + 1] - 1e-6
        res = milp(fewest, constraints=constraints, integrality=integer, bounds=Bounds(floor, ub))
        if not res.success:
            break
        b = np.round(res.x[k + 2:]).astype(bool)
        new = table ^ b
        if all(any(dependence(new, j)) for j in range(k)):
            return new
        cut = np.r_[np.zeros(k + 2), np.where(b, -1.0, 1.0)]        # exclude this solution
        constraints.append(LinearConstraint(cut, 1.0 - b.sum(), np.inf))
    raise ValueError(f"{net.genes[i]}: no threshold surrogate keeps the fixed-point set")

def threshold_network(net):
    """(net with every rule in threshold form, changes). The Boolean fixed-point set is unchanged."""
    changes = []
    for i, gene in enumerate(net.genes):
        if threshold_form(net.signs[i], net.tables[i]) is not None:
            continue
        table = surrogate_table(net, i)
        names = [net.genes[j] for j in net.regulators[i]]
        rows = [{"inputs": {g: int((a >> j) & 1) for j, g in enumerate(names)},
                 "published": int(net.tables[i][a]), "used": int(table[a])}
                for a in np.nonzero(table != net.tables[i])[0]]
        changes.append({"gene": gene, "regulators": dict(zip(names, net.signs[i])), "rows_changed": rows})
        tables = list(net.tables)
        tables[i] = table
        net = replace(net, tables=tables)
    return net, changes


# ---------------------------------------------------------------------------
# 5. Networks the GNN can take: a chain of two or more cyclic SCCs, none above the gene limit
# ---------------------------------------------------------------------------
def fits_gnn(net):
    return (len(net.genes) <= ENUM_MAX and depth(net) >= 2
            and max(len(genes) for genes, _ in components(net)) <= SCC_MAX)


def network_name(model, condition):
    return f"{model}_" + re.sub(r"[^A-Za-z0-9]+", "_", condition).strip("_")


def signature(net):
    return tuple((g, tuple(net.genes[j] for j in r), t.tobytes())
                 for g, r, t in zip(net.genes, net.regulators, net.tables))


def gnn_networks():
    """[(name, network, dropped genes, other conditions giving the identical network)], one entry per
    distinct network, so that equal conditions are not counted twice."""
    found = {}
    for model, conditions in CONDITIONS.items():
        for condition in conditions:
            net, dropped = condition_network(model, condition)
            if not fits_gnn(net):
                continue
            key = signature(net)
            if key in found:
                found[key][3].append(f"{model}: {condition}")
            else:
                found[key] = (network_name(model, condition), net, dropped, [])
    return list(found.values())


# ---------------------------------------------------------------------------
# 6. Checks against the publications
# ---------------------------------------------------------------------------
def boolean_expression(node):
    """mpbn syntax of a parsed min / max / 1-x rule."""
    if isinstance(node, ast.Call):
        op = " & " if node.func.id == "min" else " | "
        return "(" + op.join(boolean_expression(a) for a in node.args) + ")"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub) and getattr(node.left, "value", None) == 1:
        return "!" + boolean_expression(node.right)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant):
        return "1" if node.value >= 0.5 else "0"
    raise ValueError(f"not a min / max / 1-x rule: {ast.dump(node)}")


def model_fixed_points(model, condition):
    """Boolean fixed points of the whole model under a condition, [{node: 0/1}], LOOP nodes left out."""
    import mpbn
    rules = load_rules(model)
    clamp = CONDITIONS[model][condition]
    loop = set(LOOP.get(model, ()))
    readers = [v for v, e in rules.items() if v not in loop and loop & set(variables(e))]
    if readers:
        raise ValueError(f"{model}: {readers} read the loop genes, which therefore cannot be left out")
    functions = {}
    for v, e in rules.items():
        if v in loop:
            continue
        if v in clamp:
            functions[v] = bool(clamp[v])
        elif e == "0":
            functions[v] = False
        else:
            functions[v] = boolean_expression(ast.parse(e, mode="eval").body)
    return [dict(x) for x in mpbn.MPBooleanNetwork(functions).fixedpoints()]


class Squad:
    """The equations of the authors' files: dx/dt = sigma_h(omega(x)) - gamma x with h = 50, gamma = 1;
    a clamped node's omega is the clamp value."""

    def __init__(self, rules, clamp, device):
        self.names = sorted(rules)
        self.device = device
        self.code = [compile(str(clamp[v]) if v in clamp else rules[v], v, "eval") for v in self.names]

    def rhs(self, X):
        env = {v: X[:, i] for i, v in enumerate(self.names)}
        W = torch.empty_like(X)
        for i, code in enumerate(self.code):
            W[:, i] = evaluate(code, env, torch.minimum, torch.maximum)
        e = torch.exp(-SQUAD_H * (W - 0.5))
        top = float(np.exp(0.5 * SQUAD_H))
        return (e - top) / ((1.0 - top) * (1.0 + e)) - SQUAD_GAMMA * X

    def run(self, X, duration, dt=0.05):
        """RK4 from states X [S, N]."""
        for _ in range(int(round(duration / dt))):
            k1 = self.rhs(X)
            k2 = self.rhs(X + 0.5 * dt * k1)
            k3 = self.rhs(X + 0.5 * dt * k2)
            k4 = self.rhs(X + dt * k3)
            X = X + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return X


def census(squad, states, seed, duration=60.0, chunk=20000):
    """([(end state snapped to {0, 1/2, 1}, count)], largest distance of an end state from its snap)."""
    gen = torch.Generator(device=squad.device)
    gen.manual_seed(seed)
    counts, worst = {}, 0.0
    for start in range(0, states, chunk):
        X = torch.rand((min(chunk, states - start), len(squad.names)), generator=gen, device=squad.device,
                       dtype=torch.float64)
        X = squad.run(X, duration)
        snapped = torch.round(2.0 * X) / 2.0 + 0.0                    # + 0.0 turns -0.0 into 0.0
        worst = max(worst, float((X - snapped).abs().max()))
        values, number = torch.unique(snapped, dim=0, return_counts=True)
        for v, c in zip(values.cpu().numpy(), number.cpu().numpy()):
            counts[v.tobytes()] = counts.get(v.tobytes(), 0) + int(c)
    return [(np.frombuffer(k, dtype=np.float64), c) for k, c in counts.items()], worst


def torch_device(no_cuda):
    return torch.device("cpu" if no_cuda or not torch.cuda.is_available() else "cuda")


def run_check(args):
    device = torch_device(args.no_cuda)
    result = {}
    for model, file in TABLE_FILES.items():
        table = json.loads((TABLES / file).read_text())
        columns = {}
        for name in table:
            condition = TABLE_CONDITIONS.get(model, {}).get(name, "published wild type")
            columns.setdefault(condition, []).append(name)
        report = result[model] = {"boolean": {}, "boolean_unlisted": {}, "squad": {}}
        for condition, names in columns.items():
            fps = model_fixed_points(model, condition)
            if not fps:
                raise ValueError(f"{model} {condition}: no Boolean fixed point")
            matched = set()
            for name in names:
                diffs = [sorted(v for v, x in fp.items() if abs(table[name][v] - x) > 1e-9) for fp in fps]
                best = min(range(len(fps)), key=lambda i: len(diffs[i]))
                report["boolean"][name] = {"condition": condition, "differs_in": diffs[best]}
                if not diffs[best]:
                    matched.add(best)
                print(f"{model} {name:<8} Boolean: {'exact' if not diffs[best] else 'differs in ' + ', '.join(diffs[best])}")
            report["boolean_unlisted"][condition] = len(fps) - len(matched)
            print(f"{model} {condition}: {len(fps)} Boolean fixed points, {len(fps) - len(matched)} not in the table")

        squad = Squad(load_rules(model), {}, device)
        ends, worst = census(squad, args.states, args.seed)
        total = 0
        for name in columns["published wild type"]:
            target = np.array([table[name][v] for v in squad.names], dtype=np.float64)
            hits = sum(c for x, c in ends if np.abs(x - target).max() < 1e-9)
            total += hits
            published = PUBLISHED_BASINS[model].get(name)
            report["squad"][name] = {"basin_percent": 100.0 * hits / args.states, "published_percent": published}
            print(f"{model} {name:<8} SQUAD basin {100.0 * hits / args.states:7.3f} %  published {published}")
        report["squad_unlisted_percent"] = 100.0 * (args.states - total) / args.states
        report["squad_snap_distance"] = worst
        report["squad_states"] = args.states
        print(f"{model} SQUAD: {report['squad_unlisted_percent']:.3f} % of states end outside the table, "
              f"largest snap distance {worst:.1e}")
    (LOGS / "check.json").write_text(json.dumps(result, indent=2))
    print(f"wrote {LOGS / 'check.json'}")


def run_protocols(args):
    device = torch_device(args.no_cuda)
    rules = load_rules("lymph2015")
    table = json.loads((TABLES / TABLE_FILES["lymph2015"]).read_text())
    names = sorted(rules)
    targets = {k: np.array([v[n] for n in names], dtype=np.float64) for k, v in table.items()}
    result = {}
    for title, segments in PROTOCOLS.items():
        x = torch.as_tensor(targets["CLP"][None], dtype=torch.float64, device=device)
        t = 0.0
        result[title] = []
        print(title)
        for duration, clamp in segments:
            x = Squad(rules, clamp, device).run(x, duration)
            t += duration
            state = x[0].cpu().numpy()
            nearest = min(targets, key=lambda k: np.abs(targets[k] - state).max())
            distance = float(np.abs(targets[nearest] - state).max())
            result[title].append({"t_end": t, "clamp": clamp, "nearest": nearest, "max_abs_dev": distance})
            print(f"  t = {t:5.1f} {str(clamp):<28} {nearest:<8} max deviation {distance:.1e}")
    (LOGS / "protocols.json").write_text(json.dumps(result, indent=2))
    print(f"wrote {LOGS / 'protocols.json'}")


def run_structure(args):
    rows = []
    for model, conditions in CONDITIONS.items():
        for condition in conditions:
            net, dropped = condition_network(model, condition)
            chain = " ".join(f"{len(genes)}(L{level})" for genes, level in components(net))
            outside = [g for i, g in enumerate(net.genes) if threshold_form(net.signs[i], net.tables[i]) is None]
            row = {"model": model, "condition": condition, "genes": len(net.genes), "sccs": chain,
                   "depth": depth(net), "no_threshold_form": " ".join(outside),
                   "boolean_fixed_points": len(fixed_points(net)) if len(net.genes) <= ENUM_MAX else "",
                   "fits_gnn": int(fits_gnn(net)), "dropped": " ".join(dropped)}
            rows.append(row)
            print(f"{model:<13} {condition:<26} genes {row['genes']:3d} depth {row['depth']} SCCs {chain or '-':<24} "
                  f"gnn {row['fits_gnn']} surrogate needed: {row['no_threshold_form'] or '-'}")
    with open(LOGS / "structure.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\ndistinct networks for validate.py ({LOGS / 'structure.csv'} lists all conditions):")
    for name, net, dropped, same in gnn_networks():
        _, changes = threshold_network(net)
        replaced = ", ".join(f"{c['gene']} ({len(c['rows_changed'])} rows)" for c in changes) or "none"
        print(f"  {name:<40} genes {len(net.genes):2d} surrogates: {replaced}"
              + (f"; same network: {'; '.join(same)}" if same else ""))


def main():
    ap = argparse.ArgumentParser(description="Published validation networks")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("structure", help="SCC structure of every condition")
    p = sub.add_parser("check", help="transcribed rules against the published attractor tables")
    p.add_argument("--states", type=int, default=100000, help="random initial states of the SQUAD census")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_cuda", action="store_true")
    p = sub.add_parser("protocols", help="stimulus protocols of the 2015 model")
    p.add_argument("--no_cuda", action="store_true")
    args = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    {"structure": run_structure, "check": run_check, "protocols": run_protocols}[args.command](args)


if __name__ == "__main__":
    main()
