"""Unified SCC fixed-point neural operator (SCCNet) and the Hill ODE shared with loss, solver, and inference.

SCCNet maps any parameterised strongly connected component (SCC)—autonomous or under constant upstream
forcing u folded into effective production P' = P * u—to its complete set of fixed points, positions,
characteristic polynomials, stability classes, and odd fixed-point count.
"""
import math
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as Fnn

from data import N_MAX, NUM_STABILITY

LOG_EPS = 1e-6                            # position encoding: log(x / xmax + LOG_EPS)
LOG_SPAN = -math.log(LOG_EPS)
CHARPOLY_SCALE = 10.0                     # symlog charpoly targets are divided by this
NODE_FEATURES = 11
PAIR_FEATURES = 11
ARCH_FIELDS = ("d_model", "n_gnn_layers", "n_attn_layers", "n_dec_layers", "n_heads", "dropout", "max_fp")


# ---------------------------------------------------------------------------
# 1. Target transforms
# ---------------------------------------------------------------------------
def encode_position(x, xmax):
    """Coordinate -> log-scaled fraction of the invariant box, in [0, 1]."""
    xn = (x / xmax).clamp_min(0.0)
    t = (torch.log(xn + LOG_EPS) - math.log(LOG_EPS)) / LOG_SPAN
    return t.clamp(0.0, 1.0)


def decode_position(t, xmax):
    xn = torch.exp(t * LOG_SPAN + math.log(LOG_EPS)) - LOG_EPS
    return xn.clamp_min(1e-9) * xmax


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def inv_symlog(y):
    return torch.sign(y) * torch.expm1(y.abs())


def graph_rate_scale(Kdeg, node_mask_f):
    """Geometric-mean degradation rate per graph [B], the time unit of the Jacobian."""
    logk = torch.log(Kdeg) * node_mask_f
    return torch.exp(logk.sum(-1) / node_mask_f.sum(-1).clamp_min(1.0))


def coeff_scale(rate, n_coef):
    m = torch.arange(1, n_coef + 1, device=rate.device, dtype=rate.dtype)
    return rate.unsqueeze(1) ** m.unsqueeze(0)


def encode_charpoly(c, rate):
    scale = coeff_scale(rate, c.shape[-1]).unsqueeze(1)
    return symlog(c / scale) / CHARPOLY_SCALE


def decode_charpoly(y, rate):
    scale = coeff_scale(rate, y.shape[-1]).unsqueeze(1)
    return inv_symlog((y * CHARPOLY_SCALE).clamp(-60.0, 60.0)) * scale


# ---------------------------------------------------------------------------
# 2. Hill ODE  dx_i/dt = P_i prod_{j->i} H_ji(x_j) - K_i x_i,  H = (F r + 1) / (r + 1),  r = (x_j / T)^n
#    x [B, K, N]; P, Kdeg, xmax [B, N]; adj, T, nh, fold [B, N, N] indexed [source, target]
# ---------------------------------------------------------------------------
def hill_log_terms(x, T, nh, fold):
    logx = torch.log(x.clamp_min(1e-30))
    logr = nh.unsqueeze(1) * (logx.unsqueeze(3) - torch.log(T).unsqueeze(1))
    zero = torch.zeros_like(logr)
    log_h = torch.logaddexp(torch.log(fold).unsqueeze(1) + logr, zero) - torch.logaddexp(logr, zero)
    return logr, log_h


def ode_rhs(x, P, Kdeg, adj, T, nh, fold):
    _, log_h = hill_log_terms(x, T, nh, fold)
    edge = (adj != 0).unsqueeze(1).to(log_h.dtype)
    prod = torch.exp((log_h * edge).sum(dim=2))
    return P.unsqueeze(1) * prod - Kdeg.unsqueeze(1) * x


def hill_residual(x, P, Kdeg, xmax, adj, T, nh, fold):
    """Right-hand side / (K_i xmax_i): zero at a fixed point, |value| <= ~1 in the box."""
    return ode_rhs(x, P, Kdeg, adj, T, nh, fold) / (Kdeg * xmax).unsqueeze(1)


def hill_jacobian(x, P, Kdeg, adj, T, nh, fold):
    """J[..., i, j] = d f_i / d x_j, [B, K, N, N]."""
    B, K, N = x.shape
    xc = x.clamp_min(1e-30)
    logr, log_h = hill_log_terms(x, T, nh, fold)
    r = torch.exp(logr)
    h = torch.exp(log_h)
    edge = (adj != 0).unsqueeze(1).to(h.dtype)
    prod = torch.exp((log_h * edge).sum(dim=2))
    dh = (fold.unsqueeze(1) - 1.0) * nh.unsqueeze(1) * r / (xc.unsqueeze(3) * (1.0 + r) ** 2)
    others = prod.unsqueeze(2) / h
    jt = P.view(B, 1, 1, N) * others * dh * edge
    eye = torch.eye(N, device=x.device, dtype=x.dtype)
    return jt.transpose(2, 3) - Kdeg.view(B, 1, N, 1) * eye


@torch.no_grad()
def newton_refine_with_resid(x, P, Kdeg, xmax, adj, T, nh, fold, node_mask, steps, tol=1e-12, log_update=True):
    """Damped log-space relative Newton on [B, K, N] inside the invariant box, mirroring solver.newton_steps.

    Updates y = log x with rows scaled by s = |P R| + K x so repressed genes sitting decades below xmax
    converge to relative precision without clipping. Padded genes and singular systems do not move.
    Returns (x_refined [B, K, N], rel_resid [B, K]).
    """
    B, K, N = x.shape
    nm = node_mask.unsqueeze(1).to(x.dtype)
    hi = xmax.unsqueeze(1)
    lo = 1e-12 * hi
    x = torch.minimum(torch.maximum(x, lo), hi)
    eps_s = 1e-30 if x.dtype == torch.float32 else 1e-300
    eff_tol = max(tol, 1e-6) if x.dtype == torch.float32 else tol

    def evaluate(z):
        f = ode_rhs(z, P, Kdeg, adj, T, nh, fold) * nm
        s = (f + 2.0 * Kdeg.unsqueeze(1) * z).clamp_min(eps_s)       # |P R| + K x
        fs = (f / s) * nm
        return fs, s, fs.abs().amax(dim=-1)

    fs, s, r = evaluate(x)
    if steps <= 0:
        return x, r

    eye = torch.eye(N, device=x.device, dtype=x.dtype)
    pair = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1)).unsqueeze(1).to(x.dtype)
    pad = (~node_mask).to(x.dtype).view(B, 1, N, 1) * eye
    dead = torch.zeros_like(r, dtype=torch.bool)
    alphas = (1.0, 0.5, 0.2, 0.05)

    for _ in range(steps):
        active = (r >= eff_tol) & ~dead
        if not bool(active.any()):
            break
        J = hill_jacobian(x, P, Kdeg, adj, T, nh, fold)
        if log_update:
            J = J * x.unsqueeze(2)                                   # d f_i / d (log x_j)
        A = (J / s.unsqueeze(-1)) * pair + pad
        dy, info = torch.linalg.solve_ex(A, (-fs).unsqueeze(-1))
        dy = torch.nan_to_num(dy.squeeze(-1), nan=0.0, posinf=0.0, neginf=0.0)
        limit = torch.full_like(x, 2.0) if log_update else 0.5 * hi.expand_as(x)
        dy = torch.maximum(torch.minimum(dy, limit), -limit) * (info == 0).unsqueeze(-1).to(x.dtype) * nm
        bx, bfs, bs, br = x, fs, s, r
        for a in alphas:
            trial = x * torch.exp(a * dy) if log_update else x + a * dy
            xn = torch.minimum(torch.maximum(trial, lo), hi)
            fn, sn, rn = evaluate(xn)
            better = rn < br
            m = better.unsqueeze(-1)
            bx = torch.where(m, xn, bx)
            bfs = torch.where(m, fn, bfs)
            bs = torch.where(m, sn, bs)
            br = torch.where(better, rn, br)
        dead = dead | (active & ~(br < r))
        x, fs, s, r = bx, bfs, bs, br
    return x, r


@torch.no_grad()
def newton_refine(x, P, Kdeg, xmax, adj, T, nh, fold, node_mask, steps):
    """Damped log-space relative Newton kept inside the invariant box; padded genes and singular systems do not move."""
    return newton_refine_with_resid(x, P, Kdeg, xmax, adj, T, nh, fold, node_mask, steps)[0]


# ---------------------------------------------------------------------------
# 3. Blocks
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, d_in, d_hidden, d_out, n_layers=2, dropout=0.0):
        super().__init__()
        layers = []
        d = d_in
        for _ in range(n_layers - 1):
            layers += [nn.Linear(d, d_hidden), nn.GELU(), nn.Dropout(dropout)]
            d = d_hidden
        layers.append(nn.Linear(d, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class NodeEncoder(nn.Module):
    """Per gene: log P, log K, log xmax, log P/K, in/out degree by sign, self-loop sign, size."""

    def __init__(self, d):
        super().__init__()
        self.mlp = MLP(NODE_FEATURES, d, d)

    def forward(self, P, Kdeg, xmax, adj, node_mask):
        valid = node_mask.to(P.dtype)
        act = (adj > 0).to(P.dtype)
        rep = (adj < 0).to(P.dtype)
        logp = torch.log(P)
        logk = torch.log(Kdeg)
        logx = torch.log(xmax)
        n = valid.sum(-1, keepdim=True).expand_as(P)
        feats = torch.stack([
            logp / 5.0, logk / 5.0, logx / 10.0, (logp - logk) / 5.0,
            act.sum(1) / 5.0, rep.sum(1) / 5.0,
            act.sum(2) / 5.0, rep.sum(2) / 5.0,
            torch.diagonal(act, dim1=1, dim2=2),
            torch.diagonal(rep, dim1=1, dim2=2),
            n / N_MAX,
        ], dim=-1)
        return self.mlp(feats) * valid.unsqueeze(-1)


class PairEncoder(nn.Module):
    """Per ordered pair: sign, log T, log(T / xmax_source), signed log F, Hill coefficient."""

    def __init__(self, d):
        super().__init__()
        self.mlp = MLP(PAIR_FEATURES, d, d)

    def forward(self, T, nh, fold, adj, xmax):
        act = (adj > 0).to(T.dtype)
        rep = (adj < 0).to(T.dtype)
        logt = torch.log(T)
        logf = torch.log(fold)
        logx_src = torch.log(xmax).unsqueeze(2)
        onehot = Fnn.one_hot(nh.clamp(1, 5).long() - 1, 5).to(T.dtype)
        base = torch.stack([act, rep, logt / 3.0, (logt - logx_src) / 10.0, logf / 5.0, nh / 5.0], dim=-1)
        return self.mlp(torch.cat([base, onehot], dim=-1))


class GraphNetBlock(nn.Module):
    """Directed edge-conditioned message passing on dense pair tensors, sum aggregation both ways."""

    def __init__(self, d, dropout):
        super().__init__()
        self.trunk = MLP(3 * d, d, d)
        self.edge_out = nn.Linear(d, d)
        self.msg_fwd = nn.Linear(d, d)
        self.msg_bwd = nn.Linear(d, d)
        self.node_mlp = MLP(3 * d, d, d)
        self.norm_e = nn.LayerNorm(d)
        self.norm_h = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, e, edge_mask, node_mask):
        B, N, d = h.shape
        hs = h.unsqueeze(2).expand(B, N, N, d)
        ht = h.unsqueeze(1).expand(B, N, N, d)
        u = self.trunk(torch.cat([hs, ht, e], dim=-1))
        e = self.norm_e(e + self.drop(self.edge_out(u)))
        em = edge_mask.unsqueeze(-1).to(u.dtype)
        agg_in = (self.msg_fwd(u) * em).sum(dim=1)
        agg_out = (self.msg_bwd(u) * em).sum(dim=2)
        h = self.norm_h(h + self.drop(self.node_mlp(torch.cat([h, agg_in, agg_out], dim=-1))))
        return h * node_mask.unsqueeze(-1).to(h.dtype), e


class NodeAttentionBlock(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=4 * d, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)

    def forward(self, h, node_mask):
        h = self.layer(h, src_key_padding_mask=~node_mask)
        return h * node_mask.unsqueeze(-1).to(h.dtype)


class GraphReadout(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.mlp = MLP(2 * d + 1, d, d)

    def forward(self, h, node_mask):
        m = node_mask.unsqueeze(-1).to(h.dtype)
        mean = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
        mx = h.masked_fill(~node_mask.unsqueeze(-1), -1e4).max(dim=1).values
        n = node_mask.sum(1, keepdim=True).to(h.dtype) / N_MAX
        return self.mlp(torch.cat([mean, mx, n], dim=-1))


class SlotDecoder(nn.Module):
    """K learned slot queries cross-attend to [graph token, gene tokens]."""

    def __init__(self, d, heads, layers, n_slots, dropout):
        super().__init__()
        self.queries = nn.Embedding(n_slots, d)
        layer = nn.TransformerDecoderLayer(
            d_model=d, nhead=heads, dim_feedforward=4 * d, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers, norm=nn.LayerNorm(d))

    def forward(self, g, h, node_mask):
        B = h.shape[0]
        memory = torch.cat([g.unsqueeze(1), h], dim=1)
        no_pad = torch.zeros(B, 1, dtype=torch.bool, device=h.device)
        pad = torch.cat([no_pad, ~node_mask], dim=1)
        q = self.queries.weight.unsqueeze(0).expand(B, -1, -1) + g.unsqueeze(1)
        return self.decoder(q, memory, memory_key_padding_mask=pad)


class SlotNodeHead(nn.Module):
    """Scalar per (slot, gene)."""

    def __init__(self, d):
        super().__init__()
        self.mlp = MLP(3 * d, d, 1)

    def forward(self, s, h):
        B, K, d = s.shape
        N = h.shape[1]
        ss = s.unsqueeze(2).expand(B, K, N, d)
        hh = h.unsqueeze(1).expand(B, K, N, d)
        return self.mlp(torch.cat([ss, hh, ss * hh], dim=-1)).squeeze(-1)


class CountHead(nn.Module):
    """Count logits from the sorted slot existence probabilities, the graph embedding and has_pos_fb."""

    def __init__(self, d, K, max_count, dropout):
        super().__init__()
        self.mlp = MLP(K + d + 1, d, max_count + 1, n_layers=3, dropout=dropout)

    def forward(self, exist_logit, g, has_pos_fb):
        probs = torch.sigmoid(exist_logit).sort(dim=1, descending=True).values
        return self.mlp(torch.cat([probs, g, has_pos_fb.float().unsqueeze(-1)], dim=-1))


# ---------------------------------------------------------------------------
# 4. Unified SCC network
# ---------------------------------------------------------------------------
class SCCNet(nn.Module):
    """Per slot: exist_logit, stab_logit, pos (log-scaled box fraction), charpoly.
    Per graph: count_logit, stable_count_logit."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.node_enc = NodeEncoder(d)
        self.pair_enc = PairEncoder(d)
        self.gnn = nn.ModuleList([GraphNetBlock(d, cfg.dropout) for _ in range(cfg.n_gnn_layers)])
        self.attn = nn.ModuleList(
            [NodeAttentionBlock(d, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_attn_layers)])
        self.readout = GraphReadout(d)
        self.decoder = SlotDecoder(d, cfg.n_heads, cfg.n_dec_layers, cfg.max_fp, cfg.dropout)
        self.exist_head = MLP(d, d, 1)
        self.stab_head = MLP(d, d, NUM_STABILITY)
        self.pos_head = SlotNodeHead(d)
        self.charpoly_head = MLP(2 * d, d, N_MAX)
        self.count_head = CountHead(d, cfg.max_fp, cfg.max_fp, cfg.dropout)
        self.stable_count_head = CountHead(d, cfg.max_fp, cfg.max_fp, cfg.dropout)
        self.count_detach = bool(getattr(cfg, "count_detach", False))
        self.arch = {k: getattr(cfg, k) for k in ARCH_FIELDS}

    def encode(self, batch):
        """(h [B, N, d], e [B, N, N, d], g [B, d])."""
        node_mask = batch["node_mask"]
        adj = batch["adj"]
        edge_mask = adj != 0
        h = self.node_enc(batch["P"], batch["K"], batch["xmax"], adj, node_mask)
        e = self.pair_enc(batch["T"], batch["nh"], batch["F"], adj, batch["xmax"])
        for blk in self.gnn:
            h, e = blk(h, e, edge_mask, node_mask)
        for blk in self.attn:
            h = blk(h, node_mask)
        return h, e, self.readout(h, node_mask)

    def heads(self, s, h, g, has_pos_fb, detach_count=True):
        """Outputs from float32 slot, gene and graph embeddings."""
        exist_logit = self.exist_head(s).squeeze(-1)
        ec, gc = (exist_logit.detach(), g.detach()) if detach_count else (exist_logit, g)
        return {
            "exist_logit": exist_logit,
            "stab_logit": self.stab_head(s),
            "pos": torch.sigmoid(self.pos_head(s, h)),
            "charpoly": self.charpoly_head(torch.cat([s, g.unsqueeze(1).expand_as(s)], dim=-1)),
            "count_logit": self.count_head(ec, gc, has_pos_fb),
            "stable_count_logit": self.stable_count_head(exist_logit.detach(), g.detach(), has_pos_fb),
        }

    def forward(self, batch):
        h, _, g = self.encode(batch)
        s = self.decoder(g, h, batch["node_mask"])
        # Heads in float32 under bf16 autocast: a bf16 position is several percent off after decoding.
        with torch.autocast(device_type=h.device.type, enabled=False):
            return self.heads(s.float(), h.float(), g.float(), batch["has_pos_fb"], self.count_detach)


# ---------------------------------------------------------------------------
# 5. Checkpoints and decoding
# ---------------------------------------------------------------------------
def load_scc_net(path, device):
    """Load SCCNet from a release-format checkpoint {"cfg", "weights", "epoch", "best"}."""
    ck = torch.load(path, map_location=device, weights_only=False)
    net = SCCNet(SimpleNamespace(**ck["cfg"]))
    net.load_state_dict(ck["weights"])
    return net.to(device).eval()


def decode_slots(out):
    """[B, K] mask of the predicted set: the k most probable slots, k the count head's argmax over
    odd counts (a generic system has an odd number of hyperbolic fixed points)."""
    logits = out["count_logit"].float()
    even = torch.arange(logits.shape[-1], device=logits.device) % 2 == 0
    k = logits.masked_fill(even, float("-inf")).argmax(dim=-1)
    rank = out["exist_logit"].float().argsort(dim=1, descending=True).argsort(dim=1)
    return rank < k.unsqueeze(1)
