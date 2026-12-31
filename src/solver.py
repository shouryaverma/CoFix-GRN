"""Batched fixed-point solver for the Hill GRN ODE dx_i/dt = P_i prod_{j->i} H_ji(x_j) - K_i x_i.

Newton runs in y = log x with rows scaled by |P R| + K x, so every gene converges to a relative
tolerance. All fixed points lie in the invariant box, so when all are hyperbolic their indices
sgn det(-J) sum to 1. That sum detects a missing root only when the missing indices do not cancel
(a missed saddle-node pair is invisible); it is necessary, not sufficient. A draw is finished when
its index sum is 1, every point is hyperbolic and a confirmation round found nothing new.
B draws of one gene count N are solved together in float64; eigenvalues are computed on the CPU.
"""
import itertools
import math
from dataclasses import dataclass

import numpy as np
import torch

from model import hill_jacobian, ode_rhs

STEP_CLIP = 2.0                  # largest log-space Newton step per iteration
ALPHAS = (1.0, 0.5, 0.2, 0.05)   # line-search damping factors
WARMUP = 12                      # Newton iterations on the full batch before unfinished systems are re-batched
CLUSTER_BIN = 5e-6               # pre-clustering bin width in log x
CLUSTER_TOL = 1e-5               # points closer than this in log x are the same fixed point
MAX_CLUSTERS = 300               # cap on distinct candidates kept per draw
HYPER_TOL = 1e-9                 # |Re lambda| below this fraction of the spectral radius: non-hyperbolic
FIELDS = ("state", "charpoly", "stab", "bidx", "hopf", "zeroeig", "resid")


@dataclass(frozen=True)
class SolverConfig:
    seeds: tuple = (96, 128, 160, 192, 224, 256, 288, 320, 352)   # random seeds of rounds 0 + 1, n = 2 .. 10
    rounds: int = 5                # rounds 0 and 1 use seeds / 2 each, round r >= 2 seeds / 2 * 2**(r - 1)
    newton_steps: int = 60
    tol: float = 1e-12             # a system stops iterating below this relative residual
    accept_tol: float = 1e-9       # a converged point must be below this to be kept
    eps_box: float = 0.05
    max_corners: int = 64          # corner seeds per draw in round 0
    confirm: bool = True           # require a round that finds nothing new before a draw is finished


# Solver of every composition dataset's labels (networks of up to 12 genes): seeds[n - 2] random
# seeds in the first two rounds for an n-gene system.
LABEL_CONFIG = SolverConfig(seeds=tuple(96 + 32 * i for i in range(11)), rounds=10, newton_steps=200,
                            tol=1e-12, accept_tol=1e-9, eps_box=0.05, max_corners=256, confirm=True)


def corner_count(n, cap):
    return 2 ** n if 2 ** n <= cap else cap


# ---------------------------------------------------------------------------
# 1. Parameters and seeds
# ---------------------------------------------------------------------------
def prepare_params(par, eps_box, device):
    """Numpy P, K [B, N] and adj, T, nh, F [B, N, N] -> float64 tensors plus the box bound xmax."""
    def t(a):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device)

    P, Kd, adj, T, nh, F = (t(par[k]) for k in ("P", "K", "adj", "T", "nh", "F"))
    gain = torch.where(adj != 0, F.clamp(min=1.0), torch.ones_like(F)).prod(dim=1)
    xmax = (1.0 + eps_box) * P / Kd * gain
    return {"P": P, "K": Kd, "adj": adj, "T": T, "nh": nh, "F": F, "xmax": xmax}


def subset(p, idx):
    return {k: v[idx] for k, v in p.items()}


def make_seeds(p, n_rand, gen, max_corners, warm=None):
    """[B, corners + n_rand + W, N] starting points: jittered regulation corners (lowest or highest
    level per gene), half uniform and half log-uniform (seven decades below the bound) random
    seeds, and the optional known points warm [B, W, N]."""
    P, Kd, xmax, adj, F = p["P"], p["K"], p["xmax"], p["adj"], p["F"]
    B, N = P.shape
    dev, dt = P.device, P.dtype
    parts = []
    if max_corners > 0:
        edge = adj != 0
        gain_hi = torch.where(edge, F.clamp(min=1.0), torch.ones_like(F)).prod(dim=1)
        gain_lo = torch.where(edge, F.clamp(max=1.0), torch.ones_like(F)).prod(dim=1)
        hi, lo = P / Kd * gain_hi, P / Kd * gain_lo
        if 2 ** N <= max_corners:
            pat = torch.tensor(list(itertools.product([False, True], repeat=N)), device=dev)
        else:
            pat = torch.rand(max_corners, N, generator=gen, device=dev, dtype=dt) < 0.5
        corner = torch.where(pat.unsqueeze(0), hi.unsqueeze(1), lo.unsqueeze(1))
        parts.append(corner * torch.exp(0.25 * torch.randn(corner.shape, generator=gen, device=dev, dtype=dt)))
    n_lin = n_rand // 2
    parts.append(torch.rand(B, n_lin, N, generator=gen, device=dev, dtype=dt) * xmax.unsqueeze(1))
    u = torch.rand(B, n_rand - n_lin, N, generator=gen, device=dev, dtype=dt)
    parts.append(xmax.unsqueeze(1) * torch.exp(u * math.log(1e-7)))
    if warm is not None:
        parts.append(warm)
    seeds = torch.minimum(torch.cat(parts, dim=1), xmax.unsqueeze(1))
    return torch.maximum(seeds, 1e-12 * xmax.unsqueeze(1))


def pad_warm(warm, xmax, device):
    """[B, W, N] from per-draw arrays of known points, padded by repeating the first point; a draw
    without points gets one inside the box."""
    B, N = xmax.shape
    W = max(1, max(w.shape[0] for w in warm))
    out = np.empty((B, W, N))
    for i, w in enumerate(warm):
        w = w if w.shape[0] > 0 else 0.1 * xmax[i][None]
        out[i, :w.shape[0]] = w
        out[i, w.shape[0]:] = w[0]
    return torch.as_tensor(out, dtype=torch.float64, device=device)


# ---------------------------------------------------------------------------
# 2. Newton iteration
# ---------------------------------------------------------------------------
def newton(x, p, steps, tol):
    """Damped log-space Newton on every (draw, seed) system. Returns points and relative residuals
    [B, K]. After WARMUP iterations only systems neither converged nor dead continue, re-batched as
    single-seed draws."""
    first = min(WARMUP, steps)
    x, r, dead = newton_steps(x, p, first, tol)
    if steps > first:
        idx = ((r >= tol) & ~dead).nonzero()
        if idx.shape[0] > 0:
            b, k = idx[:, 0], idx[:, 1]
            xs, rs, _ = newton_steps(x[b, k].unsqueeze(1), subset(p, b), steps - first, tol)
            x, r = x.clone(), r.clone()
            x[b, k], r[b, k] = xs[:, 0], rs[:, 0]
    return x, r


def newton_steps(x, p, steps, tol):
    """`steps` iterations with a line search that only accepts residual decreases; a system for
    which no damping factor helps is dead. Returns points, residuals and the dead mask."""
    P, Kd, adj, T, nh, F = p["P"], p["K"], p["adj"], p["T"], p["nh"], p["F"]
    hi = p["xmax"].unsqueeze(1)

    def evaluate(z):
        f = ode_rhs(z, P, Kd, adj, T, nh, F)
        s = (f + 2.0 * Kd.unsqueeze(1) * z).clamp_min(1e-300)       # |P R| + K x
        return f / s, s

    f, s = evaluate(x)
    r = f.abs().amax(dim=-1)
    dead = torch.zeros_like(r, dtype=torch.bool)
    for _ in range(steps):
        active = (r >= tol) & ~dead
        if not bool(active.any()):
            break
        J = hill_jacobian(x, P, Kd, adj, T, nh, F)
        A = J * x.unsqueeze(2) / s.unsqueeze(-1)                    # d f_i / d y_j, rows scaled by s_i
        dy, info = torch.linalg.solve_ex(A, -f.unsqueeze(-1))
        dy = torch.nan_to_num(dy.squeeze(-1), nan=0.0, posinf=0.0, neginf=0.0)
        dy = dy.clamp(-STEP_CLIP, STEP_CLIP) * (info == 0).unsqueeze(-1)
        bx, bf, bs, br = x, f, s, r
        for a in ALPHAS:
            xn = torch.minimum(x * torch.exp(a * dy), hi)
            fn, sn = evaluate(xn)
            rn = fn.abs().amax(dim=-1)
            better = rn < br
            m = better.unsqueeze(-1)
            bx, bf, bs = torch.where(m, xn, bx), torch.where(m, fn, bf), torch.where(m, sn, bs)
            br = torch.where(better, rn, br)
        dead = dead | (active & ~(br < r))
        x, f, s, r = bx, bf, bs, br
    return x, r, dead


# ---------------------------------------------------------------------------
# 3. Deduplication
# ---------------------------------------------------------------------------
def cluster_roots(points):
    """Unique fixed points among converged points [m, N] of one draw: fine log-space bins, then
    bin means closer than CLUSTER_TOL in every coordinate merged by label propagation."""
    if points.shape[0] <= 1:
        return points
    lg = np.log(points)
    q = np.round(lg / CLUSTER_BIN).astype(np.int64)
    _, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    c = cnt.shape[0]
    mean = np.zeros((c, lg.shape[1]))
    np.add.at(mean, inv, lg)
    mean /= cnt[:, None]
    if c > MAX_CLUSTERS:
        keep = np.argsort(-cnt)[:MAX_CLUSTERS]
        mean, c = mean[keep], MAX_CLUSTERS
    close = np.abs(mean[:, None, :] - mean[None, :, :]).max(axis=-1) < CLUSTER_TOL
    lab = np.arange(c)
    for _ in range(c):
        new = np.where(close, lab[None, :], c).min(axis=1)
        if np.array_equal(new, lab):
            break
        lab = new
    return np.exp(mean[np.unique(lab)])


# ---------------------------------------------------------------------------
# 4. Spectral properties
# ---------------------------------------------------------------------------
def charpoly_from_eigenvalues(ev):
    """c_1 .. c_n of det(lambda I - J) from eigenvalues [M, N]; c_n = det(-J)."""
    M, N = ev.shape
    c = np.zeros((M, N + 1), dtype=np.complex128)
    c[:, 0] = 1.0
    for i in range(N):
        c[:, 1:i + 2] = c[:, 1:i + 2] - ev[:, i:i + 1] * c[:, 0:i + 1]
    return c[:, 1:].real


def empty_properties(N):
    return {"counts": np.zeros(0, np.int64), "state": np.zeros((0, N)), "charpoly": np.zeros((0, N)),
            "stab": np.zeros(0, np.uint8), "bidx": np.zeros(0, np.int8), "hopf": np.zeros(0, np.float32),
            "zeroeig": np.zeros(0, np.float32), "resid": np.zeros(0, np.float32)}


def root_properties(roots, p):
    """Per-point FIELDS of B draws (roots: list of [c_b, N]) plus counts, bsum (index sum) and cons.
    Classes: 0 stable node, 1 stable spiral, 2 unstable node, 3 unstable spiral, 4 saddle,
    5 non-hyperbolic. Index = (-1)^(real positive eigenvalues). cons: index sum 1, all hyperbolic."""
    B, N = p["P"].shape
    counts = np.array([r.shape[0] for r in roots], dtype=np.int64)
    out = empty_properties(N)
    out["counts"] = counts
    out["bsum"] = np.zeros(B, np.int64)
    out["cons"] = np.zeros(B, dtype=bool)
    if counts.sum() == 0:
        return out
    did_np = np.repeat(np.arange(B), counts)
    dev = p["P"].device
    did = torch.as_tensor(did_np, device=dev)
    X = torch.as_tensor(np.concatenate(roots, axis=0), dtype=torch.float64, device=dev).unsqueeze(1)
    g = {k: v[did] for k, v in p.items()}
    f = ode_rhs(X, g["P"], g["K"], g["adj"], g["T"], g["nh"], g["F"])
    resid = (f.abs() / (f + 2.0 * g["K"].unsqueeze(1) * X)).amax(dim=-1)[:, 0].cpu().numpy()
    J = hill_jacobian(X, g["P"], g["K"], g["adj"], g["T"], g["nh"], g["F"])[:, 0].cpu().numpy()
    finite = np.isfinite(J).all(axis=(1, 2))
    J[~finite] = -np.eye(N)                       # placeholder; these points are flagged non-hyperbolic
    ev = np.linalg.eigvals(J)

    re, im = ev.real, ev.imag
    rho = np.abs(ev).max(axis=1)
    tol = HYPER_TOL * rho[:, None]
    nonhyp = (np.abs(re) <= tol).any(axis=1) | ~finite
    cplx = (np.abs(im) > tol).any(axis=1)
    all_neg, all_pos = (re < 0).all(axis=1), (re > 0).all(axis=1)
    stab = np.full(re.shape[0], 4, dtype=np.uint8)
    stab[all_neg & ~cplx], stab[all_neg & cplx] = 0, 1
    stab[all_pos & ~cplx], stab[all_pos & cplx] = 2, 3
    stab[nonhyp] = 5
    n_pos_real = ((re > 0) & (np.abs(im) <= tol)).sum(axis=1)
    bidx = np.where(nonhyp, 0, 1 - 2 * (n_pos_real % 2)).astype(np.int8)

    cm = np.abs(im) > tol
    rows = np.arange(re.shape[0])
    pick = np.where(cm, np.abs(re), np.inf).argmin(axis=1)
    hopf = np.where(cm.any(axis=1), np.abs(re[rows, pick]) / np.maximum(np.abs(im[rows, pick]), 1e-300), np.nan)

    out.update({"state": np.concatenate(roots, axis=0), "charpoly": charpoly_from_eigenvalues(ev),
                "stab": stab, "bidx": bidx, "hopf": hopf.astype(np.float32),
                "zeroeig": (np.abs(ev).min(axis=1) / rho).astype(np.float32),
                "resid": resid.astype(np.float32)})
    out["bsum"] = np.bincount(did_np, weights=bidx, minlength=B).astype(np.int64)
    bad = np.bincount(did_np, weights=nonhyp.astype(np.float64), minlength=B) > 0
    out["cons"] = (out["bsum"] == 1) & ~bad
    return out


def split_properties(pr):
    cuts = np.cumsum(pr["counts"])[:-1]
    cols = {f: np.split(pr[f], cuts) for f in FIELDS}
    return [{f: cols[f][i] for f in FIELDS} for i in range(pr["counts"].shape[0])]


# ---------------------------------------------------------------------------
# 5. Draw solver
# ---------------------------------------------------------------------------
def solve_draws(par, scfg, n, gen, device, warm=None):
    """All fixed points of B draws with gene count n. Round 0: corners, seeds / 2 random seeds and
    the optional warm points; round 1: seeds / 2 fresh seeds; round r >= 2: seeds / 2 * 2**(r - 1).
    Unfinished draws continue until `rounds`. Returns counts, bsum, cons, xmax, the flat per-point
    FIELDS ordered by draw, seed_ok (converged share of round-0 seeds) and rounds_used."""
    p = prepare_params(par, scfg.eps_box, device)
    B, N = p["P"].shape
    xmax_np = p["xmax"].cpu().numpy()
    warm_t = pad_warm(warm, xmax_np, device) if warm is not None else None
    roots = [np.zeros((0, N)) for _ in range(B)]
    store = [None] * B
    bsum = np.zeros(B, np.int64)
    cons = np.zeros(B, dtype=bool)
    active = np.arange(B)
    seed_ok = 0.0
    min_rounds = 2 if scfg.confirm else 1
    for rnd in range(scfg.rounds):
        pa = p if active.size == B else subset(p, torch.as_tensor(active, device=device))
        n_rand = max(scfg.seeds[n - 2] // 2, 8) * 2 ** max(rnd - 1, 0)
        x0 = make_seeds(pa, n_rand, gen, scfg.max_corners if rnd == 0 else 0, warm_t if rnd == 0 else None)
        x, r = newton(x0, pa, scfg.newton_steps, scfg.tol)
        ok = (r < scfg.accept_tol).cpu().numpy()
        if rnd == 0:
            seed_ok = float(ok.mean())
        xs = x.cpu().numpy()
        grew = np.zeros(active.size, dtype=bool)
        for i, b in enumerate(active):
            before = roots[b].shape[0]
            roots[b] = cluster_roots(np.concatenate([roots[b], xs[i][ok[i]]], axis=0))
            grew[i] = roots[b].shape[0] > before
        pr = root_properties([roots[b] for b in active], pa)
        pieces = split_properties(pr)
        for i, b in enumerate(active):
            store[b] = pieces[i]
            bsum[b] = pr["bsum"][i]
            cons[b] = pr["cons"][i]
        active = active[~(pr["cons"] & ~grew & (rnd >= min_rounds - 1))]
        if active.size == 0:
            break
    res = {"counts": np.array([s["bidx"].shape[0] for s in store], dtype=np.int64),
           "bsum": bsum, "cons": cons, "xmax": xmax_np, "seed_ok": seed_ok, "rounds_used": rnd + 1}
    for f in FIELDS:
        res[f] = np.concatenate([s[f] for s in store], axis=0)
    return res


def summarize_solution(res):
    """Per-shard monitoring: draws, mean / max count, certified share, multistable share, class
    shares, converged share of round-0 seeds."""
    n_draws = int(res["counts"].shape[0])
    did = np.repeat(np.arange(n_draws), res["counts"])
    stable = np.isin(res["stab"], (0, 1))
    n_stable = np.bincount(did, weights=stable.astype(np.float64), minlength=n_draws)
    total = max(int(res["stab"].shape[0]), 1)
    return {
        "n_draws": n_draws,
        "mean_fp": float(res["counts"].mean()) if n_draws else 0.0,
        "max_fp": int(res["counts"].max()) if n_draws else 0,
        "certified": float(res["cons"].mean()) if n_draws else 0.0,
        "multistable": float((n_stable >= 2).mean()) if n_draws else 0.0,
        "class_share": [float((res["stab"] == c).sum()) / total for c in range(6)],
        "seed_ok": float(res["seed_ok"]),
    }


# ---------------------------------------------------------------------------
# 6. Independent verification
# ---------------------------------------------------------------------------
def ode_numpy(x, P, Kd, adj, T, nh, F):
    """f [N] and the scale |P R| + K x of one point, independent of model.py."""
    r = (np.maximum(x, 1e-300)[:, None] / T) ** nh
    H = np.where(adj != 0, (F * r + 1.0) / (r + 1.0), 1.0)
    production = P * H.prod(axis=0)
    return production - Kd * x, production + Kd * x


def verify_batch(par, res, scfg, device, max_points=256, seed=0):
    """Raises on the first failed check: numpy residual, analytic vs finite-difference Jacobian,
    points inside the box, Brouwer index = sign of c_n, stored index sums."""
    counts = res["counts"]
    if counts.sum() == 0:
        return
    B, N = par["P"].shape
    did = np.repeat(np.arange(B), counts)
    if np.bincount(did, weights=res["bidx"], minlength=B).astype(np.int64).tolist() != res["bsum"].tolist():
        raise RuntimeError("stored Brouwer sums do not equal the sum of stored indices")
    p = prepare_params(par, scfg.eps_box, device)
    pick = np.random.default_rng(seed).choice(did.shape[0], size=min(max_points, did.shape[0]), replace=False)
    worst_res, worst_jac = 0.0, 0.0
    for i in pick:
        b = int(did[i])
        x = res["state"][i]
        args = (par["P"][b], par["K"][b], par["adj"][b], par["T"][b], par["nh"][b], par["F"][b])
        f, scale = ode_numpy(x, *args)
        worst_res = max(worst_res, float((np.abs(f) / scale).max()))
        if (x > res["xmax"][b] * (1.0 + 1e-9)).any():
            raise RuntimeError("a fixed point lies outside the invariant box")
        xt = torch.as_tensor(x, dtype=torch.float64, device=device).view(1, 1, N)
        gb = subset(p, torch.as_tensor([b], device=device))
        J = hill_jacobian(xt, gb["P"], gb["K"], gb["adj"], gb["T"], gb["nh"], gb["F"])[0, 0].cpu().numpy()
        J_fd = np.zeros((N, N))
        h = 1e-6 * x
        for j in range(N):
            xp, xm = x.copy(), x.copy()
            xp[j] += h[j]
            xm[j] -= h[j]
            J_fd[:, j] = (ode_numpy(xp, *args)[0] - ode_numpy(xm, *args)[0]) / (2.0 * h[j])
        # truncation (1e-5 of the entry) plus the roundoff of the two evaluations, ~ eps * scale_i / h_j
        bound = 1e-5 * np.abs(J) + 64.0 * np.finfo(np.float64).eps * scale[:, None] / h[None, :]
        worst_jac = max(worst_jac, float((np.abs(J - J_fd) / bound).max()))
        if res["stab"][i] != 5 and np.sign(res["charpoly"][i, -1]) != res["bidx"][i]:
            raise RuntimeError("Brouwer index disagrees with the sign of c_n")
    if worst_res > 1e-8:
        raise RuntimeError(f"fixed-point residual {worst_res:.2e} exceeds 1e-8")
    if worst_jac > 1.0:
        raise RuntimeError(f"analytic Jacobian exceeds the finite-difference error bound by a factor {worst_jac:.2e}")
