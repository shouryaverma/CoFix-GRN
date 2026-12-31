"""Datasets: unified SCC corpora (Corpus A, active forced-frame SCC caches, and the whole-network
Corpus W baseline) plus composition datasets of whole GRNs.

Graph tensors are dense and indexed [source, target]: adj (+1 / -1, 0 = no edge); T, nh, F (1 where
there is no edge); P, K, xmax per gene; fp_* fixed-point targets padded to the batch maximum.
"""
import glob
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Sampler, WeightedRandomSampler

N_MAX = 10
NUM_STABILITY = 7              # stored codes 0..5; class 6 is unknown
UNKNOWN_STABILITY_CODE = 255
UNKNOWN_STABILITY_CLASS = 6
EPS_BOX = 0.05                 # invariant box: (1 + EPS_BOX) * P / K * prod max(1, F)
SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST = 1, 2, 3


def _loader_kwargs(cfg, collate_fn):
    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, collate_fn=collate_fn,
              pin_memory=torch.cuda.is_available(), persistent_workers=cfg.num_workers > 0)
    if cfg.num_workers > 0:
        kw["prefetch_factor"] = 4
    return kw


def _stability_classes(st):
    st = np.asarray(st, dtype=np.int64)
    st[st == UNKNOWN_STABILITY_CODE] = UNKNOWN_STABILITY_CLASS
    return st


# ---------------------------------------------------------------------------
# 1. Root corpus cache: g_* per graph, e_* per graph edge, s_* per sample, ep_* per sample edge,
#    fp_* per fixed point; pointer arrays index into the group they name
# ---------------------------------------------------------------------------
ROOT_SHARD_GLOB = "shard_[0-9][0-9][0-9][0-9].npz"
ROOT_GROUPS = ("g", "e", "s", "ep", "fp")
ROOT_POINTERS = {"g_edge_ptr": "e", "s_graph": "g", "s_ep_ptr": "ep", "s_fp_ptr": "fp"}
ROOT_REPORT_KEYS = ("g_n", "s_graph", "s_n_fp", "s_cons", "s_phase", "fp_state")
ROOT_KEYS = (
    "g_n", "g_n_edges", "g_pos_fb", "g_split", "g_edge_ptr",
    "e_src", "e_tgt", "e_sgn",
    "s_graph", "s_P", "s_K", "s_xmax", "s_n_fp", "s_cons", "s_phase", "s_ep_ptr", "s_fp_ptr",
    "ep_T", "ep_nh", "ep_F",
    "fp_state", "fp_charpoly", "fp_stab",
)


def report_root_cache(out, max_fp):
    n_fp = np.asarray(out["s_n_fp"])
    g_n = np.asarray(out["g_n"])[np.asarray(out["s_graph"])]
    cons = np.asarray(out["s_cons"])
    phase = np.asarray(out["s_phase"])
    print(f"graphs {out['g_n'].shape[0]}  samples {n_fp.shape[0]}  fp rows {out['fp_state'].shape[0]}")
    print(f"Brouwer-certified {100.0 * cons.mean():.1f}%  zero fixed points {100.0 * (n_fp == 0).mean():.2f}%")
    for n in range(2, N_MAX + 1):
        m = g_n == n
        if m.any():
            print(f"  n={n:2d}: {int(m.sum()):9d} samples | certified {100.0 * cons[m].mean():6.1f}% "
                  f"| mean n_fp {n_fp[m].mean():.2f}")
    pct = np.percentile(n_fp, [50, 90, 99, 99.9])
    print(f"n_fp percentiles 50/90/99/99.9: {pct[0]:.0f} / {pct[1]:.0f} / {pct[2]:.0f} / {pct[3]:.0f}"
          f"  max {n_fp.max()} | dropped at max_fp={max_fp}: {100.0 * (n_fp > max_fp).mean():.2f}%")
    for ph, name in enumerate(("broad", "switch", "boundary")):
        m = phase == ph
        if m.any():
            print(f"  phase {ph} ({name}): {int(m.sum())} samples | mean n_fp {n_fp[m].mean():.2f}"
                  f" | certified {100.0 * cons[m].mean():.1f}%")


def ode_residual_numpy(x, P, Kd, xmax, adj, T, nh, F):
    """f_i / (K_i xmax_i) of points x [K, N] of one graph, independent of model.py."""
    logr = nh[None] * (np.log(np.maximum(x, 1e-30))[:, :, None] - np.log(T)[None])
    zero = np.zeros_like(logr)
    log_h = np.logaddexp(np.log(F)[None] + logr, zero) - np.logaddexp(logr, zero)
    prod = np.exp((log_h * (adj != 0)[None]).sum(axis=1))
    return (P[None] * prod - Kd[None] * x) / (Kd * xmax)[None]


def check_root_cache(cache_dir):
    """Every pointer lands in its group and every block tiles its array; raises on the first problem."""
    a = open_root_cache(cache_dir)
    s_graph = np.asarray(a["s_graph"]).astype(np.int64)
    if s_graph.min() < 0 or s_graph.max() >= a["g_n"].shape[0]:
        raise RuntimeError("s_graph points outside the graph array")

    def tiles(ptr, length, total, name):
        ptr = np.asarray(ptr).astype(np.int64)
        if ptr[0] != 0 or not np.array_equal(ptr[1:], (ptr + length)[:-1]) or ptr[-1] + length[-1] != total:
            raise RuntimeError(f"{name} blocks do not tile their array")

    n_edges = np.asarray(a["g_n_edges"]).astype(np.int64)
    tiles(a["g_edge_ptr"], n_edges, a["e_src"].shape[0], "edge")
    tiles(a["s_ep_ptr"], n_edges[s_graph], a["ep_T"].shape[0], "edge-parameter")
    tiles(a["s_fp_ptr"], np.asarray(a["s_n_fp"]).astype(np.int64), a["fp_state"].shape[0], "fixed-point")
    split = np.asarray(a["g_split"])
    for code in (SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST):
        if not (split == code).any():
            raise RuntimeError(f"split {code} contains no graphs")
    if int(np.asarray(a["e_src"]).max()) >= N_MAX or int(np.asarray(a["e_tgt"]).max()) >= N_MAX:
        raise RuntimeError("edge endpoint outside N_MAX")
    print("structure: pointers tile every array, all three splits are populated")


def verify_root_cache(cache_dir, n_check=2000, seed=0):
    """Label residuals, box violations and certification flags of a random subset of samples."""
    a = open_root_cache(cache_dir)
    n_fp = np.asarray(a["s_n_fp"])
    cand = np.nonzero(n_fp >= 1)[0]
    pick = np.random.default_rng(seed).choice(cand, size=min(n_check, cand.size), replace=False)
    bidx = np.load(os.path.join(cache_dir, "fp_bidx.npy"), mmap_mode="r")
    worst, outside, total, flag_mismatch = [], 0, 0, 0
    for s in pick:
        k = int(n_fp[s])
        d = load_sample(a, int(s), k)
        n = d["n"]
        x = d["fp_state"][:k, :n].astype(np.float64)
        xmax = d["xmax"][:n].astype(np.float64)
        r = ode_residual_numpy(x, d["P"][:n].astype(np.float64), d["K"][:n].astype(np.float64), xmax,
                               d["adj"][:n, :n], d["T"][:n, :n].astype(np.float64),
                               d["nh"][:n, :n].astype(np.float64), d["F"][:n, :n].astype(np.float64))
        worst.append(np.abs(r).max(axis=1))
        outside += int((x > xmax * (1.0 + 1e-6)).any(axis=1).sum())
        total += k
        f0 = int(a["s_fp_ptr"][s])
        flag_mismatch += int((int(np.asarray(bidx[f0:f0 + k]).sum()) == 1) != bool(a["s_cons"][s]))
    w = np.concatenate(worst)
    print(f"verify: {pick.size} samples, {total} fixed points | |residual| median {np.median(w):.2e}"
          f"  p99 {np.percentile(w, 99):.2e}  max {w.max():.2e} | outside box {outside}"
          f" | certified flag differs from index sum in {flag_mismatch} samples")
    if np.median(w) > 1e-4 or outside > 0:
        raise RuntimeError("cache labels are not fixed points of the stored parameters")


def build_root_cache(corpus_dir, cache_dir, max_fp):
    """Merge the generator's shards into one memory-mapped array per key, then verify."""
    shards = sorted(glob.glob(os.path.join(corpus_dir, "shards", ROOT_SHARD_GLOB)))
    if not shards:
        raise FileNotFoundError(f"no shards under {corpus_dir}/shards")
    os.makedirs(cache_dir, exist_ok=True)
    sizes = []
    for path in shards:
        with np.load(path) as z:
            sizes.append(z["_sizes"])
    totals = {g: int(sum(s[j] for s in sizes)) for j, g in enumerate(ROOT_GROUPS)}
    out = {}
    with np.load(shards[0]) as first:
        for k in first.files:
            if k == "_sizes":
                continue
            arr = first[k]
            out[k] = np.lib.format.open_memmap(os.path.join(cache_dir, k + ".npy"), mode="w+",
                                               dtype=arr.dtype, shape=(totals[k.split("_")[0]],) + arr.shape[1:])
    pos = {g: 0 for g in ROOT_GROUPS}
    for i, path in enumerate(shards):
        with np.load(path) as z:
            for k in out:
                v = z[k]
                if k in ROOT_POINTERS:
                    v = v + pos[ROOT_POINTERS[k]]
                g = k.split("_")[0]
                out[k][pos[g]:pos[g] + v.shape[0]] = v
        for j, g in enumerate(ROOT_GROUPS):
            pos[g] += int(sizes[i][j])
        if (i + 1) % 20 == 0 or i + 1 == len(shards):
            print(f"merged {i + 1}/{len(shards)} shards", flush=True)
    for v in out.values():
        v.flush()
    del out
    with open(os.path.join(cache_dir, "meta.json"), "w") as fh:
        json.dump({"n_shards": len(shards), **totals}, fh)
    report_root_cache({k: np.load(os.path.join(cache_dir, k + ".npy"), mmap_mode="r")
                       for k in ROOT_REPORT_KEYS}, max_fp)
    check_root_cache(cache_dir)
    verify_root_cache(cache_dir)


# ---------------------------------------------------------------------------
# 2. Root corpus dataset (several caches: comma-separated cache_dir, equal share each)
# ---------------------------------------------------------------------------
def open_root_cache(cache_dir):
    return {k: np.load(os.path.join(cache_dir, k + ".npy"), mmap_mode="r") for k in ROOT_KEYS}


def load_sample(a, s, max_fp):
    """One sample as padded numpy arrays; requires n_fp(s) <= max_fp."""
    g = int(a["s_graph"][s])
    n = int(a["g_n"][g])
    ne = int(a["g_n_edges"][g])
    e0 = int(a["g_edge_ptr"][g])
    p0 = int(a["s_ep_ptr"][s])
    f0 = int(a["s_fp_ptr"][s])
    k = int(a["s_n_fp"][s])
    P, Kd, xmax = np.ones(N_MAX, np.float32), np.ones(N_MAX, np.float32), np.ones(N_MAX, np.float32)
    P[:n] = a["s_P"][s, :n]
    Kd[:n] = a["s_K"][s, :n]
    xmax[:n] = a["s_xmax"][s, :n]
    src = np.asarray(a["e_src"][e0:e0 + ne], dtype=np.int64)
    tgt = np.asarray(a["e_tgt"][e0:e0 + ne], dtype=np.int64)
    adj = np.zeros((N_MAX, N_MAX), np.float32)
    T, nh, fold = (np.ones((N_MAX, N_MAX), np.float32) for _ in range(3))
    adj[src, tgt] = a["e_sgn"][e0:e0 + ne]
    T[src, tgt] = a["ep_T"][p0:p0 + ne]
    nh[src, tgt] = a["ep_nh"][p0:p0 + ne]
    fold[src, tgt] = a["ep_F"][p0:p0 + ne]
    fp_state = np.zeros((max_fp, N_MAX), np.float32)
    fp_cp = np.zeros((max_fp, N_MAX), np.float32)
    fp_state[:k, :n] = a["fp_state"][f0:f0 + k, :n]
    fp_cp[:k, :n] = np.nan_to_num(a["fp_charpoly"][f0:f0 + k, :n])
    fp_stab = np.full(max_fp, -1, np.int64)
    fp_stab[:k] = _stability_classes(a["fp_stab"][f0:f0 + k])
    return {
        "n": n, "k": k,
        "P": np.nan_to_num(P, nan=1.0), "K": np.nan_to_num(Kd, nan=1.0), "xmax": np.nan_to_num(xmax, nan=1.0),
        "adj": adj, "T": T, "nh": nh, "F": fold,
        "fp_state": fp_state, "fp_charpoly": fp_cp, "fp_stab": fp_stab,
        "has_pos_fb": bool(a["g_pos_fb"][g]), "consistent": bool(a["s_cons"][s]), "phase": int(a["s_phase"][s]),
    }


class RootDataset(Dataset):
    """Samples of one split with 1 <= n_fp <= max_fp."""

    def __init__(self, cache_dir, split, max_fp, max_samples=0, seed=0):
        self.cache_dir = cache_dir
        self.max_fp = max_fp
        a = open_root_cache(cache_dir)
        s_graph = np.asarray(a["s_graph"])
        n_fp = np.asarray(a["s_n_fp"])
        keep = (np.asarray(a["g_split"])[s_graph] == split) & (n_fp >= 1) & (n_fp <= max_fp)
        index = np.nonzero(keep)[0]
        if max_samples > 0 and index.shape[0] > max_samples:
            index = np.sort(np.random.default_rng(seed).choice(index, size=max_samples, replace=False))
        self.index = index
        self.sample_n = np.asarray(a["g_n"])[s_graph[index]].astype(np.int64)
        self.sample_cons = np.asarray(a["s_cons"])[index]
        self.sample_nfp = n_fp[index].astype(np.int64)
        self.sample_cache = np.zeros(index.shape[0], dtype=np.int64)
        self._a = None    # memmaps are opened inside each worker

    def __len__(self):
        return int(self.index.shape[0])

    def __getitem__(self, i):
        if self._a is None:
            self._a = open_root_cache(self.cache_dir)
        item = load_sample(self._a, int(self.index[i]), self.max_fp)
        item["idx"] = int(i)
        return item


class CacheUnion(ConcatDataset):
    def __init__(self, parts):
        super().__init__(parts)
        self.sample_n = np.concatenate([p.sample_n for p in parts])
        self.sample_cons = np.concatenate([p.sample_cons for p in parts])
        self.sample_nfp = np.concatenate([p.sample_nfp for p in parts])
        self.sample_cache = np.concatenate([np.full(len(p), i, dtype=np.int64) for i, p in enumerate(parts)])

    def __getitem__(self, i):
        item = super().__getitem__(i)
        item["idx"] = int(i if i >= 0 else len(self) + i)
        return item


def collate_root(batch):
    n = torch.tensor([b["n"] for b in batch], dtype=torch.long)
    k = torch.tensor([b["k"] for b in batch], dtype=torch.long)
    nb, kt = int(n.max()), int(k.max())

    def stack(key):
        return torch.from_numpy(np.stack([b[key] for b in batch]))

    out = {
        "idx": torch.tensor([b.get("idx", -1) for b in batch], dtype=torch.long),
        "n": n, "k": k,
        "phase": torch.tensor([b["phase"] for b in batch], dtype=torch.long),
        "P": stack("P")[:, :nb].contiguous(),
        "K": stack("K")[:, :nb].contiguous(),
        "xmax": stack("xmax")[:, :nb].contiguous(),
        "adj": stack("adj")[:, :nb, :nb].contiguous(),
        "T": stack("T")[:, :nb, :nb].contiguous(),
        "nh": stack("nh")[:, :nb, :nb].contiguous(),
        "F": stack("F")[:, :nb, :nb].contiguous(),
        "fp_state": stack("fp_state")[:, :kt, :nb].contiguous(),
        "fp_charpoly": stack("fp_charpoly")[:, :kt, :nb].contiguous(),
        "fp_stab": stack("fp_stab")[:, :kt].contiguous(),
        "has_pos_fb": torch.tensor([b["has_pos_fb"] for b in batch], dtype=torch.bool),
        "consistent": torch.tensor([b["consistent"] for b in batch], dtype=torch.bool),
    }
    out["node_mask"] = torch.arange(nb).unsqueeze(0) < n.unsqueeze(1)
    out["fp_mask"] = torch.arange(kt).unsqueeze(0) < k.unsqueeze(1)
    return out


def sampler_weights(ds, cfg):
    """count(n) ** -sampler_power (times n_fp ** sampler_kpower) within each cache, every cache
    normalised to the same total (or scaled by comma-separated cfg.cache_weights if set)."""
    w = np.zeros(len(ds), dtype=np.float64)
    caches = np.unique(ds.sample_cache)
    cw_str = getattr(cfg, "cache_weights", "")
    cw = None
    if cw_str:
        cw = np.asarray([float(x) for x in cw_str.split(",") if x.strip()], dtype=np.float64)
        if cw.size != caches.size or np.any(cw <= 0.0):
            raise ValueError(f"cache_weights {cw_str!r} must provide {caches.size} positive weights")
        cw = cw / float(cw.sum())
    for idx, c in enumerate(caches):
        m = ds.sample_cache == c
        n = ds.sample_n[m]
        wc = np.bincount(n)[n].astype(np.float64) ** (-cfg.sampler_power)
        if cfg.sampler_kpower > 0.0:
            wc *= ds.sample_nfp[m].astype(np.float64) ** cfg.sampler_kpower
        wc = wc / wc.sum()
        w[m] = wc if cw is None else wc * cw[idx]
    return w


class InfoBatchSampler(Sampler):
    """Importance-weighted InfoBatch sampler (ICLR 2024 Oral): prunes below-mean-loss samples
    independently with probability prune_ratio during the first delta fraction of epochs, rescaling
    surviving easy samples by 1 / (1 - prune_ratio) and shrinking epoch draws by surviving base-weight
    mass so the epoch-integrated weighted gradient is mathematically unbiased."""

    def __init__(self, base_weights, num_samples, batch_size, epochs, prune_ratio=0.5, delta=0.875, seed=0):
        w = np.asarray(base_weights, dtype=np.float64)
        if w.ndim != 1 or w.size == 0 or np.any(w < 0) or float(w.sum()) <= 0.0:
            raise ValueError("base_weights must be a non-empty 1D non-negative array with positive sum")
        if not (0.0 <= prune_ratio < 1.0):
            raise ValueError("prune_ratio must lie in [0, 1)")
        if not (0.0 <= delta <= 1.0):
            raise ValueError("delta must lie in [0, 1]")
        self.base_weights = w / float(w.sum())
        self.n = int(w.size)
        self.num_samples = int(num_samples)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.prune_ratio = float(prune_ratio)
        self.delta = float(delta)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.scores = np.full(self.n, np.nan, dtype=np.float32)
        self.loss_weights = np.ones(self.n, dtype=np.float32)
        self.epoch = 0
        self.keep_frac = 1.0
        self._indices = np.empty(0, dtype=np.int64)
        self._len = (max(self.batch_size, self.num_samples) // self.batch_size) * self.batch_size

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        finite = np.isfinite(self.scores)
        if self.prune_ratio <= 0.0 or self.epoch >= int(self.delta * self.epochs) or not finite.any():
            self.loss_weights[:] = 1.0
            self.keep_frac = 1.0
            surv_idx = np.arange(self.n, dtype=np.int64)
            probs = self.base_weights
        else:
            mean_score = float(np.nanmean(self.scores))
            easy = finite & (self.scores < mean_score)
            keep_prob = 1.0 - self.prune_ratio
            surv = np.ones(self.n, dtype=bool)
            if easy.any():
                easy_idx = np.nonzero(easy)[0]
                surv[easy_idx] = self.rng.random(easy_idx.size) < keep_prob
            keep_frac = float(self.base_weights[surv].sum())
            if keep_frac <= 0.0:
                surv[:] = True
                keep_frac = 1.0
                self.loss_weights[:] = 1.0
            else:
                self.loss_weights[:] = 1.0
                self.loss_weights[easy & surv] = np.float32(1.0 / keep_prob)
            self.keep_frac = keep_frac
            surv_idx = np.nonzero(surv)[0]
            probs = self.base_weights[surv_idx] / keep_frac
            probs = probs / float(probs.sum())
        m = (max(self.batch_size, int(round(self.num_samples * self.keep_frac))) // self.batch_size) * self.batch_size
        self._indices = self.rng.choice(surv_idx, size=m, replace=True, p=probs)
        self._len = int(self._indices.size)
        return self.keep_frac

    def __iter__(self):
        if self._indices.size == 0:
            self.set_epoch(self.epoch)
        return iter(self._indices.tolist())

    def __len__(self):
        return self._len

    def update_scores(self, idx_np, loss_np):
        idx = np.asarray(idx_np, dtype=np.int64)
        loss = np.asarray(loss_np, dtype=np.float32)
        ok = (idx >= 0) & (idx < self.n) & np.isfinite(loss)
        if ok.any():
            self.scores[idx[ok]] = loss[ok]

    def batch_weights(self, idx_tensor):
        idx = idx_tensor.detach().cpu().numpy().astype(np.int64)
        return torch.from_numpy(self.loss_weights[idx].copy())

    def state_dict(self):
        return {
            "scores": self.scores.copy(),
            "loss_weights": self.loss_weights.copy(),
            "epoch": self.epoch,
            "keep_frac": self.keep_frac,
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state):
        scores = np.asarray(state["scores"], dtype=np.float32)
        weights = np.asarray(state["loss_weights"], dtype=np.float32)
        if scores.shape != (self.n,) or weights.shape != (self.n,):
            raise ValueError(f"InfoBatchSampler state shape mismatch: expected ({self.n},), got {scores.shape}")
        self.scores[:] = scores
        self.loss_weights[:] = weights
        self.epoch = int(state["epoch"])
        self.keep_frac = float(state.get("keep_frac", 1.0))
        if "rng_state" in state:
            self.rng.bit_generator.state = state["rng_state"]


def make_root_loader(cfg, split, train, max_samples=None):
    """Training draws steps_per_epoch * batch_size weighted samples per epoch with replacement."""
    if max_samples is None:
        max_samples = 0 if train else cfg.max_val_samples
    parts = [RootDataset(d, split, cfg.max_fp, max_samples=max_samples, seed=cfg.seed)
             for d in cfg.cache_dir.split(",") if d]
    ds = parts[0] if len(parts) == 1 else CacheUnion(parts)
    kw = _loader_kwargs(cfg, collate_root)
    if train:
        w = sampler_weights(ds, cfg)
        num_samples = cfg.steps_per_epoch * cfg.batch_size
        if getattr(cfg, "infobatch", False):
            sampler = InfoBatchSampler(w, num_samples=num_samples, batch_size=cfg.batch_size, epochs=cfg.epochs,
                                       prune_ratio=cfg.infobatch_ratio, delta=cfg.infobatch_delta, seed=cfg.seed)
        else:
            sampler = WeightedRandomSampler(torch.from_numpy(w), num_samples=num_samples, replacement=True)
        return ds, DataLoader(ds, sampler=sampler, drop_last=True, **kw)
    return ds, DataLoader(ds, shuffle=False, drop_last=False, **kw)


def describe_root(ds, name):
    print(f"[{name}] samples {len(ds)}  certified {100.0 * ds.sample_cons.mean():.1f}%"
          f"  mean n_fp {ds.sample_nfp.mean():.2f}")
    for c in np.unique(ds.sample_cache):
        for n in range(2, N_MAX + 1):
            m = (ds.sample_cache == c) & (ds.sample_n == n)
            if m.any():
                print(f"   cache {c} n={n:2d}: {int(m.sum()):8d} samples | certified "
                      f"{100.0 * ds.sample_cons[m].mean():5.1f}% | mean n_fp {ds.sample_nfp[m].mean():.2f}")


# ---------------------------------------------------------------------------
# 3. Composition datasets: one directory of .npy files per dataset
#    per case: adj, P, K, T, nh, F, n_fp, fp_ptr (running sum of n_fp), optional n_cert, source
#    per fixed point: fp_state [M, n], fp_stab [M] (solver stability class)
# ---------------------------------------------------------------------------
CASE_KEYS = ("adj", "P", "K", "T", "nh", "F")
OPTIONAL_CASE_KEYS = ("n_cert", "source")
FP_KEYS = ("fp_state", "fp_stab")


def _starts(n_fp):
    n = np.asarray(n_fp, dtype=np.int64)
    if n.size == 0:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate([[0], np.cumsum(n)[:-1]]).astype(np.int64)


def load_composition(path):
    """Composition dataset; checks that every per-case array has one row per case and that the
    pointers tile the fixed-point arrays."""
    d = Path(path)
    ds = {}
    for k in CASE_KEYS + ("n_fp", "fp_ptr") + FP_KEYS:
        f = d / f"{k}.npy"
        if not f.exists():
            raise FileNotFoundError(f"{d}: missing {k}.npy")
        ds[k] = np.load(f)
    for k in OPTIONAL_CASE_KEYS:
        if (d / f"{k}.npy").exists():
            ds[k] = np.load(d / f"{k}.npy")
    cases = int(ds["n_fp"].shape[0])
    for k in CASE_KEYS + tuple(k for k in OPTIONAL_CASE_KEYS if k in ds):
        if ds[k].shape[0] != cases:
            raise RuntimeError(f"{d}: {k}.npy has {ds[k].shape[0]} rows for {cases} cases")
    if not np.array_equal(ds["fp_ptr"].astype(np.int64), _starts(ds["n_fp"])):
        raise RuntimeError(f"{d}: fp_ptr is not the running sum of n_fp")
    total = int(ds["n_fp"].astype(np.int64).sum())
    for k in FP_KEYS:
        if ds[k].shape[0] != total:
            raise RuntimeError(f"{d}: {k}.npy has {ds[k].shape[0]} rows for {total} fixed points")
    ds["fp_ptr"] = ds["fp_ptr"].astype(np.int64)
    return ds


def n_cases(ds):
    return int(ds["n_fp"].shape[0])


def case_fixed_points(ds, i):
    """(fp_state [k, n], fp_stab [k]) of case i."""
    a = int(ds["fp_ptr"][i])
    return ds["fp_state"][a:a + int(ds["n_fp"][i])], ds["fp_stab"][a:a + int(ds["n_fp"][i])]


def save_composition(path, ds, meta=None):
    d = Path(path)
    d.mkdir(parents=True, exist_ok=True)
    n_fp = np.asarray(ds["n_fp"], dtype=np.int32)
    total = int(n_fp.astype(np.int64).sum())
    for k in FP_KEYS:
        if ds[k].shape[0] != total:
            raise ValueError(f"{k} has {ds[k].shape[0]} rows for {total} fixed points")
    for k in CASE_KEYS:
        np.save(d / f"{k}.npy", ds[k])
    np.save(d / "n_fp.npy", n_fp)
    np.save(d / "fp_ptr.npy", _starts(n_fp))
    np.save(d / "fp_state.npy", ds["fp_state"])
    np.save(d / "fp_stab.npy", np.asarray(ds["fp_stab"], dtype=np.uint8))
    if "n_cert" in ds:
        np.save(d / "n_cert.npy", np.asarray(ds["n_cert"], dtype=np.uint8))
    if "source" in ds:
        np.save(d / "source.npy", np.asarray(ds["source"], dtype=np.int64))
    if meta is not None:
        with open(d / "meta.json", "w") as fh:
            json.dump(meta, fh, indent=2)
