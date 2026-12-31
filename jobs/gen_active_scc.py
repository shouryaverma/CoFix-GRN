"""GPU-accelerated Physics-Residual Power-SBAL active dataset generator for SCCNet (n=2..8).

Draws topologies strictly from SPLIT_TRAIN ONLY:
  - n in {3, 4, 5, 6}: work/full/corpusA/cache (g_split == SPLIT_TRAIN)
  - n in {7, 8}: --extra_topo work/large_scc/topologies_n7_10.npz (t_split == SPLIT_TRAIN)
  - Hard safety guard: refuses n >= 9 so n=9, 10 remain strictly unseen SCC sizes.

Supports single-model or comma-separated multi-seed ensemble scoring (--active_ckpt ck0,ck1,ck2)
combining hill_residual, ensemble odd-count entropy, explicit epistemic disagreement (count JSD +
expected-k std), optional Brouwer parity violation (only for n <= --brouwer_max_n), and the
non-hyperbolic/overflow tractability guard.

Solves selected draws in vectorized float64 GPU batches via solver.solve_draws and optionally
appends a shared SPLIT_VAL slice (both n=2..6 from --val_cache and n=7,8 from --extra_topo's
SPLIT_VAL topologies) so active and random caches share an identical held-out validation split.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data import (EPS_BOX, N_MAX, ROOT_REPORT_KEYS, SPLIT_TRAIN, SPLIT_VAL,
                  open_root_cache, report_root_cache, verify_root_cache)
from generate import HILL_WEIGHTS, quantize, sample_params
from model import (decode_charpoly, decode_position, decode_slots, graph_rate_scale, hill_residual,
                   load_scc_net)
from solver import SolverConfig, solve_draws
import topology


def _apply_random_forcing(par, rng, forced_frac=0.5, fanin2_frac=0.3):
    """Apply realistic upstream Hill forcing u to P on forced_frac of draws."""
    B, N = par["P"].shape
    out = {k: v.copy() for k, v in par.items()}
    idx = np.nonzero(rng.random(B) < forced_frac)[0]
    if idx.size == 0:
        return out
    u = np.ones((idx.size, N), dtype=np.float64)
    n_parents = np.where(rng.random(idx.size) < fanin2_frac, 2, 1)
    for p_step in range(2):
        active = np.nonzero(n_parents > p_step)[0]
        if active.size == 0:
            break
        k_edges = rng.integers(1, min(3, N) + 1, size=active.size)
        for j in range(min(3, N)):
            m = active[k_edges > j]
            if m.size == 0:
                continue
            tgt = rng.integers(0, N, size=m.size)
            is_act = rng.random(m.size) < 0.5
            F_e = np.where(
                is_act,
                np.exp(rng.uniform(math.log(10.0), math.log(100.0), size=m.size)),
                np.exp(rng.uniform(math.log(0.01), math.log(0.2), size=m.size)),
            )
            nh_e = rng.choice(5, size=m.size, p=HILL_WEIGHTS[1]) + 1.0
            log_r = np.clip(nh_e * rng.uniform(-1.5, 1.5, size=m.size) * math.log(10.0), -50.0, 50.0)
            r = np.exp(log_r)
            u[m, tgt] *= (F_e * r + 1.0) / (r + 1.0)
    out["P"][idx] = np.clip(out["P"][idx] * u, 1e-5, 1e5)
    return quantize(out)


def _compute_xmax(par):
    gain = np.where(par["adj"] != 0, np.maximum(par["F"], 1.0), 1.0).prod(axis=1)
    return np.maximum((1.0 + EPS_BOX) * par["P"] / np.maximum(par["K"], 1e-6) * gain, 1e-6)


@torch.no_grad()
def _score_candidates(par, has_pos_fb, models, device, score_batch=512, use_brouwer=True):
    """Physics-Residual + Ensemble Epistemic Power-SBAL score per candidate draw."""
    M, n = par["P"].shape
    xmax = _compute_xmax(par).astype(np.float32)
    P32 = par["P"].astype(np.float32)
    K32 = par["K"].astype(np.float32)
    adj32 = par["adj"].astype(np.float32)
    T32 = par["T"].astype(np.float32)
    nh32 = par["nh"].astype(np.float32)
    F32 = par["F"].astype(np.float32)
    pos_fb = np.asarray(has_pos_fb, dtype=bool)
    scores = np.zeros(M, dtype=np.float32)
    amp_ok = device.type == "cuda"
    n_models = len(models)

    for s0 in range(0, M, score_batch):
        s1 = min(s0 + score_batch, M)
        B = s1 - s0
        batch = {
            "n": torch.full((B,), n, dtype=torch.long, device=device),
            "P": torch.from_numpy(P32[s0:s1]).to(device, non_blocking=True),
            "K": torch.from_numpy(K32[s0:s1]).to(device, non_blocking=True),
            "xmax": torch.from_numpy(xmax[s0:s1]).to(device, non_blocking=True),
            "adj": torch.from_numpy(adj32[s0:s1]).to(device, non_blocking=True),
            "T": torch.from_numpy(T32[s0:s1]).to(device, non_blocking=True),
            "nh": torch.from_numpy(nh32[s0:s1]).to(device, non_blocking=True),
            "F": torch.from_numpy(F32[s0:s1]).to(device, non_blocking=True),
            "has_pos_fb": torch.from_numpy(pos_fb[s0:s1]).to(device, non_blocking=True),
            "node_mask": torch.ones((B, n), dtype=torch.bool, device=device),
        }
        rate = graph_rate_scale(batch["K"], batch["node_mask"].float()) if use_brouwer else None

        res_terms, p_odds, h_odds, k_exps, b_terms, nonhyps, overflows = [], [], [], [], [], [], []
        for mdl in models:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
                out = mdl(batch)
            exist_p = torch.sigmoid(out["exist_logit"].float())
            pred_mask = decode_slots(out).float()
            empty = pred_mask.sum(1) < 0.5
            if empty.any():
                pred_mask = torch.where(empty.unsqueeze(1), exist_p, pred_mask)
            x = decode_position(out["pos"].float(), batch["xmax"].unsqueeze(1))
            res = hill_residual(x, batch["P"], batch["K"], batch["xmax"], batch["adj"],
                                batch["T"], batch["nh"], batch["F"]).abs().mean(dim=-1)
            res_slot = (res * pred_mask).sum(1) / pred_mask.sum(1).clamp_min(1.0)
            res_terms.append(torch.log1p(res_slot / 0.05))

            p_odd = torch.softmax(out["count_logit"].float()[:, 1::2], dim=-1)
            p_odds.append(p_odd)
            h_odds.append(-(p_odd * p_odd.clamp_min(1e-12).log()).sum(-1))
            k_exps.append(exist_p.sum(1))

            if use_brouwer:
                c_n = decode_charpoly(out["charpoly"].float()[..., :n], rate)[..., n - 1]
                bsum = (torch.sign(c_n) * pred_mask).sum(1)
                b_terms.append((bsum != 1).float())

            p_nonhyp = torch.softmax(out["stab_logit"].float(), dim=-1)[..., 5]
            nonhyps.append((p_nonhyp * pred_mask).amax(dim=1))
            overflows.append(p_odd[:, -1])

        res_term = torch.stack(res_terms, dim=0).mean(dim=0)
        p_odd_mean = torch.stack(p_odds, dim=0).mean(dim=0)
        ent_term = -(p_odd_mean * p_odd_mean.clamp_min(1e-12).log()).sum(-1)

        if n_models >= 2:
            # BALD / Jensen-Shannon count disagreement + expected-k std across ensemble members
            js_count = (ent_term - torch.stack(h_odds, dim=0).mean(dim=0)).clamp_min(0.0)
            std_k = torch.stack(k_exps, dim=0).std(dim=0, unbiased=False)
            disagree_term = 2.0 * js_count + 0.25 * std_k
        else:
            disagree_term = 0.0

        brouwer_term = torch.stack(b_terms, dim=0).mean(dim=0) if use_brouwer else 0.0
        max_nonhyp = torch.stack(nonhyps, dim=0).mean(dim=0)
        p_overflow = torch.stack(overflows, dim=0).mean(dim=0)
        tractable = (1.0 - max_nonhyp).clamp(0.1, 1.0) * (1.0 - 0.5 * p_overflow).clamp(0.5, 1.0)

        sc = tractable * (res_term + ent_term + disagree_term + 0.5 * brouwer_term)
        sc = torch.where(torch.isfinite(sc), sc, torch.zeros_like(sc))
        scores[s0:s1] = sc.float().cpu().numpy()
    return scores


def _select_power_sbal(scores, n_pick, beta, uniform_frac, rng):
    M = scores.size
    n_unif = min(n_pick, max(0, int(round(uniform_frac * n_pick))))
    unif_idx = rng.choice(M, size=n_unif, replace=False) if n_unif > 0 else np.empty(0, dtype=np.int64)
    rem_mask = np.ones(M, dtype=bool)
    rem_mask[unif_idx] = False
    rem_idx = np.nonzero(rem_mask)[0]
    n_sbal = n_pick - n_unif
    if n_sbal > 0:
        u = np.clip(rng.random(rem_idx.size), 1e-12, 1.0 - 1e-12)
        g = -np.log(-np.log(u))
        key = np.log(np.maximum(scores[rem_idx].astype(np.float64), 0.0) + 1e-6) + g / max(float(beta), 1e-6)
        top = np.argpartition(key, -n_sbal)[-n_sbal:]
        sbal_idx = rem_idx[top]
        sel = np.concatenate([unif_idx, sbal_idx])
    else:
        sel = unif_idx
    rng.shuffle(sel)
    return sel.astype(np.int64)


def _copy_val_split(val_cache_dir, max_val=15000, seed=0):
    """Extract a fixed SPLIT_VAL subset from an existing RootCache so active/random share val."""
    a = open_root_cache(val_cache_dir)
    s_graph = np.asarray(a["s_graph"], dtype=np.int64)
    g_split = np.asarray(a["g_split"])
    s_nfp = np.asarray(a["s_n_fp"], dtype=np.int64)
    keep = (g_split[s_graph] == SPLIT_VAL) & (s_nfp >= 1) & (s_nfp <= 16)
    s_idx = np.nonzero(keep)[0]
    if max_val > 0 and s_idx.size > max_val:
        s_idx = np.sort(np.random.default_rng(seed).choice(s_idx, size=max_val, replace=False))
    uniq_g, new_sg = np.unique(s_graph[s_idx], return_inverse=True)

    g_n = np.asarray(a["g_n"])[uniq_g].astype(np.uint8)
    g_ne = np.asarray(a["g_n_edges"])[uniq_g].astype(np.uint8)
    g_pos = np.asarray(a["g_pos_fb"])[uniq_g].astype(bool)
    g_sp = np.full(uniq_g.size, SPLIT_VAL, dtype=np.uint8)
    old_gep = np.asarray(a["g_edge_ptr"], dtype=np.int64)
    old_esrc = np.asarray(a["e_src"])
    old_etgt = np.asarray(a["e_tgt"])
    old_esgn = np.asarray(a["e_sgn"])

    g_ep = np.zeros(uniq_g.size, dtype=np.int64)
    if uniq_g.size > 1:
        g_ep[1:] = np.cumsum(g_ne[:-1].astype(np.int64))
    esrc_l, etgt_l, esgn_l = [], [], []
    for gid in uniq_g:
        e0, ne = int(old_gep[gid]), int(a["g_n_edges"][gid])
        esrc_l.append(old_esrc[e0:e0 + ne].astype(np.uint8))
        etgt_l.append(old_etgt[e0:e0 + ne].astype(np.uint8))
        esgn_l.append(old_esgn[e0:e0 + ne].astype(np.int8))

    old_sep = np.asarray(a["s_ep_ptr"], dtype=np.int64)
    old_sfp = np.asarray(a["s_fp_ptr"], dtype=np.int64)
    old_T = np.asarray(a["ep_T"]); old_nh = np.asarray(a["ep_nh"]); old_F = np.asarray(a["ep_F"])
    old_x = np.asarray(a["fp_state"]); old_cp = np.asarray(a["fp_charpoly"])
    old_st = np.asarray(a["fp_stab"])
    old_bidx = np.load(os.path.join(val_cache_dir, "fp_bidx.npy"), mmap_mode="r")

    epT_l, epnh_l, epF_l = [], [], []
    fx_l, fcp_l, fst_l, fbi_l = [], [], [], []
    s_ne = g_ne[new_sg].astype(np.int64)
    s_ep = np.zeros(s_idx.size, dtype=np.int64)
    if s_idx.size > 1:
        s_ep[1:] = np.cumsum(s_ne[:-1])
    snfp = s_nfp[s_idx].astype(np.int32)
    s_fp = np.zeros(s_idx.size, dtype=np.int64)
    if s_idx.size > 1:
        s_fp[1:] = np.cumsum(snfp[:-1].astype(np.int64))

    for si in s_idx:
        ne = int(a["g_n_edges"][s_graph[si]])
        p0 = int(old_sep[si])
        epT_l.append(old_T[p0:p0 + ne].astype(np.float32))
        epnh_l.append(old_nh[p0:p0 + ne].astype(np.float32))
        epF_l.append(old_F[p0:p0 + ne].astype(np.float32))
        f0 = int(old_sfp[si]); k = int(s_nfp[si])
        fx_l.append(old_x[f0:f0 + k].astype(np.float32))
        fcp_l.append(old_cp[f0:f0 + k].astype(np.float32))
        fst_l.append(old_st[f0:f0 + k].astype(np.uint8))
        fbi_l.append(np.asarray(old_bidx[f0:f0 + k], dtype=np.int8))

    return {
        "g_n": g_n, "g_n_edges": g_ne, "g_pos_fb": g_pos, "g_split": g_sp, "g_edge_ptr": g_ep,
        "e_src": np.concatenate(esrc_l), "e_tgt": np.concatenate(etgt_l), "e_sgn": np.concatenate(esgn_l),
        "s_graph": new_sg.astype(np.int64),
        "s_P": np.asarray(a["s_P"])[s_idx].astype(np.float32),
        "s_K": np.asarray(a["s_K"])[s_idx].astype(np.float32),
        "s_xmax": np.asarray(a["s_xmax"])[s_idx].astype(np.float32),
        "s_n_fp": snfp, "s_cons": np.asarray(a["s_cons"])[s_idx].astype(bool),
        "s_phase": np.asarray(a["s_phase"])[s_idx].astype(np.uint8),
        "s_ep_ptr": s_ep, "s_fp_ptr": s_fp,
        "ep_T": np.concatenate(epT_l), "ep_nh": np.concatenate(epnh_l), "ep_F": np.concatenate(epF_l),
        "fp_state": np.concatenate(fx_l), "fp_charpoly": np.concatenate(fcp_l),
        "fp_stab": np.concatenate(fst_l), "fp_bidx": np.concatenate(fbi_l),
    }


def _append_root_dict(dst, src):
    g_off = int(dst["g_n"].shape[0])
    e_off = int(dst["e_src"].shape[0])
    ep_off = int(dst["ep_T"].shape[0])
    fp_off = int(dst["fp_state"].shape[0])
    s = {k: v.copy() for k, v in src.items()}
    s["g_edge_ptr"] = s["g_edge_ptr"] + e_off
    s["s_graph"] = s["s_graph"] + g_off
    s["s_ep_ptr"] = s["s_ep_ptr"] + ep_off
    s["s_fp_ptr"] = s["s_fp_ptr"] + fp_off
    for k in dst:
        dst[k] = np.concatenate([dst[k], s[k]], axis=0)
    return dst


class _TopoPool:
    """Unified view over SPLIT_TRAIN (or SPLIT_VAL) topologies from Corpus A (n<=6) and extra_topo (n=7,8)."""

    def __init__(self, corpus_a_cache, extra_topo_path, split_code, requested_ns):
        self.by_n = {}
        self.g_n, self.g_ne, self.g_pos, self.g_sp = [], [], [], []
        self.edges_local = []
        self.esrc, self.etgt, self.esgn = [], [], []
        next_local = 0

        ns_ca = [n for n in requested_ns if n <= 6]
        if ns_ca:
            a = open_root_cache(corpus_a_cache)
            a_gn = np.asarray(a["g_n"])
            a_gsp = np.asarray(a["g_split"])
            a_gpos = np.asarray(a["g_pos_fb"], dtype=bool)
            a_gep = np.asarray(a["g_edge_ptr"], dtype=np.int64)
            a_gne = np.asarray(a["g_n_edges"], dtype=np.int64)
            a_esrc = np.asarray(a["e_src"])
            a_etgt = np.asarray(a["e_tgt"])
            a_esgn = np.asarray(a["e_sgn"])
            for n in sorted(ns_ca):
                gids = np.nonzero((a_gn == n) & (a_gsp == split_code))[0]
                local_ids = []
                for gid in gids:
                    e0, ne = int(a_gep[gid]), int(a_gne[gid])
                    s_arr = a_esrc[e0:e0 + ne].astype(np.uint8)
                    t_arr = a_etgt[e0:e0 + ne].astype(np.uint8)
                    sg_arr = a_esgn[e0:e0 + ne].astype(np.int8)
                    self.g_n.append(n)
                    self.g_ne.append(ne)
                    self.g_pos.append(bool(a_gpos[gid]))
                    self.g_sp.append(split_code)
                    self.edges_local.append((s_arr, t_arr, sg_arr))
                    self.esrc.append(s_arr); self.etgt.append(t_arr); self.esgn.append(sg_arr)
                    local_ids.append(next_local)
                    next_local += 1
                self.by_n[n] = np.asarray(local_ids, dtype=np.int64)

        ns_ex = [n for n in requested_ns if n >= 7]
        if ns_ex:
            if not extra_topo_path:
                raise ValueError(f"Requested n={ns_ex} >= 7 but --extra_topo was not provided")
            topo = topology.load_topologies(extra_topo_path)
            t_n = np.asarray(topo["t_n"])
            t_sp = np.asarray(topo["t_split"])
            t_pos = np.asarray(topo["t_pos"], dtype=bool)
            t_ptr = np.asarray(topo["t_edge_ptr"], dtype=np.int64)
            t_src = np.asarray(topo["t_src"])
            t_tgt = np.asarray(topo["t_tgt"])
            t_sgn = np.asarray(topo["t_sgn"])
            for n in sorted(ns_ex):
                gids = np.nonzero((t_n == n) & (t_sp == split_code))[0]
                if gids.size == 0:
                    raise RuntimeError(f"No topologies for n={n} split={split_code} in {extra_topo_path}")
                local_ids = []
                for gid in gids:
                    e0, e1 = int(t_ptr[gid]), int(t_ptr[gid + 1])
                    ne = e1 - e0
                    s_arr = t_src[e0:e1].astype(np.uint8)
                    t_arr = t_tgt[e0:e1].astype(np.uint8)
                    sg_arr = t_sgn[e0:e1].astype(np.int8)
                    self.g_n.append(n)
                    self.g_ne.append(ne)
                    self.g_pos.append(bool(t_pos[gid]))
                    self.g_sp.append(split_code)
                    self.edges_local.append((s_arr, t_arr, sg_arr))
                    self.esrc.append(s_arr); self.etgt.append(t_arr); self.esgn.append(sg_arr)
                    local_ids.append(next_local)
                    next_local += 1
                self.by_n[n] = np.asarray(local_ids, dtype=np.int64)

        self.g_n = np.asarray(self.g_n, dtype=np.uint8)
        self.g_ne = np.asarray(self.g_ne, dtype=np.uint8)
        self.g_pos = np.asarray(self.g_pos, dtype=bool)
        self.g_sp = np.asarray(self.g_sp, dtype=np.uint8)
        self.g_ep = np.zeros(self.g_n.size, dtype=np.int64)
        if self.g_n.size > 1:
            self.g_ep[1:] = np.cumsum(self.g_ne[:-1].astype(np.int64))
        self.e_src = np.concatenate(self.esrc) if self.esrc else np.empty(0, dtype=np.uint8)
        self.e_tgt = np.concatenate(self.etgt) if self.etgt else np.empty(0, dtype=np.uint8)
        self.e_sgn = np.concatenate(self.esgn) if self.esgn else np.empty(0, dtype=np.int8)

    def dense_adj(self, local_ids, n):
        adj = np.zeros((local_ids.size, n, n), dtype=np.float64)
        for i, lid in enumerate(local_ids):
            s_arr, t_arr, sg_arr = self.edges_local[int(lid)]
            adj[i, s_arr, t_arr] = sg_arr
        return adj


def _solve_to_root_dict(pool, quotas, models, scfg, device, gen, rng, args, active=True):
    sg_list, sP_list, sK_list, sx_list, snfp_list, scons_list, sph_list = [], [], [], [], [], [], []
    epT_list, epnh_list, epF_list = [], [], []
    fx_list, fcp_list, fst_list, fbi_list = [], [], [], []
    summary_stats = {}

    for n in sorted(quotas):
        quota = quotas[n]
        lids = pool.by_n[n]
        use_act = active and (models is not None)
        M = quota * args.pool_mult if use_act else quota
        t0 = time.perf_counter()

        chunk_cap = 80000 if n <= 6 else 40000
        n_chunks = max(1, math.ceil(M / chunk_cap))
        q_chunks = [quota // n_chunks + (1 if i < quota % n_chunks else 0) for i in range(n_chunks)]
        m_chunks = [M // n_chunks + (1 if i < M % n_chunks else 0) for i in range(n_chunks)]

        sel_lids_all, sel_par_all, sel_ph_all = [], [], []
        pool_scores_all, sel_scores_all = [], []
        use_brouwer = (n <= args.brouwer_max_n)
        for qc, mc in zip(q_chunks, m_chunks):
            if qc == 0:
                continue
            pick_l = rng.choice(lids, size=mc, replace=True)
            adj = pool.dense_adj(pick_l, n)
            pos_fb = pool.g_pos[pick_l]
            n0 = int(round(args.broad_frac * mc))
            n1 = mc - n0
            par0 = sample_params(0, adj[:n0], rng) if n0 > 0 else None
            par1 = sample_params(1, adj[n0:], rng) if n1 > 0 else None
            if par0 is not None and par1 is not None:
                par = {k: np.concatenate([par0[k], par1[k]], axis=0) for k in par0}
            else:
                par = par1 if par1 is not None else par0
            phase = np.concatenate([np.zeros(n0, dtype=np.uint8), np.ones(n1, dtype=np.uint8)])
            par = _apply_random_forcing(par, rng, forced_frac=args.forced_frac, fanin2_frac=args.fanin2_frac)

            if use_act:
                sbs = args.score_batch if n <= 6 else min(args.score_batch, 256)
                sc = _score_candidates(par, pos_fb, models, device, score_batch=sbs, use_brouwer=use_brouwer)
                sel = _select_power_sbal(sc, qc, args.sbal_power, args.uniform_frac, rng)
                pool_scores_all.append(sc)
                sel_scores_all.append(sc[sel])
                sel_lids_all.append(pick_l[sel])
                sel_par_all.append({k: v[sel] for k, v in par.items()})
                sel_ph_all.append(phase[sel])
            else:
                sel_lids_all.append(pick_l)
                sel_par_all.append(par)
                sel_ph_all.append(phase)

        sel_lids = np.concatenate(sel_lids_all)
        sel_par = {k: np.concatenate([p[k] for p in sel_par_all], axis=0) for k in sel_par_all[0]}
        sel_ph = np.concatenate(sel_ph_all)
        t_score = time.perf_counter() - t0

        t1 = time.perf_counter()
        solve_bs = args.solve_batch if n <= 6 else (min(args.solve_batch, 256) if n == 7 else min(args.solve_batch, 192))
        kept_n, cert_n, fp_tot, k_ge3 = 0, 0, 0, 0
        for b0 in range(0, quota, solve_bs):
            b1 = min(b0 + solve_bs, quota)
            sub = {k: v[b0:b1] for k, v in sel_par.items()}
            res = solve_draws(sub, scfg, n, gen, device)
            counts = res["counts"]
            cons = res["cons"]
            xmax_b = res["xmax"]
            st_all = res["state"]
            cp_all = res["charpoly"]
            sb_all = res["stab"]
            bi_all = res["bidx"]
            fp_off = 0

            for j in range(b1 - b0):
                k = int(counts[j])
                f0_j, f1_j = fp_off, fp_off + k
                fp_off = f1_j
                c_flag = bool(cons[j])
                if c_flag:
                    cert_n += 1
                if not c_flag or k < 1 or k > args.max_fp:
                    continue
                kept_n += 1
                fp_tot += k
                if k >= 3:
                    k_ge3 += 1
                lg = int(sel_lids[b0 + j])
                src_e, tgt_e, _ = pool.edges_local[lg]
                sg_list.append(lg)
                P_row = np.ones(N_MAX, dtype=np.float32); P_row[:n] = sub["P"][j]
                K_row = np.ones(N_MAX, dtype=np.float32); K_row[:n] = sub["K"][j]
                X_row = np.ones(N_MAX, dtype=np.float32); X_row[:n] = xmax_b[j]
                sP_list.append(P_row); sK_list.append(K_row); sx_list.append(X_row)
                snfp_list.append(k); scons_list.append(True); sph_list.append(int(sel_ph[b0 + j]))
                epT_list.append(sub["T"][j, src_e, tgt_e].astype(np.float32))
                epnh_list.append(sub["nh"][j, src_e, tgt_e].astype(np.float32))
                epF_list.append(sub["F"][j, src_e, tgt_e].astype(np.float32))
                fx = np.zeros((k, N_MAX), dtype=np.float32); fx[:, :n] = st_all[f0_j:f1_j]
                fcp = np.zeros((k, N_MAX), dtype=np.float32); fcp[:, :n] = cp_all[f0_j:f1_j]
                fx_list.append(fx); fcp_list.append(fcp)
                fst_list.append(sb_all[f0_j:f1_j].astype(np.uint8))
                fbi_list.append(bi_all[f0_j:f1_j].astype(np.int8))
        t_solve = time.perf_counter() - t1
        sc_msg = ""
        if use_act:
            ps = np.concatenate(pool_scores_all)
            ss = np.concatenate(sel_scores_all)
            sc_msg = f" | sbal med {np.median(ps):.3f}->{np.median(ss):.3f} p90 {np.quantile(ps,0.9):.3f}->{np.quantile(ss,0.9):.3f}"
        tag = "active" if use_act else ("val" if not active else "random")
        print(f"[{tag}] n={n}: drawn={quota} kept={kept_n} ({100*kept_n/quota:.1f}%) cert={100*cert_n/quota:.1f}% "
              f"mean_k={fp_tot/max(kept_n,1):.2f} frac_k>=3={100*k_ge3/max(kept_n,1):.1f}% "
              f"| score {t_score:.1f}s solve {t_solve:.1f}s{sc_msg}", flush=True)
        summary_stats[str(n)] = {
            "drawn": quota, "kept": kept_n, "cert_pct": 100.0 * cert_n / quota,
            "mean_k": fp_tot / max(kept_n, 1), "frac_k_ge_3": k_ge3 / max(kept_n, 1),
            "score_s": t_score, "solve_s": t_solve,
        }

    s_graph = np.asarray(sg_list, dtype=np.int64)
    s_n_fp = np.asarray(snfp_list, dtype=np.int32)
    s_ne = pool.g_ne[s_graph].astype(np.int64)
    s_ep_ptr = np.zeros(s_graph.size, dtype=np.int64)
    if s_graph.size > 1:
        s_ep_ptr[1:] = np.cumsum(s_ne[:-1])
    s_fp_ptr = np.zeros(s_graph.size, dtype=np.int64)
    if s_graph.size > 1:
        s_fp_ptr[1:] = np.cumsum(s_n_fp[:-1].astype(np.int64))

    arrays = {
        "g_n": pool.g_n, "g_n_edges": pool.g_ne, "g_pos_fb": pool.g_pos, "g_split": pool.g_sp,
        "g_edge_ptr": pool.g_ep, "e_src": pool.e_src, "e_tgt": pool.e_tgt, "e_sgn": pool.e_sgn,
        "s_graph": s_graph, "s_P": np.stack(sP_list), "s_K": np.stack(sK_list), "s_xmax": np.stack(sx_list),
        "s_n_fp": s_n_fp, "s_cons": np.asarray(scons_list, dtype=bool),
        "s_phase": np.asarray(sph_list, dtype=np.uint8), "s_ep_ptr": s_ep_ptr, "s_fp_ptr": s_fp_ptr,
        "ep_T": np.concatenate(epT_list), "ep_nh": np.concatenate(epnh_list), "ep_F": np.concatenate(epF_list),
        "fp_state": np.concatenate(fx_list), "fp_charpoly": np.concatenate(fcp_list),
        "fp_stab": np.concatenate(fst_list), "fp_bidx": np.concatenate(fbi_list),
    }
    return arrays, summary_stats


def generate_dataset(args):
    t_start = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    gen = torch.Generator(device=device).manual_seed(args.seed + 17)

    quotas = {int(ns): int(qs) for ns, qs in (tok.split(":") for tok in args.quotas.split(",") if tok.strip())}
    if max(quotas.keys()) > 8 and not args.allow_n9_10:
        raise ValueError(f"Strict leakage guard: quotas {quotas} include n >= 9 (keep n=9,10 strictly unseen!)")

    models = None
    if args.active_ckpt:
        ckpt_paths = [p.strip() for p in args.active_ckpt.split(",") if p.strip()]
        models = [load_scc_net(p, device) for p in ckpt_paths]
        print(f"Loaded {len(models)} scoring model(s): {ckpt_paths} (brouwer_max_n={args.brouwer_max_n})", flush=True)

    # Default SolverConfig has seeds (96, 128, 160, 192, 224, 256, 288, 320, 352) for n = 2..10
    scfg = SolverConfig(rounds=5, newton_steps=60, eps_box=EPS_BOX)

    train_pool = _TopoPool(args.corpus_a_cache, args.extra_topo, SPLIT_TRAIN, list(quotas.keys()))
    arrays, summary_stats = _solve_to_root_dict(train_pool, quotas, models, scfg, device, gen, rng, args, active=True)
    n_train = int(arrays["s_graph"].shape[0])
    n_val = 0

    # Append shared SPLIT_VAL slice from --val_cache (n=2..6 forced)
    if args.val_cache:
        val = _copy_val_split(args.val_cache, max_val=args.max_val_copy, seed=0)
        n_val += int(val["s_graph"].shape[0])
        arrays = _append_root_dict(arrays, val)

    # Optionally append shared SPLIT_VAL slice for n=7,8 (strictly SPLIT_VAL topologies, fixed seed=999!)
    if args.val_extra_quotas:
        vq = {int(ns): int(qs) for ns, qs in (tok.split(":") for tok in args.val_extra_quotas.split(",") if tok.strip())}
        if max(vq.keys()) > 8 and not args.allow_n9_10:
            raise ValueError(f"Strict leakage guard: val_extra_quotas {vq} include n >= 9")
        val_pool = _TopoPool(args.corpus_a_cache, args.extra_topo, SPLIT_VAL, list(vq.keys()))
        val_rng = np.random.default_rng(999)
        val_gen = torch.Generator(device=device).manual_seed(1016)
        val_extra, _ = _solve_to_root_dict(val_pool, vq, None, scfg, device, val_gen, val_rng, args, active=False)
        n_val += int(val_extra["s_graph"].shape[0])
        arrays = _append_root_dict(arrays, val_extra)

    os.makedirs(args.out_cache, exist_ok=True)
    for k, v in arrays.items():
        np.save(os.path.join(args.out_cache, k + ".npy"), v)
    meta = {
        "mode": "active" if models is not None else "random",
        "active_ckpt": args.active_ckpt,
        "pool_mult": args.pool_mult if models is not None else 1,
        "sbal_power": args.sbal_power,
        "uniform_frac": args.uniform_frac,
        "broad_frac": args.broad_frac,
        "forced_frac": args.forced_frac,
        "fanin2_frac": args.fanin2_frac,
        "brouwer_max_n": args.brouwer_max_n,
        "n_train": n_train, "n_val": n_val,
        "elapsed_s": time.perf_counter() - t_start,
        "by_n": summary_stats,
    }
    with open(os.path.join(args.out_cache, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    report_root_cache({k: arrays[k] for k in ROOT_REPORT_KEYS}, args.max_fp)
    verify_root_cache(args.out_cache, n_check=min(3000, n_train), seed=0)
    Path(args.out_cache, ".done").touch()
    print(f"Done: {args.out_cache} (train={n_train}, val={n_val}) in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus_a_cache", default="work/full/corpusA/cache")
    ap.add_argument("--extra_topo", default="")
    ap.add_argument("--val_cache", default="")
    ap.add_argument("--max_val_copy", type=int, default=12000)
    ap.add_argument("--val_extra_quotas", default="")
    ap.add_argument("--out_cache", required=True)
    ap.add_argument("--active_ckpt", default="")
    ap.add_argument("--quotas", default="3:40000,4:80000,5:100000,6:100000")
    ap.add_argument("--pool_mult", type=int, default=8)
    ap.add_argument("--sbal_power", type=float, default=2.0)
    ap.add_argument("--uniform_frac", type=float, default=0.35)
    ap.add_argument("--broad_frac", type=float, default=0.25)
    ap.add_argument("--forced_frac", type=float, default=0.5)
    ap.add_argument("--fanin2_frac", type=float, default=0.3)
    ap.add_argument("--brouwer_max_n", type=int, default=6)
    ap.add_argument("--score_batch", type=int, default=512)
    ap.add_argument("--solve_batch", type=int, default=512)
    ap.add_argument("--max_fp", type=int, default=16)
    ap.add_argument("--seed", type=int, default=700)
    ap.add_argument("--allow_n9_10", action="store_true")
    ap.add_argument("--no_cuda", action="store_true")
    generate_dataset(ap.parse_args())
