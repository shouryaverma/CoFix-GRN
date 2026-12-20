"""Unit tests for Physics-Residual Power-SBAL active generation and Importance-Weighted InfoBatch."""
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

import generate
from compositions import compose, draw_cross_edges, edge_params
from data import CacheUnion, InfoBatchSampler, N_MAX, collate_forced, sampler_weights
from model import ForcedNet, RootNet
from train import EpochCosineScheduler, ForcedConfig, RootConfig, SetCriterion, build_scheduler

ARCH = dict(d_model=32, n_gnn_layers=2, n_attn_layers=1, n_dec_layers=2, n_heads=4, dropout=0.0, max_fp=8)


def _dummy_root_batch(B=6, n=4, max_fp=8):
    torch.manual_seed(123)
    adj = torch.zeros(B, n, n)
    for b in range(B):
        adj[b, 0, 1] = 1.0
        adj[b, 1, 2] = 1.0 if b % 2 == 0 else -1.0
        adj[b, 2, 0] = 1.0
        if n > 3:
            adj[b, 2, 3] = -1.0
            adj[b, 3, 0] = 1.0
    P = torch.rand(B, n) * 5.0 + 0.5
    K = torch.rand(B, n) * 2.0 + 0.2
    T = torch.where(adj != 0, torch.rand(B, n, n) * 2.0 + 0.5, torch.ones(B, n, n))
    nh = torch.where(adj != 0, torch.randint(1, 5, (B, n, n)).float(), torch.ones(B, n, n))
    F = torch.where(adj > 0, torch.rand(B, n, n) * 10.0 + 2.0,
                    torch.where(adj < 0, torch.rand(B, n, n) * 0.2 + 0.05, torch.ones(B, n, n)))
    gain = torch.where(adj != 0, F.clamp(min=1.0), torch.ones_like(F)).prod(dim=1)
    xmax = 1.05 * P / K * gain
    k = torch.tensor([1, 3, 1, 3, 1, 3][:B], dtype=torch.long)
    kt = int(k.max())
    fp_state = torch.rand(B, kt, n) * xmax.unsqueeze(1) * 0.8 + 1e-3
    fp_cp = torch.randn(B, kt, n)
    fp_stab = torch.randint(0, 5, (B, kt))
    consistent = torch.tensor([True, True, False, True, False, True][:B], dtype=torch.bool)
    has_pos_fb = torch.tensor([True, False, True, False, True, False][:B], dtype=torch.bool)
    return {
        "idx": torch.arange(B, dtype=torch.long),
        "n": torch.full((B,), n, dtype=torch.long),
        "k": k,
        "phase": torch.zeros(B, dtype=torch.long),
        "P": P, "K": K, "xmax": xmax, "adj": adj, "T": T, "nh": nh, "F": F,
        "fp_state": fp_state, "fp_charpoly": fp_cp, "fp_stab": fp_stab,
        "has_pos_fb": has_pos_fb, "consistent": consistent,
        "node_mask": torch.ones(B, n, dtype=torch.bool),
        "fp_mask": torch.arange(kt).unsqueeze(0) < k.unsqueeze(1),
    }


def test_set_criterion_sample_weight_equivalence_and_scaling():
    torch.manual_seed(0)
    cfg = RootConfig(**ARCH)
    model = RootNet(cfg).eval()
    criterion = SetCriterion(cfg)
    batch = _dummy_root_batch()
    out = model(batch)

    loss_base, logs_base, aux_base = criterion(out, batch)

    batch_ones = dict(batch, sample_weight=torch.ones(batch["P"].shape[0]))
    loss_ones, logs_ones, aux_ones = criterion(out, batch_ones)
    assert abs(loss_base.item() - loss_ones.item()) < 1e-6
    for k in logs_base:
        assert abs(logs_base[k].item() - logs_ones[k].item()) < 1e-6, k

    # Scaling sample weights by 2x must scale every loss term by 2x (denominator must not cancel rescaling)
    batch_two = dict(batch, sample_weight=torch.full((batch["P"].shape[0],), 2.0))
    loss_two, logs_two, aux_two = criterion(out, batch_two)
    assert abs(loss_two.item() - 2.0 * loss_base.item()) < 1e-5
    for k in logs_base:
        assert abs(logs_two[k].item() - 2.0 * logs_base[k].item()) < 1e-5, k

    # per_sample_loss is detached, shape [B], and independent of sample_weight
    psl = aux_two["per_sample_loss"]
    assert psl.shape == (batch["P"].shape[0],) and not psl.requires_grad
    assert torch.allclose(psl, aux_base["per_sample_loss"], atol=1e-6)


def test_infobatch_sampler_unbiasedness_schedule_and_resume():
    rng = np.random.default_rng(7)
    N = 20
    base_weights = rng.uniform(0.2, 3.0, size=N)
    base_probs = base_weights / base_weights.sum()
    scores = np.concatenate([np.linspace(0.1, 0.5, 12), np.linspace(1.5, 3.0, 8)]).astype(np.float32)
    grads = rng.normal(loc=1.5, scale=0.8, size=N)  # arbitrary per-sample scalar gradients

    num_samples = 120
    sampler = InfoBatchSampler(base_weights, num_samples=num_samples, batch_size=1, epochs=10,
                               prune_ratio=0.5, delta=0.875, seed=42)
    # Epoch 0 before any scores are recorded: no pruning
    assert sampler.set_epoch(0) == 1.0
    assert np.all(sampler.loss_weights == 1.0)

    sampler.update_scores(np.arange(N), scores)

    # Active pruning phase: verify unbiasedness of epoch-integrated weighted gradient over 5,000 trials
    n_trials = 5000
    est_sum = 0.0
    keep_fracs = []
    for _ in range(n_trials):
        kf = sampler.set_epoch(1)
        keep_fracs.append(kf)
        idx = np.fromiter(sampler, dtype=np.int64)
        w = sampler.loss_weights[idx]
        est_sum += float((w * grads[idx]).sum())
    est_mean = est_sum / n_trials
    exact = float(num_samples * np.dot(base_probs, grads))
    assert abs(est_mean - exact) / max(abs(exact), 1e-6) < 0.015, f"biased: est={est_mean} vs exact={exact}"
    assert float(np.mean(keep_fracs)) < 0.85

    # Tail epochs (epoch >= int(delta * epochs) = 8): full dataset, unit weights
    assert sampler.set_epoch(8) == 1.0
    assert np.all(sampler.loss_weights == 1.0)
    assert len(sampler) == num_samples

    # State dict round-trip reproduces exact next-epoch draws
    state = sampler.state_dict()
    sampler2 = InfoBatchSampler(base_weights, num_samples=num_samples, batch_size=1, epochs=10,
                                prune_ratio=0.5, delta=0.875, seed=999)
    sampler2.load_state_dict(state)
    kf1 = sampler.set_epoch(2)
    kf2 = sampler2.set_epoch(2)
    assert kf1 == kf2
    assert list(sampler) == list(sampler2)


def test_cache_union_global_idx():
    class _DummyDS(Dataset):
        def __init__(self, n):
            self.n = n
            self.sample_n = np.full(n, 3, dtype=np.int64)
            self.sample_cons = np.ones(n, dtype=bool)
            self.sample_nfp = np.ones(n, dtype=np.int64)

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            return {"idx": int(i), "val": int(i)}

    ds = CacheUnion([_DummyDS(4), _DummyDS(5)])
    assert [ds[i]["idx"] for i in range(len(ds))] == list(range(9))
    assert ds[-1]["idx"] == 8


def test_epoch_cosine_scheduler_dynamic_steps_and_resume():
    param = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([param], lr=1e-3)
    cfg = RootConfig(epochs=4, steps_per_epoch=10, warmup_steps=4, lr=1e-3, min_lr_frac=0.05, infobatch=True)
    sched = build_scheduler(opt, cfg)
    assert isinstance(sched, EpochCosineScheduler)
    assert np.isclose(sched.get_last_lr()[0], 1e-3 * 0.25)

    # Simulate dynamic epoch lengths: 10, 6, 7, 10
    for ep, steps in enumerate((10, 6, 7, 10)):
        for it in range(steps):
            sched.step(ep, it, steps)
            if ep == 1 and it == 3:
                saved = sched.state_dict()
    assert np.isclose(sched.get_last_lr()[0], 1e-3 * 0.05, rtol=1e-6)

    # Verify resume from saved mid-training state
    opt2 = torch.optim.SGD([torch.nn.Parameter(torch.zeros(2))], lr=1e-3)
    sched2 = build_scheduler(opt2, cfg)
    sched2.load_state_dict(saved)
    assert np.isclose(opt2.param_groups[0]["lr"], saved["last_lrs"][0])


def test_compose_with_params_matches_compose_and_branch_scoring():
    rng1 = np.random.default_rng(11)
    rng2 = np.random.default_rng(11)
    na, nb = 3, 4
    adj_a = np.array([[0, 1, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float64)
    adj_b = np.array([[0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0]], dtype=np.float64)
    block_a = (adj_a, np.array([1.0, 2.0, 1.5]), np.ones(na), np.ones((na, na)),
               np.where(adj_a != 0, 3.0, 1.0), np.where(adj_a > 0, 20.0, np.where(adj_a < 0, 0.05, 1.0)))
    block_b = (adj_b, np.array([1.2, 0.8, 2.5, 1.0]), np.ones(nb), np.ones((nb, nb)),
               np.where(adj_b != 0, 2.0, 1.0), np.where(adj_b > 0, 15.0, np.where(adj_b < 0, 0.1, 1.0)))

    cross1 = draw_cross_edges(na, nb, 2, rng1)
    sys1 = compose(block_a, block_b, cross1, rng1)

    cross2 = draw_cross_edges(na, nb, 2, rng2)
    gain_in = np.where(adj_a != 0, block_a[5], 1.0).prod(axis=0)
    cross_p = [(sa, tb, sg, *edge_params(block_a[1][sa] / block_a[2][sa] * np.sqrt(gain_in[sa]), sg, rng2))
               for sa, tb, sg in cross2]
    sys2 = generate._compose_with_params(block_a, block_b, cross_p)
    for a1, a2 in zip(sys1, sys2):
        np.testing.assert_allclose(a1, a2, rtol=1e-12, atol=1e-12)

    # Verify _score_branch_batch works with both RootNet and ForcedNet
    torch.manual_seed(0)
    root = RootNet(RootConfig(**ARCH)).eval()
    forced = ForcedNet(root, ForcedConfig(**ARCH, m_dim=16, n_u_layers=1, max_ports=4)).eval()
    u = np.array([2.5, 1.0, 0.2, 1.0], dtype=np.float32)
    P_b = block_b[1].astype(np.float32)
    K_b = block_b[2].astype(np.float32)
    adj_b32 = adj_b.astype(np.float32)
    F_b32 = block_b[5].astype(np.float32)
    gain_b = np.where(adj_b32 != 0, np.maximum(F_b32, 1.0), 1.0).prod(axis=0)
    P_eff = P_b * u
    xmax_eff = np.maximum(1.05 * P_eff / K_b * gain_b, 1e-6).astype(np.float32)
    row = (0, P_eff, K_b, xmax_eff, u, adj_b32, block_b[3].astype(np.float32), block_b[4].astype(np.float32), F_b32, 3)
    for mdl in (root, forced):
        sc = generate._score_branch_batch([row, row], nb, mdl, torch.device("cpu"))
        assert sc.shape == (2,) and np.isfinite(sc).all() and (sc >= 0.0).all()


def test_cache_weights_and_root_init_ckpt(tmp_path):
    class _Part(Dataset):
        def __init__(self, ns):
            self.sample_n = np.asarray(ns, dtype=np.int64)
            self.sample_cons = np.ones(len(ns), dtype=bool)
            self.sample_nfp = np.ones(len(ns), dtype=np.int64)

        def __len__(self):
            return len(self.sample_n)

        def __getitem__(self, i):
            return {"idx": i}

    u = CacheUnion([_Part([3, 3, 4]), _Part([4, 5, 5, 6])])
    cfg_eq = SimpleNamespace(sampler_power=0.5, sampler_kpower=0.0, cache_weights="")
    w_eq = sampler_weights(u, cfg_eq)
    assert np.isclose(w_eq[:3].sum(), 1.0) and np.isclose(w_eq[3:].sum(), 1.0)

    cfg_cw = SimpleNamespace(sampler_power=0.5, sampler_kpower=0.0, cache_weights="0.7,0.3")
    w_cw = sampler_weights(u, cfg_cw)
    assert np.isclose(w_cw[:3].sum(), 0.7) and np.isclose(w_cw[3:].sum(), 0.3)

    with pytest.raises(ValueError):
        sampler_weights(u, SimpleNamespace(sampler_power=0.5, sampler_kpower=0.0, cache_weights="0.5"))

    # Verify init_ckpt default is empty and loadable into a fresh RootNet with trainable params
    cfg = RootConfig(**ARCH)
    assert cfg.init_ckpt == "" and cfg.cache_weights == ""
    torch.manual_seed(7)
    src = RootNet(cfg)
    ckpt_path = tmp_path / "init_root.pt"
    torch.save({"cfg": asdict(cfg), "weights": src.state_dict(), "epoch": 1, "best": 1.0}, ckpt_path)
    from model import load_root_net
    base = load_root_net(str(ckpt_path), torch.device("cpu"))
    dst = RootNet(cfg)
    dst.load_state_dict(base.state_dict())
    assert all(p.requires_grad for p in dst.parameters())
    for k in src.state_dict():
        assert torch.equal(src.state_dict()[k], dst.state_dict()[k])


def test_calib_defaults_and_ensemble_active_scoring():
    cfg = RootConfig(**ARCH)
    assert cfg.calib_cache == "" and cfg.calib_epochs == 0 and cfg.calib_head_only is False

    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("gen_active_root", Path("jobs/gen_active_root.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Verify ensemble scoring (2 models, n=7, use_brouwer=False) produces finite non-negative scores
    n, M = 7, 4
    rng = np.random.default_rng(0)
    adj = np.zeros((M, n, n), dtype=np.float64)
    for i in range(n):
        adj[:, i, (i + 1) % n] = 1.0
    adj[:, 0, 2] = -1.0
    par = generate.sample_params(1, adj, rng)
    par = mod._apply_random_forcing(par, rng, forced_frac=0.5, fanin2_frac=0.5)
    m1 = RootNet(RootConfig(**ARCH)).eval()
    m2 = RootNet(RootConfig(**ARCH)).eval()
    sc = mod._score_candidates(par, np.ones(M, dtype=bool), [m1, m2], torch.device("cpu"),
                               score_batch=2, use_brouwer=False)
    assert sc.shape == (M,) and np.isfinite(sc).all() and (sc >= 0.0).all()

    # Verify strict leakage guard refuses n >= 9 unless allow_n9_10=True
    with pytest.raises(ValueError, match="Strict leakage guard"):
        mod.generate_dataset(SimpleNamespace(
            corpus_a_cache="work/full/corpusA/cache", extra_topo="", val_cache="", max_val_copy=0,
            val_extra_quotas="", out_cache="/tmp/unused", active_ckpt="", quotas="9:10",
            pool_mult=1, sbal_power=2.0, uniform_frac=0.35, broad_frac=0.25, forced_frac=0.5,
            fanin2_frac=0.3, brouwer_max_n=6, score_batch=16, solve_batch=16, max_fp=16,
            seed=0, allow_n9_10=False, no_cuda=True,
        ))


def test_linf_and_relode_loss_compat_grad_and_infobatch():
    torch.manual_seed(7)
    cfg_base = RootConfig(**ARCH)
    assert cfg_base.w_pos_max == 0.0 and cfg_base.w_phys_rel == 0.0 and cfg_base.w_phys_rel_max == 0.0

    batch = _dummy_root_batch(B=6, n=5, max_fp=8)
    # Introduce padded genes (variable node_mask) to verify padding invariance
    batch["node_mask"][0, 4] = False
    batch["node_mask"][3, 3:] = False
    batch["n"][0] = 4
    batch["n"][3] = 3

    model = RootNet(cfg_base).eval()
    out_raw = model(batch)

    # 1. Default-OFF backward compatibility: matches exact original total loss & log keys
    crit_base = SetCriterion(cfg_base)
    loss_base, logs_base, aux_base = crit_base(out_raw, batch)
    assert "pos_max" not in logs_base and "phys_rel" not in logs_base and "phys_rel_max" not in logs_base

    # 2. Active L_inf + Rel-ODE: finite gradients even at deeply repressed x_pred ~ 1e-9 * xmax
    cfg_new = RootConfig(**ARCH, w_pos_max=2.0, w_phys_rel=1.0, w_phys_rel_max=0.5)
    crit_new = SetCriterion(cfg_new)
    out_extreme = {k: v.detach().clone() for k, v in out_raw.items()}
    out_extreme["pos"] = torch.zeros_like(out_raw["pos"]).requires_grad_(True)  # x_pred = 1e-9 * xmax
    loss_new, logs_new, aux_new = crit_new(out_extreme, batch)
    assert torch.isfinite(loss_new)
    for key in ("pos_max", "phys_rel", "phys_rel_max"):
        assert key in logs_new and torch.isfinite(logs_new[key]) and logs_new[key].item() > 0.0
    loss_new.backward()
    grad = out_extreme["pos"].grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum().item() > 0.0
    # Padded gene coordinates must receive zero gradient from position & relative-ODE losses
    assert grad[0, :, 4].abs().max().item() == 0.0
    assert grad[3, :, 3:].abs().max().item() == 0.0

    # 3. InfoBatch sample_weight scaling remains exact (2x weights -> 2x every new loss term)
    out_det = {k: v.detach().clone() for k, v in out_raw.items()}
    loss_1, logs_1, aux_1 = crit_new(out_det, dict(batch, sample_weight=torch.ones(6)))
    loss_2, logs_2, aux_2 = crit_new(out_det, dict(batch, sample_weight=torch.full((6,), 2.0)))
    assert abs(loss_2.item() - 2.0 * loss_1.item()) < 1e-5
    for key in ("pos_max", "phys_rel", "phys_rel_max"):
        assert abs(logs_2[key].item() - 2.0 * logs_1[key].item()) < 1e-5, key
    assert torch.allclose(aux_1["per_sample_loss"], aux_2["per_sample_loss"], atol=1e-6)
    assert (aux_1["per_sample_loss"] > aux_base["per_sample_loss"]).all()


def test_aux_loss_warmup_epochs():
    torch.manual_seed(11)
    cfg_base = RootConfig(**ARCH)
    assert cfg_base.aux_loss_warmup_epochs == 0
    batch = _dummy_root_batch(B=4, n=4, max_fp=8)
    out = RootNet(cfg_base).eval()(batch)

    loss_base, _, aux_base = SetCriterion(cfg_base)(out, batch)
    cfg_no_w = RootConfig(**ARCH, w_pos_max=4.0, w_phys_rel=1.5, w_phys_rel_max=0.5, aux_loss_warmup_epochs=0)
    crit_no_w = SetCriterion(cfg_no_w)
    assert crit_no_w.set_aux_scale(0) == 1.0
    loss_full, _, _ = crit_no_w(out, batch)

    cfg_w = RootConfig(**ARCH, w_pos_max=4.0, w_phys_rel=1.5, w_phys_rel_max=0.5, aux_loss_warmup_epochs=5)
    crit_w = SetCriterion(cfg_w)
    scales = [crit_w.set_aux_scale(e) for e in range(7)]
    assert np.allclose(scales, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.0])

    # At epoch 0 (scale=0.0): total loss & per_sample_loss match pure baseline while logging aux keys
    crit_w.set_aux_scale(0)
    loss_e0, logs_e0, aux_e0 = crit_w(out, batch)
    assert abs(loss_e0.item() - loss_base.item()) < 1e-6
    assert torch.allclose(aux_e0["per_sample_loss"], aux_base["per_sample_loss"], atol=1e-6)
    for key in ("pos_max", "phys_rel", "phys_rel_max"):
        assert key in logs_e0

    # At epoch 2 (scale=0.4): strictly intermediate between base and full
    crit_w.set_aux_scale(2)
    loss_e2, _, _ = crit_w(out, batch)
    assert abs(loss_e2.item() - (loss_base.item() + 0.4 * (loss_full.item() - loss_base.item()))) < 1e-5

    # At epoch 5 (scale=1.0): matches unscaled full loss identically
    crit_w.set_aux_scale(5)
    loss_e5, _, _ = crit_w(out, batch)
    assert abs(loss_e5.item() - loss_full.item()) < 1e-6
