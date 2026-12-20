"""Tests without cluster data: small untrained SCCNet in the release format, the gap gene networks
as ground truth. Outputs go to logs/tests/ (recreated on every run).

    python -m pytest -q tests
"""
import csv
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

import compositions
import evaluate
from assemble import (Pipeline, SccNode, assemble_global_fps, decompose_grn, extract_case_labels,
                      infer_scc, infer_scc_batch, scc_batch, thomas_class, walk_dag)
from data import CASE_KEYS, case_fixed_points, load_composition, n_cases
from model import SCCNet, encode_position, load_scc_net, newton_refine_with_resid
from solver import solve_draws
from train import Config, EMA, SetCriterion, batch_metrics

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "logs" / "tests"
CPU = torch.device("cpu")
ARCH = dict(d_model=32, n_gnn_layers=2, n_attn_layers=1, n_dec_layers=2, n_heads=4, dropout=0.0, max_fp=8)


def _scc():
    adj = np.array([[0, -1, 0], [-1, 0, 1], [1, 0, 0]], dtype=np.float32)
    return SccNode(scc_id=1, genes=[3, 4, 5], n=3, adj_intra=adj,
                   P=np.array([2.0, 3.0, 1.5], np.float32), K=np.ones(3, np.float32),
                   T=np.full((3, 3), 0.7, np.float32), nh=np.full((3, 3), 2.0, np.float32),
                   F=np.where(adj > 0, 20.0, np.where(adj < 0, 0.05, 1.0)).astype(np.float32), parents=[0])


def _toggle():
    """2-gene mutual repression with two stable states and a saddle."""
    adj = np.array([[0, -1], [-1, 0]], dtype=np.float32)
    F = np.ones((2, 2), dtype=np.float32)
    F[0, 1] = F[1, 0] = 0.02
    return adj, np.full(2, 2.0), np.ones(2), np.full((2, 2), 1.5), np.full((2, 2), 4.0), F


@pytest.fixture(scope="module")
def out_dir():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    return OUT


@pytest.fixture(scope="module")
def net_ckpt(out_dir):
    """Untrained unified SCCNet, saved as a release-format checkpoint."""
    torch.manual_seed(0)
    cfg = Config(**ARCH)
    net = SCCNet(cfg).eval()
    ckpt_path = out_dir / "sccnet.pt"
    torch.save({"cfg": asdict(cfg), "weights": net.state_dict(), "epoch": 0, "best": 0.0}, ckpt_path)
    return net, ckpt_path


@pytest.fixture(scope="module")
def gap(out_dir):
    compositions.main(["gap_gene", "--out_base", str(out_dir / "real_grn"), "--no_cuda"])
    return {m: out_dir / "real_grn" / f"gap_gene_model_{m.lower()}" for m in ("A", "B")}


def _labelled_cases(path):
    ds = load_composition(path)
    out = []
    for i in range(n_cases(ds)):
        adj, P, K, T, nh, F = (ds[k][i] for k in CASE_KEYS)
        fps, _ = case_fixed_points(ds, i)
        case = {"adj": adj, "P": P, "K": K, "T": T, "nh": nh, "F": F, "fp_state": fps, "n_cert": int(ds["n_cert"][i])}
        dag = decompose_grn(adj, P, K, T, nh, F)
        out.append((case, dag, extract_case_labels(case, dag, 1e-4, 16)))
    return out


# ---------------------------------------------------------------------------
# Decomposition, diamond consistency, and forced-frame invariance
# ---------------------------------------------------------------------------
def test_thomas_class():
    assert thomas_class(np.array([[0, 1], [1, 0]]))[0] == 2
    assert thomas_class(np.array([[0, 1], [-1, 0]]))[0] == 1
    assert thomas_class(_scc().adj_intra) == (3, True)


def test_decomposition():
    adj, P, K, T, nh, F = _toggle()
    assert len(decompose_grn(adj, P, K, T, nh, F).sccs) == 1
    chain = np.array([[0, 1, 0], [0, 0, -1], [0, 0, 0]], dtype=np.float32)
    ones = np.ones((3, 3), np.float32)
    dag = decompose_grn(chain, np.ones(3), np.ones(3), ones, ones,
                        np.where(chain > 0, 3.0, np.where(chain < 0, 0.1, 1.0)))
    assert [s.genes for s in dag.sccs] == [[0], [1], [2]] and dag.roots == [0]
    assert dag.sccs[1].parents == [0] and dag.sccs[2].parents == [1]
    gap_b = compositions.gap_gene_network("B", "45pct")
    dag = decompose_grn(*gap_b)
    assert [s.genes for s in dag.sccs] == [[0, 1], [2, 3]] and dag.sccs[1].parents == [0]


def test_diamond_walk_enforces_ancestor_consistency():
    """In a diamond 0 -> {1, 2} -> 3, node 3 must only combine branches of 1 and 2 sharing the same state of 0."""
    adj = np.array([
        [0, 1, 1, 0],
        [0, 0, 0, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 0],
    ], dtype=np.float32)
    ones = np.ones((4, 4), dtype=np.float32)
    F = np.where(adj > 0, 5.0, 1.0).astype(np.float32)
    dag = decompose_grn(adj, np.ones(4), np.ones(4), ones, ones, F)
    assert len(dag.sccs) == 4

    def fake_infer(scc, u):
        if scc.scc_id == 0:
            return [(np.array([1.0], np.float32), 0, 1.0), (np.array([2.0], np.float32), 0, 1.0)]
        return [(np.array([float(u[0])], np.float32), 0, 1.0)]

    nodes = walk_dag(dag, ones, ones, F, fake_infer)
    asm = assemble_global_fps(dag, nodes)
    # 2 states at root 0 -> 2 consistent diamond paths, NOT 2 x 2 = 4 inconsistent pairs
    assert len(nodes[3]) == 2 and asm["fps"].shape == (2, 4)


def test_scc_batch_is_in_the_forced_frame():
    scc = _scc()
    u = np.array([4.0, 1.0, 0.5], np.float32)
    b = scc_batch(scc, u, CPU)
    assert int(b["tc"]) == 3 and bool(b["has_pos_fb"]) and b["P"].shape == (1, 3)
    np.testing.assert_allclose(b["P"][0].numpy(), scc.P * u, rtol=1e-6)
    gain = np.where(scc.adj_intra != 0, np.maximum(scc.F, 1.0), 1.0).prod(axis=0)
    np.testing.assert_allclose(b["xmax"][0].numpy(), 1.05 * scc.P * u * gain, rtol=1e-5)


def test_forcing_invariance_matches_rescaled_unforced_scc(net_ckpt):
    """Exact ODE invariance: SCC with upstream forcing u gives the identical prediction to an unforced SCC
    whose production rate is P' = P * u."""
    net, _ = net_ckpt
    scc = _scc()
    u = np.array([3.0, 1.0, 0.2], np.float32)
    scc_rescaled = SccNode(scc_id=0, genes=scc.genes, n=scc.n, adj_intra=scc.adj_intra,
                           P=scc.P * u, K=scc.K, T=scc.T, nh=scc.nh, F=scc.F, parents=[])
    b_forced = scc_batch(scc, u, CPU)
    b_rescaled = scc_batch(scc_rescaled, np.ones(scc.n, np.float32), CPU)
    with torch.no_grad():
        o1, o2 = net(b_forced), net(b_rescaled)
    for k in o1:
        assert torch.equal(o1[k], o2[k]), k


# ---------------------------------------------------------------------------
# Solver, checkpoints, pipeline, training step, and evaluation
# ---------------------------------------------------------------------------
def test_solver_finds_the_toggle_states():
    adj, P, K, T, nh, F = _toggle()
    gen = torch.Generator()
    gen.manual_seed(0)
    res = solve_draws({"P": P[None], "K": K[None], "adj": adj[None], "T": T[None], "nh": nh[None], "F": F[None]},
                      compositions.GAP_SCFG, 2, gen, CPU)
    assert int(res["counts"][0]) == 3 and bool(res["cons"][0])
    assert int(np.isin(res["stab"], (0, 1)).sum()) == 2


def test_release_format_round_trip(net_ckpt):
    net, ckpt_path = net_ckpt
    net2 = load_scc_net(str(ckpt_path), CPU)
    batch = scc_batch(_scc(), np.array([3.0, 1.0, 0.2], np.float32), CPU)
    with torch.no_grad():
        for k, v in net(batch).items():
            assert torch.equal(v, net2(batch)[k]), k


def test_pipeline_on_two_sccs(net_ckpt, gap):
    _, ckpt_path = net_ckpt
    pipe = Pipeline([str(ckpt_path)], CPU, 0)
    ds = load_composition(gap["B"])
    out = pipe.predict(*(ds[k][0] for k in CASE_KEYS))
    assert out["n_fps"] >= 1 and out["fps"].shape == (out["n_fps"], 4) and len(out["stab"]) == out["n_fps"]
    assert out["n_calls"] >= 2 and 0.0 < out["confidence"] <= 1.0


def test_branch_labels_sum_to_the_global_count(gap):
    for m, n_sccs in (("A", 1), ("B", 2)):
        for case, dag, labels in _labelled_cases(gap[m]):
            assert len(dag.sccs) == n_sccs and labels.valid, labels.reason
            last = max(b.scc_id for b in labels.branches)
            assert sum(b.k for b in labels.branches if b.scc_id == last) == case["fp_state"].shape[0]


def test_sccnet_training_step_and_metrics():
    torch.manual_seed(0)
    cfg = Config(**ARCH)
    net = SCCNet(cfg)
    ema = EMA(net, 0.999)
    scc = _scc()
    b = scc_batch(scc, np.array([2.5, 1.0, 0.4], np.float32), CPU)
    B, n = 1, scc.n
    batch = dict(b, k=torch.tensor([1]), phase=torch.tensor([0]), consistent=torch.tensor([True]),
                 fp_state=0.5 * b["xmax"].unsqueeze(1), fp_charpoly=torch.ones(B, 1, n),
                 fp_stab=torch.zeros(B, 1, dtype=torch.long), fp_mask=torch.ones(B, 1, dtype=torch.bool))
    net.train()
    loss, logs, aux = SetCriterion(cfg)(net(batch), batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None for p in net.parameters())
    ema.update(net)
    net.zero_grad(set_to_none=True)
    net.eval()
    with torch.no_grad():
        out = net(batch)
        pairs = batch_metrics(out, batch, SetCriterion(cfg)(out, batch)[2], 3)
    assert "count_exact" in pairs and "refined_converged" in pairs


def test_evaluation_commands(net_ckpt, gap, out_dir):
    _, ckpt_path = net_ckpt
    out_csv = out_dir / "eval_B_r5.csv"
    evaluate.main(["pipeline", "--ckpts", str(ckpt_path), "--eval_dir", str(gap["B"]),
                   "--refine_steps", "5", "--out_csv", str(out_csv), "--no_cuda"])
    rows = list(csv.DictReader(open(out_csv)))
    assert len(rows) == 3 and {"confidence", "n_calls", "fp_hits_random"} <= set(rows[0])
    evaluate.main(["gap_gene", "--ckpts", str(ckpt_path), "--data_base",
                   str(out_dir / "real_grn"), "--refine_steps", "0", "--out_json", str(out_dir / "gap.json"),
                   "--no_cuda"])
    assert (out_dir / "gap.json").exists()


def test_batched_pipeline_matches_unbatched_diamond(out_dir):
    """Batched per-SCC walk_dag_batched matches sequential B=1 walk_dag at R=0 on a diamond DAG."""
    ckpts = []
    for s in (0, 1):
        torch.manual_seed(10 + s)
        cfg = Config(**ARCH)
        net = SCCNet(cfg).eval()
        p = out_dir / f"ens_seed{s}.pt"
        torch.save({"cfg": asdict(cfg), "weights": net.state_dict(), "epoch": 0, "best": 0.0}, p)
        ckpts.append(str(p))

    # 4 SCCs of size 2 arranged as diamond 0 -> {1, 2} -> 3 (8 genes total)
    adj = np.zeros((8, 8), dtype=np.float32)
    for b in (0, 2, 4, 6):
        adj[b, b + 1] = -1.0
        adj[b + 1, b] = -1.0
    adj[0, 2] = 1.0
    adj[1, 4] = -1.0
    adj[2, 6] = 1.0
    adj[4, 7] = 1.0
    P = np.full(8, 2.0, dtype=np.float32)
    K = np.ones(8, dtype=np.float32)
    T = np.full((8, 8), 1.0, dtype=np.float32)
    nh = np.full((8, 8), 3.0, dtype=np.float32)
    F = np.where(adj > 0, 10.0, np.where(adj < 0, 0.05, 1.0)).astype(np.float32)

    pipe = Pipeline(ckpts, CPU, refine_steps=0)
    out_batched = pipe.predict(adj, P, K, T, nh, F)

    # Sequential B=1 reference using walk_dag + infer_scc
    pipe.recorder.reset()
    dag = decompose_grn(adj, P, K, T, nh, F)
    br_seq = walk_dag(dag, T, nh, F, lambda scc, u: infer_scc(scc, u, pipe.model, CPU, 0))
    out_seq = assemble_global_fps(dag, br_seq)
    conf_seq = pipe.recorder.confidence()

    assert out_batched["n_fps"] == out_seq["n_fps"] and out_batched["n_calls"] == pipe.recorder.count()
    np.testing.assert_allclose(out_batched["fps"], out_seq["fps"], rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(out_batched["stab"], out_seq["stab"])
    np.testing.assert_allclose(out_batched["confidence"], conf_seq, rtol=1e-5)


def test_log_newton_converges_on_repressed_off_gene():
    """Damped log-space relative Newton converges on a strongly repressed OFF gene (~1e-4 * xmax) without clipping."""
    # Mutual repression with strong fold F=1e-4 so the OFF gene sits ~1e-4 below xmax
    adj = np.array([[0, -1], [-1, 0]], dtype=np.float64)
    P = np.array([10.0, 10.0], dtype=np.float64)
    K = np.array([1.0, 1.0], dtype=np.float64)
    T = np.full((2, 2), 1.0, dtype=np.float64)
    nh = np.full((2, 2), 4.0, dtype=np.float64)
    F = np.where(adj < 0, 1e-4, 1.0).astype(np.float64)
    xmax = 1.05 * P / K
    # Perturbed starting guess near the asymmetric (ON, OFF) attractor: gene 1 is ~1e-3, perturbed 5x away
    x0 = torch.tensor([[[8.0, 5e-3]]], dtype=torch.float64)
    nm = torch.ones(1, 2, dtype=torch.bool)
    x_ref, rel = newton_refine_with_resid(
        x0, torch.as_tensor(P[None]), torch.as_tensor(K[None]), torch.as_tensor(xmax[None]),
        torch.as_tensor(adj[None]), torch.as_tensor(T[None]), torch.as_tensor(nh[None]),
        torch.as_tensor(F[None]), nm, steps=15,
    )
    assert float(rel[0, 0]) < 1e-11
    # OFF gene converged to ~1e-3 (not clipped to lo = 1e-12 * xmax)
    assert 1e-4 < float(x_ref[0, 0, 1]) < 1e-2


def test_brouwer_verified_decoding_expands_shrinks_and_fixes_stability():
    """Brouwer-verified R=15 decoding: (a) expands past k_head, (b) shrinks hallucinated extra slots,
    and (c) replaces erroneous neural stability logits with exact Jacobian eigenvalue classes."""
    adj, P, K, T, nh, F = _toggle()
    gen = torch.Generator().manual_seed(0)
    res = solve_draws({"P": P[None], "K": K[None], "adj": adj[None], "T": T[None], "nh": nh[None], "F": F[None]},
                      compositions.GAP_SCFG, 2, gen, CPU)
    gt_fps = res["state"].reshape(3, 2)       # 2 stable nodes (class 0) + 1 saddle (class 4), bsum == +1
    gt_stabs = res["stab"]
    assert int(res["counts"][0]) == 3 and bool(res["cons"][0])

    dag = decompose_grn(adj, P, K, T, nh, F)
    scc = dag.sccs[0]
    u = np.ones(2, dtype=np.float32)
    xmax = 1.05 * P / K

    class _StubModel(torch.nn.Module):
        def __init__(self, k_pred, slot_xs, exist_logits):
            super().__init__()
            self.k_pred = k_pred
            self.slot_xs = slot_xs            # [K_slots, 2]
            self.exist_logits = exist_logits  # [K_slots]

        def forward(self, batch):
            B = batch["P"].shape[0]
            K_s = self.slot_xs.shape[0]
            pos = encode_position(
                torch.as_tensor(self.slot_xs, dtype=torch.float32)[None].expand(B, -1, -1),
                torch.as_tensor(xmax, dtype=torch.float32)[None, None, :],
            )
            cl = torch.full((B, K_s + 1), -10.0)
            cl[:, self.k_pred] = 10.0
            # Deliberately wrong neural stability: predict class 2 (unstable node) for every slot
            sl = torch.full((B, K_s, 7), -10.0)
            sl[:, :, 2] = 10.0
            return {
                "pos": pos,
                "exist_logit": torch.as_tensor(self.exist_logits, dtype=torch.float32)[None].expand(B, -1),
                "count_logit": cl,
                "stab_logit": sl,
            }

    # Perturb the 3 true toggle roots slightly so log-Newton converges each to the exact root
    pert = gt_fps * np.array([[1.12, 0.88], [0.90, 1.10], [1.06, 0.94]])
    # Case (a): Under-count (k_head = 1), but all 3 roots sit in slots 0..2 -> Brouwer expands to 3!
    slots_exp = np.vstack([pert, np.repeat(pert[:1], 5, axis=0)])
    el_exp = np.array([5.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0])
    pts_exp = infer_scc(scc, u, _StubModel(1, slots_exp, el_exp), CPU, refine_steps=15, verify_brouwer=True)
    assert len(pts_exp) == 3
    # Exact Jacobian stability replaced the deliberately wrong neural class 2 -> 2 stable (0) + 1 saddle (4)
    assert sorted(s for _, s, _ in pts_exp) == sorted(int(s) for s in gt_stabs)
    # With verify_brouwer=False, neural k_head=1 is kept (still with exact Jacobian stability!)
    pts_nob = infer_scc(scc, u, _StubModel(1, slots_exp, el_exp), CPU, refine_steps=15, verify_brouwer=False)
    assert len(pts_nob) == 1 and pts_nob[0][1] in (0, 4)

    # Case (b): Over-count (k_head = 5), slots 0..2 converge to the 3 true roots, others collapse -> Brouwer shrinks to 3!
    slots_shr = np.vstack([pert, pert[:2], pert[:3]])
    el_shr = np.array([5.0, 4.0, 3.0, 2.0, 1.0, -1.0, -2.0, -3.0])
    pts_shr = infer_scc(scc, u, _StubModel(5, slots_shr, el_shr), CPU, refine_steps=15, verify_brouwer=True)
    assert len(pts_shr) == 3
    assert sorted(s for _, s, _ in pts_shr) == sorted(int(s) for s in gt_stabs)
