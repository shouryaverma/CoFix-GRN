"""Tests without cluster data: small untrained networks in the release format, the gap gene networks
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
from assemble import Pipeline, SccNode, decompose_grn, extract_case_labels, scc_batch, thomas_class
from data import (CASE_KEYS, ForcedDataset, N_MAX, build_forced_cache, case_fixed_points, collate_forced,
                  load_composition, n_cases)
from generate import ForcedShard
from model import FilmInjection, ForcedNet, RootNet, forcing_stats, load_forced_net, load_root_net
from solver import solve_draws
from train import EMA, ForcedConfig, RootConfig, SetCriterion, batch_metrics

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
def nets(out_dir):
    """Untrained root and forced networks, saved as release-format checkpoints."""
    torch.manual_seed(0)
    root_cfg = RootConfig(**ARCH)
    forced_cfg = ForcedConfig(**ARCH, m_dim=16, n_u_layers=1, max_ports=4)
    root = RootNet(root_cfg).eval()
    forced = ForcedNet(root, forced_cfg).eval()
    torch.save({"cfg": asdict(root_cfg), "weights": root.state_dict(), "epoch": 0, "best": 0.0}, out_dir / "root.pt")
    weights = {k: v for k, v in forced.state_dict().items() if not k.startswith("backbone.")}
    torch.save({"cfg": asdict(forced_cfg), "weights": weights, "epoch": 0, "best": 0.0}, out_dir / "forced.pt")
    return root, forced, out_dir / "root.pt", out_dir / "forced.pt"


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


@pytest.fixture(scope="module")
def forced_cache(gap, out_dir):
    shard = ForcedShard()
    n_branches = 0
    for path in (gap["B"], gap["A"]):
        for case, dag, labels in _labelled_cases(path):
            assert labels.valid, labels.reason
            shard.add_case(case, dag, labels)
            n_branches += len(labels.branches)
    root = out_dir / "corpus_d"
    (root / "shards").mkdir(parents=True)
    shard.save(root / "shards" / "corpus_c_shard_0000.npz")
    build_forced_cache(str(root), str(root / "cache"))
    return root / "cache", n_branches


# ---------------------------------------------------------------------------
# Decomposition and batches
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
    dag = decompose_grn(chain, np.ones(3), np.ones(3), ones, ones, np.where(chain > 0, 3.0, np.where(chain < 0, 0.1, 1.0)))
    assert [s.genes for s in dag.sccs] == [[0], [1], [2]] and dag.roots == [0]
    assert dag.sccs[1].parents == [0] and dag.sccs[2].parents == [1]
    gap_b = compositions.gap_gene_network("B", "45pct")
    dag = decompose_grn(*gap_b)
    assert [s.genes for s in dag.sccs] == [[0, 1], [2, 3]] and dag.sccs[1].parents == [0]


def test_scc_batch_is_in_the_forced_frame():
    scc = _scc()
    u = np.array([4.0, 1.0, 0.5], np.float32)
    b = scc_batch(scc, u, CPU)
    assert int(b["tc"]) == 3 and bool(b["has_pos_fb"]) and b["P"].shape == (1, 3)
    np.testing.assert_allclose(b["P"][0].numpy(), scc.P * u, rtol=1e-6)
    gain = np.where(scc.adj_intra != 0, np.maximum(scc.F, 1.0), 1.0).prod(axis=0)
    np.testing.assert_allclose(b["xmax"][0].numpy(), 1.05 * scc.P * u * gain, rtol=1e-5)


# ---------------------------------------------------------------------------
# Forced network inputs
# ---------------------------------------------------------------------------
def test_forcing_stats():
    def stats(values):
        u = torch.tensor([values], dtype=torch.float32)
        return forcing_stats(u, torch.ones_like(u, dtype=torch.bool))[0]

    assert stats([0.05, 1.0])[0] > stats([0.95, 1.0])[0]
    np.testing.assert_allclose(stats([2.0, 1.0])[0].item(), stats([0.5, 1.0])[0].item(), rtol=1e-6)
    np.testing.assert_allclose(stats([0.05, 1.0]).numpy(), [abs(np.log(0.05)), abs(np.log(0.05)), 0.5], rtol=1e-5)
    np.testing.assert_allclose(stats([1.0, 1.0, 1.0]).numpy(), [0, 0, 0])


def test_film_injection_touches_only_port_genes():
    torch.manual_seed(0)
    film = FilmInjection(8, 16)
    h = torch.randn(2, 6, 16)
    gene = torch.tensor([[0, 2, -1], [1, -1, -1]], dtype=torch.long)
    out = film(h, torch.randn(2, 8), gene, gene >= 0)
    untouched = torch.ones(2, 6, dtype=torch.bool)
    untouched[0, 0] = untouched[0, 2] = untouched[1, 1] = False
    assert torch.isfinite(out).all() and torch.equal(out[untouched], h[untouched])


def _count_head_inputs(forced, batch):
    rows = []
    hook = forced.forcing_count_head.register_forward_hook(lambda m, a, o: rows.append(a))
    with torch.no_grad():
        forced(batch)
    hook.remove()
    return rows[0]


def test_corpus_batch_and_pipeline_batch_give_the_same_count_inputs(nets):
    """A branch padded inside a Corpus D batch and the same SCC in the pipeline's one-sample batch."""
    _, forced, _, _ = nets
    scc = _scc()
    u = np.array([3.0, 1.0, 0.2], np.float32)

    def pad(a, fill):
        return np.pad(a.astype(np.float32), [(0, N_MAX - a.shape[0])] * a.ndim, constant_values=fill)

    item = {"n": 3, "k": 1, "P": pad(scc.P, 1), "K": pad(scc.K, 1), "adj": pad(scc.adj_intra, 0),
            "T": pad(scc.T, 1), "nh": pad(scc.nh, 1), "F": pad(scc.F, 1), "u": pad(u, 1),
            "fp_state": np.zeros((8, N_MAX), np.float32), "fp_charpoly": np.zeros((8, N_MAX), np.float32),
            "fp_stab": np.full(8, -1, np.int64), "consistent": True, "tc": 3}
    big = dict(item, n=5, adj=np.pad(np.ones((5, 5), np.float32) - np.eye(5, dtype=np.float32), [(0, N_MAX - 5)] * 2))
    a = _count_head_inputs(forced, collate_forced([item, big]))
    b = _count_head_inputs(forced, scc_batch(scc, u, CPU))
    for x, y in zip(a, b):
        assert torch.allclose(x[0].float(), y[0].float(), atol=1e-4)


# ---------------------------------------------------------------------------
# Solver, checkpoints, pipeline
# ---------------------------------------------------------------------------
def test_solver_finds_the_toggle_states():
    adj, P, K, T, nh, F = _toggle()
    gen = torch.Generator()
    gen.manual_seed(0)
    res = solve_draws({"P": P[None], "K": K[None], "adj": adj[None], "T": T[None], "nh": nh[None], "F": F[None]},
                      compositions.GAP_SCFG, 2, gen, CPU)
    assert int(res["counts"][0]) == 3 and bool(res["cons"][0])
    assert int(np.isin(res["stab"], (0, 1)).sum()) == 2


def test_release_format_round_trip(nets):
    root, forced, root_path, forced_path = nets
    root2 = load_root_net(str(root_path), CPU)
    forced2 = load_forced_net(str(forced_path), root2, CPU)
    batch = scc_batch(_scc(), np.array([3.0, 1.0, 0.2], np.float32), CPU)
    with torch.no_grad():
        for k, v in forced(batch).items():
            assert torch.equal(v, forced2(batch)[k]), k


def test_pipeline_on_two_sccs(nets, gap):
    _, _, root_path, forced_path = nets
    pipe = Pipeline([str(root_path)], [str(forced_path)], CPU, 0)
    ds = load_composition(gap["B"])
    out = pipe.predict(*(ds[k][0] for k in CASE_KEYS))
    assert out["n_fps"] >= 1 and out["fps"].shape == (out["n_fps"], 4) and len(out["stab"]) == out["n_fps"]
    assert out["n_calls"] >= 2 and 0.0 < out["confidence"] <= 1.0


# ---------------------------------------------------------------------------
# Labels, Corpus D, training step, evaluation
# ---------------------------------------------------------------------------
def test_branch_labels_sum_to_the_global_count(gap):
    for m, n_sccs in (("A", 1), ("B", 2)):
        for case, dag, labels in _labelled_cases(gap[m]):
            assert len(dag.sccs) == n_sccs and labels.valid, labels.reason
            last = max(b.scc_id for b in labels.branches)
            assert sum(b.k for b in labels.branches if b.scc_id == last) == case["fp_state"].shape[0]


def test_forced_corpus_and_split(forced_cache):
    cache, n_branches = forced_cache
    full = ForcedDataset(str(cache), 16, split="all")
    assert len(full) == n_branches
    batch = collate_forced([full[i] for i in range(len(full))])
    assert batch["P"].shape[0] == n_branches and torch.equal(batch["has_pos_fb"], batch["tc"] != 1)
    tr = ForcedDataset(str(cache), 16, split="train", val_topo_frac=0.5)
    va = ForcedDataset(str(cache), 16, split="val", val_topo_frac=0.5)
    assert len(tr) + len(va) == n_branches


def test_forced_training_step_updates_only_forced_modules(nets, forced_cache):
    _, forced, _, _ = nets
    cache, _ = forced_cache
    cfg = ForcedConfig(**ARCH, m_dim=16, n_u_layers=1, max_ports=4)
    ds = ForcedDataset(str(cache), ARCH["max_fp"], split="all")
    batch = collate_forced([ds[i] for i in range(len(ds))])
    ema = EMA(forced, 0.999)
    forced.train()
    forced.backbone.eval()
    loss, logs, aux = SetCriterion(cfg)(forced(batch), batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in forced.backbone.parameters())
    assert any(p.grad is not None for p in forced.u_omega.parameters())
    forced.zero_grad(set_to_none=True)
    forced.eval()
    with torch.no_grad():
        out = forced(batch)
        pairs = batch_metrics(out, batch, SetCriterion(cfg)(out, batch)[2], 3)
    assert "count_exact" in pairs and "refined_converged" in pairs
    assert all(torch.equal(ema.shadow[k], v) for k, v in forced.state_dict().items() if k.startswith("backbone."))


def test_evaluation_commands(nets, gap, out_dir):
    _, _, root_path, forced_path = nets
    out_csv = out_dir / "eval_B_r5.csv"
    evaluate.main(["pipeline", "--root", str(root_path), "--forced", str(forced_path), "--eval_dir", str(gap["B"]),
                   "--refine_steps", "5", "--out_csv", str(out_csv), "--no_cuda"])
    rows = list(csv.DictReader(open(out_csv)))
    assert len(rows) == 3 and {"confidence", "n_calls", "fp_hits_random"} <= set(rows[0])
    evaluate.main(["gap_gene", "--root", str(root_path), "--forced", str(forced_path), "--data_base",
                   str(out_dir / "real_grn"), "--refine_steps", "0", "--out_json", str(out_dir / "gap.json"),
                   "--no_cuda"])
    assert (out_dir / "gap.json").exists()
