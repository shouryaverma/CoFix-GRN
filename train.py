"""Training and evaluation of the root and forced networks, and their set-prediction loss.

    python train.py --net root --mode cache --corpus_dir work/full/corpusA --cache_dir work/full/corpusA/cache
    python train.py --net root --mode train --cache_dir work/full/corpusA/cache --out_dir work/train/root_seed0
    python train.py --net forced --mode cache --corpus_dir work/full/corpusD --cache_dir work/full/corpusD/cache
    python train.py --net forced --mode train --root_ckpt work/train/root_seed0/best.pt \
        --cache_dir work/full/corpusD/cache --out_dir work/train/forced_seed0
    python train.py --net forced --mode eval --root_ckpt release/root_seed0.pt --ckpt release/forced_seed0.pt \
        --cache_dir work/full/corpusD/cache --out_dir logs/train --eval_split val

Defaults are the release configuration. best.pt is a release-format checkpoint (EMA weights; a
forced network without its backbone); last.pt holds the full training state for resuming.
"""
import argparse
import contextlib
import csv
import json
import math
import os
import random
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
import torch.nn.functional as Fnn
from scipy.optimize import linear_sum_assignment

from data import (N_MAX, SPLIT_TEST, SPLIT_TRAIN, SPLIT_VAL, build_forced_cache, build_root_cache,
                  describe_forced, describe_root, make_forced_loader, make_root_loader)
from model import (CHARPOLY_SCALE, LOG_SPAN, ForcedNet, RootNet, decode_charpoly, decode_position,
                   decode_slots, encode_charpoly, encode_position, graph_rate_scale, hill_residual,
                   load_forced_net, load_root_net, newton_refine)

ROOT_SPLITS = {"train": SPLIT_TRAIN, "val": SPLIT_VAL, "test": SPLIT_TEST}


# ---------------------------------------------------------------------------
# 1. Config
# ---------------------------------------------------------------------------
@dataclass
class Config:
    mode: str = "train"                 # cache | train | eval
    corpus_dir: str = ""                # cache: generator output
    cache_dir: str = ""
    out_dir: str = ""
    ckpt: str = ""                      # eval: checkpoint
    eval_split: str = "val"             # root: train | val | test; forced: train | val | all
    eval_max_samples: int = 0           # 0: every sample of the split
    max_fp: int = 16                    # decoder slots; samples with more fixed points are dropped
    max_val_samples: int = 20000
    sampler_power: float = 0.5          # sample weight count(n) ** -power
    sampler_kpower: float = 0.0         # times n_fp ** kpower
    num_workers: int = 8
    seed: int = 0
    steps_per_epoch: int = 2000
    epochs: int = 60
    log_every: int = 100
    weight_decay: float = 0.05
    min_lr_frac: float = 0.02
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    refine_steps: int = 3               # Newton steps of the refined_converged metric
    amp: bool = True
    resume: bool = True
    d_model: int = 256                  # root architecture; a forced network copies its root's
    n_gnn_layers: int = 6
    n_attn_layers: int = 1
    n_dec_layers: int = 4
    n_heads: int = 8
    dropout: float = 0.1
    cost_exist: float = 1.0             # matching costs
    cost_pos: float = 5.0
    cost_cp: float = 2.0
    cost_stab: float = 1.0
    w_exist: float = 1.0                # loss weights
    w_pos: float = 5.0
    w_cp: float = 2.0
    w_stab: float = 1.0
    w_count: float = 3.0
    w_count_kscale: float = 0.0         # count instance weight k * kscale + 1
    w_exist_cnt: float = 0.5            # (sum sigmoid(exist) - k)^2 on consistent samples
    count_focal_gamma: float = 2.0      # count CE times (1 - p_true) ** gamma
    w_phys: float = 1.0
    eos_coef: float = 0.5               # weight of unmatched slots in the existence loss
    huber_beta: float = 0.05
    gate_tau: float = 0.02              # residual above which an unmatched slot is a true negative
    dup_tol: float = 0.02               # position distance below which an unmatched slot is a duplicate


@dataclass
class RootConfig(Config):
    batch_size: int = 256
    lr: float = 3e-4
    warmup_steps: int = 1000
    w_thomas: float = 0.5
    count_detach: bool = False          # False: the count loss also trains the backbone


@dataclass
class ForcedConfig(Config):
    root_ckpt: str = ""
    batch_size: int = 128
    lr: float = 5e-5
    warmup_steps: int = 300
    w_thomas: float = 0.0
    val_topo_frac: float = 0.1          # share of SCC topologies held out for validation
    only_solved_val: bool = True
    m_dim: int = 128
    n_u_layers: int = 2
    max_ports: int = 8


def as_bool(s):
    return str(s).lower() in ("1", "true", "yes", "y")


def parse_config(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--net", choices=("root", "forced"), required=True)
    known, rest = pre.parse_known_args(argv)
    C = RootConfig if known.net == "root" else ForcedConfig
    ap = argparse.ArgumentParser()
    for f in fields(C):
        ap.add_argument(f"--{f.name}", type=as_bool if isinstance(f.default, bool) else type(f.default),
                        default=f.default)
    return known.net, C(**vars(ap.parse_args(rest)))


# ---------------------------------------------------------------------------
# 2. Loss
# ---------------------------------------------------------------------------
@torch.no_grad()
def match_slots(cost, fp_mask):
    """Hungarian assignment of targets to slots; [B, K] target index per slot, -1 if unmatched."""
    B, K, _ = cost.shape
    cost_np = np.nan_to_num(cost.float().cpu().numpy(), nan=1e6, posinf=1e6, neginf=-1e6)
    counts = fp_mask.sum(1).cpu().numpy()
    out = np.full((B, K), -1, dtype=np.int64)
    for b in range(B):
        kb = int(counts[b])
        if kb:
            rows, cols = linear_sum_assignment(cost_np[b, :, :kb])
            out[b, rows] = cols
    return torch.from_numpy(out).to(cost.device)


class SetCriterion:
    """exist BCE (unmatched slots of incomplete label sets penalised only when duplicate or off the
    ODE), Huber position / charpoly / residual and stability CE on matched slots, focal count CE on
    Brouwer-consistent samples, soft-count consistency, Thomas term (no positive loop: at most one
    stable fixed point)."""

    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, out, batch):
        with torch.autocast(device_type=batch["P"].device.type, enabled=False):
            return self._compute(out, batch)

    @staticmethod
    def _matched_mean(per_slot, mw):
        return ((per_slot * mw).sum(1) / mw.sum(1).clamp_min(1.0)).mean()

    @torch.no_grad()
    def _match(self, exist_logit, stab_logit, pos, cp, tgt_pos, tgt_cp, tgt_stab, fp_mask, nm):
        cfg = self.cfg
        K = pos.shape[1]
        m = nm[:, None, None, :]
        den = m.sum(-1).clamp_min(1.0)
        c_pos = ((pos.unsqueeze(2) - tgt_pos.unsqueeze(1)).abs() * m).sum(-1) / den
        c_cp = ((cp.unsqueeze(2) - tgt_cp.unsqueeze(1)).abs() * m).sum(-1) / den
        prob = torch.softmax(stab_logit, dim=-1)
        p_cls = torch.gather(prob, 2, tgt_stab.clamp_min(0).unsqueeze(1).expand(-1, K, -1))
        cost = (-cfg.cost_exist * torch.sigmoid(exist_logit).unsqueeze(2) + cfg.cost_pos * c_pos
                + cfg.cost_cp * c_cp - cfg.cost_stab * p_cls)
        dist_min = c_pos.masked_fill(~fp_mask.unsqueeze(1), float("inf")).min(dim=2).values
        return match_slots(cost, fp_mask), dist_min

    def _compute(self, out, batch):
        cfg = self.cfg
        out = {k: v.float() for k, v in out.items()}
        P, Kd, xmax = batch["P"].float(), batch["K"].float(), batch["xmax"].float()
        T, nh, fold = batch["T"].float(), batch["nh"].float(), batch["F"].float()
        adj = batch["adj"]
        node_mask = batch["node_mask"]
        nm = node_mask.float()
        n_valid = nm.sum(-1).clamp_min(1.0)
        fp_mask = batch["fp_mask"]
        B, nb = node_mask.shape
        K = out["exist_logit"].shape[1]

        rate = graph_rate_scale(Kd, nm)
        tgt_pos = encode_position(batch["fp_state"].float(), xmax.unsqueeze(1))
        tgt_cp = encode_charpoly(batch["fp_charpoly"].float(), rate)
        tgt_stab = batch["fp_stab"]
        pos, cp = out["pos"], out["charpoly"][..., :nb]
        exist_logit, stab_logit = out["exist_logit"], out["stab_logit"]

        slot_target, dist_min = self._match(exist_logit.detach(), stab_logit.detach(), pos.detach(),
                                            cp.detach(), tgt_pos, tgt_cp, tgt_stab, fp_mask, nm)
        matched = slot_target >= 0
        mw = matched.float()
        idx = slot_target.clamp_min(0)
        a_pos = torch.gather(tgt_pos, 1, idx.unsqueeze(-1).expand(-1, -1, nb))
        a_cp = torch.gather(tgt_cp, 1, idx.unsqueeze(-1).expand(-1, -1, nb))
        a_stab = torch.gather(tgt_stab, 1, idx).clamp_min(0)

        res = hill_residual(decode_position(pos, xmax.unsqueeze(1)), P, Kd, xmax, adj, T, nh, fold)
        res_slot = (res.abs() * nm.unsqueeze(1)).sum(-1) / n_valid.unsqueeze(1)

        def slot_mean(per_node):
            return self._matched_mean((per_node * nm.unsqueeze(1)).sum(-1) / n_valid.unsqueeze(1), mw)

        beta = cfg.huber_beta
        l_pos = slot_mean(Fnn.smooth_l1_loss(pos, a_pos, beta=beta, reduction="none"))
        l_cp = slot_mean(Fnn.smooth_l1_loss(cp, a_cp, beta=beta, reduction="none"))
        l_phys = slot_mean(Fnn.smooth_l1_loss(res, torch.zeros_like(res), beta=beta, reduction="none"))
        ce = Fnn.cross_entropy(stab_logit.reshape(B * K, -1), a_stab.reshape(-1), reduction="none").view(B, K)
        l_stab = self._matched_mean(ce, mw)

        bce = Fnn.binary_cross_entropy_with_logits(exist_logit, mw, reduction="none")
        cons = batch["consistent"].float().unsqueeze(1)
        true_negative = ((res_slot.detach() > cfg.gate_tau) | (dist_min < cfg.dup_tol)).float()
        neg_w = cfg.eos_coef * (cons + (1.0 - cons) * true_negative)
        w = torch.where(matched, torch.ones_like(neg_w), neg_w)
        l_exist = ((bce * w).sum(1) / w.sum(1).clamp_min(1e-6)).mean()

        cons1 = batch["consistent"].float()
        k_true = batch["k"].clamp(max=out["count_logit"].shape[-1] - 1)
        stable_true = ((tgt_stab == 0) | (tgt_stab == 1)).sum(1).clamp(max=K)
        ce_k = Fnn.cross_entropy(out["count_logit"], k_true, reduction="none")
        ce_s = Fnn.cross_entropy(out["stable_count_logit"], stable_true, reduction="none")
        if cfg.count_focal_gamma > 0.0:
            with torch.no_grad():
                pt_k = torch.softmax(out["count_logit"].detach(), dim=-1).gather(
                    1, k_true.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
            ce_k = (1.0 - pt_k).pow(cfg.count_focal_gamma) * ce_k
        k_wt = k_true.float() * cfg.w_count_kscale + 1.0
        l_count = ((ce_k + ce_s) * cons1 * k_wt).sum() / (cons1 * k_wt).sum().clamp_min(1.0)
        soft_cnt = torch.sigmoid(exist_logit).sum(1)
        l_exist_cnt = ((soft_cnt - k_true.float()).pow(2) * cons1).sum() / cons1.sum().clamp_min(1.0)

        p_stable = torch.softmax(stab_logit, dim=-1)[..., :2].sum(-1)
        exp_stable = (torch.sigmoid(exist_logit) * p_stable).sum(1)
        nopos = (~batch["has_pos_fb"]).float()
        l_thomas = (torch.relu(exp_stable - 1.0) * nopos).sum() / nopos.sum().clamp_min(1.0)

        total = (cfg.w_exist * l_exist + cfg.w_pos * l_pos + cfg.w_cp * l_cp + cfg.w_stab * l_stab
                 + cfg.w_count * l_count + cfg.w_phys * l_phys + cfg.w_thomas * l_thomas
                 + cfg.w_exist_cnt * l_exist_cnt)
        logs = {"total": total, "exist": l_exist, "pos": l_pos, "cp": l_cp, "stab": l_stab,
                "count": l_count, "phys": l_phys, "thomas": l_thomas, "exist_cnt": l_exist_cnt}
        aux = {"matched": matched, "a_pos": a_pos.detach(), "a_cp": a_cp.detach(), "a_stab": a_stab,
               "res_slot": res_slot.detach(), "rate": rate}
        return total, {k: v.detach() for k, v in logs.items()}, aux


# ---------------------------------------------------------------------------
# 3. Metrics (per-sample numerators and denominators; counts on Brouwer-consistent samples)
# ---------------------------------------------------------------------------
@torch.no_grad()
def batch_metrics(out, batch, aux, refine_steps=0):
    out = {k: v.float() for k, v in out.items()}
    node_mask = batch["node_mask"]
    nm = node_mask.float()
    B, nb = node_mask.shape
    K = out["exist_logit"].shape[1]
    n_valid = nm.sum(-1).clamp_min(1.0)
    cons = batch["consistent"]
    consf = cons.float()
    matched = aux["matched"]
    mf = matched.float()

    pred_exist = decode_slots(out)
    pred_cls = out["stab_logit"].argmax(-1)
    n_pred = pred_exist.sum(1)
    n_pred_stable = (pred_exist & (pred_cls <= 1)).sum(1)
    tgt_stab = batch["fp_stab"]
    stable_true = ((tgt_stab == 0) | (tgt_stab == 1)).sum(1)
    k_true = batch["k"]
    nopos = (~batch["has_pos_fb"]).float()

    def slot_error(pred, tgt):
        return ((pred - tgt).abs() * nm.unsqueeze(1)).sum(-1) / n_valid.unsqueeze(1)

    def slot_abs(pred, tgt):
        return (slot_error(pred, tgt) * mf).sum(1)

    cp_pred = out["charpoly"][..., :nb]
    n_idx = (batch["n"] - 1).view(B, 1, 1).expand(-1, K, 1)
    c_n = torch.gather(decode_charpoly(cp_pred, aux["rate"]), 2, n_idx).squeeze(-1)    # det(-J)
    a_cn = torch.gather(aux["a_cp"], 2, n_idx).squeeze(-1)
    brouwer_sum = (torch.sign(c_n) * pred_exist.float()).sum(1)
    probs = torch.sigmoid(out["exist_logit"])
    n_low, n_high = (probs > 0.3).sum(1), (probs > 0.7).sum(1)
    pos_decades = slot_error(out["pos"], aux["a_pos"]) * LOG_SPAN / math.log(10.0)
    n_matched = mf.sum(1)
    pairs = {
        "count_exact": (((n_pred == k_true) & cons).float(), consf),
        "count_exact_t03": (((n_low == k_true) & cons).float(), consf),
        "count_exact_t07": (((n_high == k_true) & cons).float(), consf),
        "regime_acc": (((n_pred_stable.clamp(max=3) == stable_true.clamp(max=3)) & cons).float(), consf),
        "stable_binary_acc": ((((pred_cls <= 1) == (aux["a_stab"] <= 1)) & matched).sum(1).float(), n_matched),
        "fp_within_half_decade": (((pos_decades < 0.5) & matched).sum(1).float(), n_matched),
        "brouwer_idx_acc": (((torch.sign(c_n) == torch.sign(a_cn)) & matched).sum(1).float(), n_matched),
        "count_abs_err": ((n_pred - k_true).abs().float() * consf, consf),
        "count_head_exact": (((out["count_logit"].argmax(-1) == k_true) & cons).float(), consf),
        "stable_count_exact": (((n_pred_stable == stable_true) & cons).float(), consf),
        "stable_count_head_exact": (((out["stable_count_logit"].argmax(-1) == stable_true) & cons).float(), consf),
        "fp_recall": ((pred_exist & matched).sum(1).float(), n_matched),
        "slot_precision_consistent": ((pred_exist & matched).sum(1).float() * consf, pred_exist.sum(1).float() * consf),
        "stab_acc": (((pred_cls == aux["a_stab"]) & matched).sum(1).float(), n_matched),
        "pos_decades": (slot_abs(out["pos"], aux["a_pos"]) * LOG_SPAN / math.log(10.0), n_matched),
        "cp_symlog_err": (slot_abs(cp_pred, aux["a_cp"]) * CHARPOLY_SCALE, n_matched),
        "phys_residual": ((aux["res_slot"] * mf).sum(1), n_matched),
        "brouwer_consistent": ((brouwer_sum == 1).float(), torch.ones(B, device=nm.device)),
        "thomas_violation": ((n_pred_stable > 1).float() * nopos, nopos),
    }
    if refine_steps > 0:
        P, Kd, xmax = batch["P"].float(), batch["K"].float(), batch["xmax"].float()
        T, nh, fold = batch["T"].float(), batch["nh"].float(), batch["F"].float()
        x = decode_position(out["pos"], xmax.unsqueeze(1))
        x = newton_refine(x, P, Kd, xmax, batch["adj"], T, nh, fold, node_mask, refine_steps)
        res = hill_residual(x, P, Kd, xmax, batch["adj"], T, nh, fold).abs() * nm.unsqueeze(1)
        converged = res.max(dim=-1).values < 1e-6
        pairs["refined_converged"] = ((pred_exist & converged).sum(1).float(), pred_exist.sum(1).float())
    return pairs


class MetricAccumulator:
    """Ratios of totals, overall and per group (n, draw phase, consistency, positive loop)."""

    GROUP_SIZES = {"n": N_MAX + 1, "phase": 3, "consistent": 2, "has_pos_fb": 2}

    def __init__(self):
        self.num, self.den = {}, {}

    def update(self, pairs, batch):
        labels = {g: batch[g].detach().cpu().numpy().astype(np.int64) for g in self.GROUP_SIZES}
        for name, (num, den) in pairs.items():
            num = num.detach().float().cpu().numpy().astype(np.float64)
            den = den.detach().float().cpu().numpy().astype(np.float64)
            for g, size in self.GROUP_SIZES.items():
                key = (name, g)
                self.num[key] = self.num.get(key, np.zeros(size)) + np.bincount(labels[g], weights=num, minlength=size)
                self.den[key] = self.den.get(key, np.zeros(size)) + np.bincount(labels[g], weights=den, minlength=size)

    def compute(self):
        overall, grouped = {}, {}
        for (name, g), nu in self.num.items():
            de = self.den[(name, g)]
            if g == "n":
                overall[name] = float(nu.sum() / max(de.sum(), 1e-9))
            grouped.setdefault(name, {})[g] = {int(v): float(nu[v] / de[v]) for v in range(len(nu)) if de[v] > 0}
        return overall, grouped


class CalibrationTable:
    """Reliability of the slot existence probability on Brouwer-consistent samples."""

    def __init__(self, bins=10):
        self.bins = bins
        self.count = np.zeros(bins)
        self.positive = np.zeros(bins)
        self.prob_sum = np.zeros(bins)

    @torch.no_grad()
    def update(self, out, aux, batch):
        p = torch.sigmoid(out["exist_logit"].float())
        use = batch["consistent"].unsqueeze(1).expand_as(p)
        if not use.any():
            return
        b = (p * self.bins).long().clamp(max=self.bins - 1)[use].cpu().numpy()
        self.count += np.bincount(b, minlength=self.bins)
        self.positive += np.bincount(b, weights=aux["matched"].float()[use].cpu().numpy(), minlength=self.bins)
        self.prob_sum += np.bincount(b, weights=p[use].cpu().numpy().astype(np.float64), minlength=self.bins)

    def compute(self):
        total = max(self.count.sum(), 1.0)
        rows, ece = [], 0.0
        for i in range(self.bins):
            if self.count[i] == 0:
                continue
            mean_p = self.prob_sum[i] / self.count[i]
            frac = self.positive[i] / self.count[i]
            ece += self.count[i] / total * abs(mean_p - frac)
            rows.append({"bin": i, "count": int(self.count[i]), "mean_prob": float(mean_p),
                         "matched_fraction": float(frac)})
        return {"ece": float(ece), "bins": rows}


@torch.no_grad()
def label_residual(batch):
    """Relative ODE residual of the stored fixed points under the stored parameters."""
    res = hill_residual(batch["fp_state"].float().clamp_min(1e-30), batch["P"].float(), batch["K"].float(),
                        batch["xmax"].float(), batch["adj"], batch["T"].float(), batch["nh"].float(),
                        batch["F"].float())
    return res.abs()[batch["fp_mask"].unsqueeze(-1) & batch["node_mask"].unsqueeze(1)]


# ---------------------------------------------------------------------------
# 4. Utilities
# ---------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def autocast_ctx(cfg, device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.amp and device.type == "cuda")


def build_optimizer(model, cfg):
    """AdamW; no weight decay on biases and normalisation parameters."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (no_decay if p.ndim < 2 else decay).append(p)
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95))


def build_scheduler(opt, cfg):
    """Linear warmup, then cosine decay to min_lr_frac of the peak."""
    total = cfg.epochs * cfg.steps_per_epoch

    def lr_lambda(step):
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        prog = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
        return cfg.min_lr_frac + (1.0 - cfg.min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


class EMA:
    """Moving average of the trainable weights; frozen weights are copied exactly."""

    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.trainable = {n for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point and k in self.trainable:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)

    @contextlib.contextmanager
    def applied(self, model):
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        try:
            yield
        finally:
            model.load_state_dict(backup)


def set_train_mode(model):
    if isinstance(model, ForcedNet):
        # As the released forced networks were trained: the backbone stays in eval mode and the
        # forcing count head is not reset, so after the first validation it trains in eval mode.
        model.backbone.eval()
        model.phi_psi.train()
        model.a_eta.train()
        model.u_omega.train()
    else:
        model.train()


def describe_model(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parameters {total / 1e6:.2f}M, trainable {trainable / 1e6:.2f}M", flush=True)
    for name, module in model.named_children():
        n = sum(p.numel() for p in module.parameters())
        if n:
            print(f"   {name:<20s} {n / 1e6:7.3f}M", flush=True)


def format_metrics(overall):
    keys = ("count_exact", "regime_acc", "stable_count_exact", "fp_recall", "stab_acc", "pos_decades",
            "brouwer_idx_acc", "brouwer_consistent", "thomas_violation", "refined_converged")
    return " ".join(f"{k} {overall[k]:.4f}" for k in keys if k in overall)


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def write_json(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)


@torch.no_grad()
def evaluate(model, criterion, loader, device, cfg):
    model.eval()
    acc, calib = MetricAccumulator(), CalibrationTable()
    loss_sum, n_batches = {}, 0
    for batch in loader:
        batch = to_device(batch, device)
        with autocast_ctx(cfg, device):
            out = model(batch)
        _, logs, aux = criterion(out, batch)
        for k, v in logs.items():
            loss_sum[k] = loss_sum.get(k, 0.0) + float(v)
        acc.update(batch_metrics(out, batch, aux, cfg.refine_steps), batch)
        calib.update(out, aux, batch)
        n_batches += 1
    overall, grouped = acc.compute()
    return {k: v / max(n_batches, 1) for k, v in loss_sum.items()}, overall, grouped, calib.compute()


@torch.no_grad()
def check_labels(loader, device):
    """ODE residual of the stored fixed points in the first batch (> 1e-3 means corrupt labels)."""
    r = label_residual(to_device(next(iter(loader)), device))
    if r.numel() == 0:
        print("label check: no fixed points in the first batch", flush=True)
        return
    print(f"label check: |relative ODE residual| median {r.median().item():.2e}  p99 "
          f"{torch.quantile(r.float(), 0.99).item():.2e}  above 1e-3 {(r > 1e-3).float().mean().item():.3f}",
          flush=True)
    if r.median().item() > 1e-3:
        print("WARNING: stored fixed points do not satisfy the ODE under the stored parameters.", flush=True)


# ---------------------------------------------------------------------------
# 5. Modes
# ---------------------------------------------------------------------------
def run_train(net, cfg):
    set_seed(cfg.seed)
    device = get_device()
    os.makedirs(cfg.out_dir, exist_ok=True)
    if net == "root":
        train_ds, train_loader = make_root_loader(cfg, SPLIT_TRAIN, train=True)
        val_ds, val_loader = make_root_loader(cfg, SPLIT_VAL, train=False)
        describe_root(train_ds, "train")
        describe_root(val_ds, "val")
        check_labels(val_loader, device)
        model = RootNet(cfg).to(device)
    else:
        train_ds, train_loader = make_forced_loader(cfg, train=True, split="train")
        val_ds, val_loader = make_forced_loader(cfg, train=False, split="val", only_solved=cfg.only_solved_val)
        describe_forced(train_ds, "train")
        describe_forced(val_ds, "val")
        root = load_root_net(cfg.root_ckpt, device)
        if root.arch["max_fp"] != cfg.max_fp:
            raise ValueError(f"root max_fp {root.arch['max_fp']} differs from max_fp {cfg.max_fp}")
        for k, v in root.arch.items():
            setattr(cfg, k, v)
        model = ForcedNet(root, cfg).to(device)
    write_json(os.path.join(cfg.out_dir, "config.json"), asdict(cfg))
    print(f"device {device}", flush=True)

    criterion = SetCriterion(cfg)
    opt = build_optimizer(model, cfg)
    sched = build_scheduler(opt, cfg)
    ema = EMA(model, cfg.ema_decay)
    # The forced networks were trained with a GradScaler (a no-op for bf16 without overflow).
    scaler = torch.amp.GradScaler("cuda", enabled=net == "forced" and cfg.amp and device.type == "cuda")
    params = [p for p in model.parameters() if p.requires_grad]
    describe_model(model)

    start_epoch, best = 0, -float("inf")
    last_path = os.path.join(cfg.out_dir, "last.pt")
    best_path = os.path.join(cfg.out_dir, "best.pt")
    if cfg.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best = ck["epoch"], ck["best"]
        print(f"resumed at epoch {start_epoch}", flush=True)

    log_path = os.path.join(cfg.out_dir, "log.csv")
    for epoch in range(start_epoch, cfg.epochs):
        set_train_mode(model)
        window, n_window, epoch_sum, n_epoch = {}, 0, {}, 0
        for it, batch in enumerate(train_loader):
            batch = to_device(batch, device)
            with autocast_ctx(cfg, device):
                out = model(batch)
                loss, logs, _ = criterion(out, batch)
            if not torch.isfinite(loss):
                print(f"non-finite loss at epoch {epoch} iteration {it}; step skipped", flush=True)
                opt.zero_grad(set_to_none=True)
                sched.step()
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            logs["grad_norm"] = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip).detach()
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            for k, v in logs.items():
                window[k] = window.get(k, 0.0) + v
                epoch_sum[k] = epoch_sum.get(k, 0.0) + v
            n_window += 1
            n_epoch += 1
            if (it + 1) % cfg.log_every == 0:
                msg = " ".join(f"{k} {(v / n_window).item():.4f}" for k, v in window.items())
                print(f"epoch {epoch + 1} it {it + 1}/{cfg.steps_per_epoch} lr {sched.get_last_lr()[0]:.2e} | {msg}",
                      flush=True)
                window, n_window = {}, 0

        with ema.applied(model):
            val_losses, overall, _, calib = evaluate(model, criterion, val_loader, device, cfg)
        row = {"epoch": epoch + 1, "lr": sched.get_last_lr()[0]}
        row.update({f"train/loss_{k}": (v / max(n_epoch, 1)).item() for k, v in epoch_sum.items()})
        row.update({f"val/loss_{k}": v for k, v in val_losses.items()})
        row.update({f"val/{k}": v for k, v in overall.items()})
        row["val/exist_ece"] = calib["ece"]
        print(f"epoch {epoch + 1} | val loss {val_losses['total']:.4f} | {format_metrics(overall)}"
              f" | ece {calib['ece']:.4f}", flush=True)
        append_csv(log_path, row)

        score = overall["count_exact"] + overall["fp_recall"]     # not the validation loss, which overfits early
        if score > best:
            best = score
            weights = {k: v for k, v in ema.shadow.items() if not k.startswith("backbone.")}
            torch.save({"cfg": asdict(cfg), "weights": weights, "epoch": epoch + 1, "best": best}, best_path)
        torch.save({"model": model.state_dict(), "ema": ema.shadow, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch + 1,
                    "best": best, "cfg": asdict(cfg)}, last_path)


def run_eval(net, cfg):
    set_seed(cfg.seed)
    device = get_device()
    if net == "root":
        if cfg.eval_split not in ROOT_SPLITS:
            raise ValueError(f"eval_split must be one of {sorted(ROOT_SPLITS)}")
        model = load_root_net(cfg.ckpt, device)
        ds, loader = make_root_loader(cfg, ROOT_SPLITS[cfg.eval_split], train=False, max_samples=cfg.eval_max_samples)
        describe_root(ds, cfg.eval_split)
    else:
        model = load_forced_net(cfg.ckpt, load_root_net(cfg.root_ckpt, device), device)
        ds, loader = make_forced_loader(cfg, train=False, split=cfg.eval_split,
                                        only_solved=cfg.eval_split == "val" and cfg.only_solved_val,
                                        max_samples=cfg.eval_max_samples)
        describe_forced(ds, cfg.eval_split)
    losses, overall, grouped, calib = evaluate(model, SetCriterion(cfg), loader, device, cfg)
    print(f"checkpoint {cfg.ckpt}")
    print("loss    : " + " ".join(f"{k} {v:.4f}" for k, v in losses.items()))
    print("metrics : " + format_metrics(overall))
    print(f"existence ECE {calib['ece']:.4f}")
    os.makedirs(cfg.out_dir, exist_ok=True)
    out_path = os.path.join(cfg.out_dir, f"eval_{net}_{cfg.eval_split}.json")
    write_json(out_path, {"checkpoint": cfg.ckpt, "split": cfg.eval_split, "samples": len(ds), "loss": losses,
                          "overall": overall, "by_group": grouped, "calibration": calib})
    print(f"wrote {out_path}")


def main():
    net, cfg = parse_config()
    if cfg.mode == "cache":
        if net == "root":
            build_root_cache(cfg.corpus_dir, cfg.cache_dir, cfg.max_fp)
        else:
            build_forced_cache(cfg.corpus_dir, cfg.cache_dir)
    elif cfg.mode == "train":
        run_train(net, cfg)
    elif cfg.mode == "eval":
        run_eval(net, cfg)
    else:
        raise ValueError("mode must be cache, train or eval")


if __name__ == "__main__":
    main()
