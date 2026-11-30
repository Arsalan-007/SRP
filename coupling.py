"""
coupling.py  —  SRP v4, notebooks 22, 25, 26

A pack of K experts with SEPARATE embeddings and heads (hetero.HeteroExpert, today's fixed
settings by default), trained JOINTLY with an adjustable amount of coupling. Separate heads
matter: v4's shared prediction head is itself a parameter coupling and would confound any
statement about loss coupling.

The ensemble prediction is the mean of the members' outputs: the mean prediction
(regression) or the mean LOGITS (classification; the normalised geometric mean of the members'
probabilities, the "centroid" for which cross-entropy has an exact ambiguity decomposition,
Wood et al. 2023).

Losses (`loss=`)
----------------
"beta"         Per-member coupling via a stop-gradient mix (Direction 3). The forward value is
               the ordinary ensemble F; member i only receives a share beta_i of its gradient:
                   F_beta = (1/K) sum_i [beta_i f_i + (1 - beta_i) sg(f_i)]
                   L      = (1/K) sum_i (1 - beta_i) l(f_i, y)  +  l(F_beta, y)
               d L / d f_i = (1/K) [(1 - beta_i) l'(f_i) + beta_i l'(F)]. With every beta_i = beta
               this is Jeffares et al.'s (NeurIPS 2023) interpolation: beta = 0 independent
               training, beta = 1 joint training of the ensemble output. Bounded below by 0 for
               every beta in [0, 1].
               schedule = None | "decouple" (beta_0 -> 0 linearly over tau epochs)
                               | "recouple" (0 -> beta_0, the control)
               adaptive = True: per-member beta_i <- clip(beta_i - eta * g_i, 0, beta_max), with
               g_i = (DIV_i(train) - DIV_i(val)) / DIV_i(train), member i's ambiguity about the
               centroid on training rows vs validation rows. Learner collusion inflates the
               training term only, so a positive gap DECOUPLES that member.
"logit_ncl"    (1/K) sum_i CE_i - lam * (1/K) sum_i mean ||z_i - zbar||^2  on LOGITS: notebooks
               11-12's classification NCL. Unbounded below; expected to diverge (positive control).
"centroid_kl"  (1/K) sum_i CE_i - lam * (1/K) sum_i KL(qbar || q_i), qbar = centroid. Exact identity:
               (1/K) sum KL(qbar||q_i) = -ln sum_c prod_i q_ic^(1/K) = mean CE_i - CE(qbar), so the
               loss equals (1 - lam) * mean CE_i + lam * CE(qbar) >= 0 for lam <= 1 — bounded, and
               (stated openly) the SAME family as "beta" with a global beta = lam.
               For regression it is Liu & Yao's NCL (= ncl.py).
"js_free"      (1/K) sum_i CE_i(train) - lam * E_{x~} JS(x~), with the generalised Jensen-Shannon
               divergence JS = H(mean_i q_i) - mean_i H(q_i) <= ln K evaluated on SYNTHETIC rows x~
               (swap noise: each feature replaced, with prob. `swap_p`, by the same feature of
               another row in the batch). Diversity is rewarded only where no label constrains the
               members (Direction 6, label-free). Classification only. Bounded below by -lam ln K.

Self-test:  python coupling.py
"""

import copy
import math
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hetero import FIXED_HPARAMS, HeteroExpert, _criterion
from weak_learners import make_feature_subsets

__all__ = ["CoupledPack", "train_coupled", "combine_outputs", "member_logq", "centroid_div",
           "LOSSES"]

LOSSES = ("beta", "logit_ncl", "centroid_kl", "js_free")


class CoupledPack(nn.Module):
    def __init__(self, n_features: int, output_dim: int, num_experts: int = 16,
                 feature_frac: float = 0.7, seed: int = 0, hparams: Optional[List[Dict]] = None,
                 hidden_dim: int = 16, embed_dim: int = 32, d_embedding: int = 8,
                 n_frequencies: int = 16, activation: str = "gelu"):
        super().__init__()
        hparams = hparams or [dict(FIXED_HPARAMS) for _ in range(num_experts)]
        subsets = make_feature_subsets(n_features, len(hparams), feature_frac=feature_frac, seed=seed,
                                       ensure_coverage=True)
        self.experts = nn.ModuleList([
            HeteroExpert(subsets[i], output_dim, h["depth"], h["dropout"], h["sigma"], hidden_dim=hidden_dim,
                         embed_dim=embed_dim, d_embedding=d_embedding, n_frequencies=n_frequencies,
                         activation=activation) for i, h in enumerate(hparams)])
        self.K = len(hparams)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, K) or (B, K, C) raw member outputs."""
        return torch.stack([e(x) for e in self.experts], 1)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Ensemble arithmetic
# ---------------------------------------------------------------------------
def combine_outputs(Z: torch.Tensor, task: str) -> torch.Tensor:
    """Mean prediction (regression), mean logit (binary), log-softmax of mean logits (multiclass)."""
    m = Z.mean(1)
    return m.log_softmax(-1) if task == "multiclass" else m


def member_logq(Z: torch.Tensor, task: str) -> torch.Tensor:
    """(B, K, C) member log-probabilities; binary logits become 2 classes."""
    if task == "binary":
        z = Z.float()
        return torch.stack([F.logsigmoid(-z), F.logsigmoid(z)], -1)
    return Z.float().log_softmax(-1)


def centroid_div(Z: torch.Tensor, task: str, per_member: bool = False) -> torch.Tensor:
    """Ambiguity about the centroid, per row: (f_i - fbar)^2 (regression) or KL(qbar || q_i)."""
    if task == "regression":
        d = (Z.float() - Z.float().mean(1, keepdim=True)) ** 2           # (B, K)
        return d if per_member else d.mean(1)
    lq = member_logq(Z, task)                                            # (B, K, C)
    lbar = lq.mean(1)
    lqbar = lbar - torch.logsumexp(lbar, -1, keepdim=True)               # log centroid
    if per_member:
        return (lqbar.exp().unsqueeze(1) * (lqbar.unsqueeze(1) - lq)).sum(-1)   # (B, K)
    return -torch.logsumexp(lbar, -1)                                    # = mean_i KL(qbar||q_i)


def _member_losses(Z, y, task):
    return torch.stack([_criterion(Z[:, i], y, task) for i in range(Z.shape[1])])


def _swap_noise(x: torch.Tensor, p: float) -> torch.Tensor:
    mask = torch.rand_like(x) < p
    return torch.where(mask, x[torch.randperm(x.shape[0], device=x.device)], x)


def _js(Zp: torch.Tensor, task: str) -> torch.Tensor:
    lq = member_logq(Zp, task)
    q = lq.exp()
    qbar = q.mean(1)
    H_bar = -(qbar * qbar.clamp_min(1e-12).log()).sum(-1)
    H_mem = -(q * lq).sum(-1).mean(1)
    return (H_bar - H_mem).mean()


def coupled_loss(Z, y, task, kind, beta=None, lam=0.0, Zp=None):
    K = Z.shape[1]
    if kind == "beta":
        b = beta.view(1, K, *([1] * (Z.dim() - 2)))
        mixed = b * Z + (1 - b) * Z.detach()
        return ((1 - beta) * _member_losses(Z, y, task)).sum() / K + _criterion(mixed.mean(1), y, task)
    base = _member_losses(Z, y, task).mean()
    if kind == "logit_ncl":
        dev = (Z.float() - Z.float().mean(1, keepdim=True)) ** 2
        dev = dev.mean(-1) if Z.dim() == 3 else dev
        return base - lam * dev.mean(0).mean()
    if kind == "centroid_kl":
        return base - lam * centroid_div(Z, task).mean()
    if kind == "js_free":
        return base - lam * _js(Zp, task)
    raise ValueError(f"loss must be one of {LOSSES}, got {kind!r}")


@torch.no_grad()
def _outputs(model, X, bs):
    model.eval()
    return torch.cat([model(X[i:i + bs]).float() for i in range(0, X.shape[0], bs)])


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_coupled(data: Dict[str, torch.Tensor], *, task: str, output_dim: int, n_features: int,
                  num_experts: int = 16, hparams: Optional[List[Dict]] = None,
                  feature_frac: float = 0.7, seed: int = 0, epochs: int = 400, batch_size: int = 512,
                  patience: int = 20, lr: float = 1e-3, weight_decay: float = 1e-4,
                  loss: str = "beta", beta: float = 0.0, schedule: Optional[str] = None,
                  tau: int = 40, adaptive: bool = False, eta: float = 0.5, beta_init: float = 0.5,
                  beta_max: float = 1.0, lam: float = 0.0, swap_p: float = 0.3,
                  div_rows: int = 4096, extra_sets: Sequence[str] = (), keep_members: bool = False,
                  hidden_dim: int = 16, embed_dim: int = 32, d_embedding: int = 8,
                  n_frequencies: int = 16, activation: str = "gelu",
                  eval_batch_size: int = 4096, diverge_logit: float = 1e4) -> Dict:
    """Train one coupled pack with early stopping on the ENSEMBLE validation criterion.
    Schedules do not early-stop before epoch `tau`. A run is flagged `diverged` (and stopped)
    when its loss is not finite or a member logit exceeds `diverge_logit`."""
    if loss not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}, got {loss!r}")
    if loss == "js_free" and task == "regression":
        raise ValueError("js_free is defined for classification only")
    if schedule not in (None, "decouple", "recouple"):
        raise ValueError(f"schedule must be None/decouple/recouple, got {schedule!r}")
    device = data["Xtr"].device
    torch.manual_seed(seed)
    model = CoupledPack(n_features, output_dim, num_experts, feature_frac, seed, hparams,
                        hidden_dim, embed_dim, d_embedding, n_frequencies, activation).to(device)
    K = model.K
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    Xtr, ytr, Xva, yva = data["Xtr"], data["ytr"], data["Xva"], data["yva"]
    n = Xtr.shape[0]
    gen = torch.Generator().manual_seed(seed)
    sub = torch.Generator().manual_seed(seed + 31)
    div_tr_idx = torch.randperm(n, generator=sub)[:min(div_rows, n)].to(device)
    div_va_idx = torch.randperm(Xva.shape[0], generator=sub)[:min(div_rows, Xva.shape[0])].to(device)

    b = torch.full((K,), float(beta_init if adaptive else beta), device=device)
    min_epochs = tau if schedule else 0
    best_val, best_state, best_epoch, waited = float("inf"), None, -1, 0
    hist = {"train": [], "val": [], "beta": [], "div_tr": [], "div_va": [], "logit": []}
    diverged = False
    t0 = time.time()

    for ep in range(epochs):
        if schedule == "decouple":
            b = torch.full((K,), beta * max(0.0, 1 - ep / tau), device=device)
        elif schedule == "recouple":
            b = torch.full((K,), beta * min(1.0, ep / tau), device=device)
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        running = 0.0
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            xb, yb = Xtr[idx], ytr[idx]
            opt.zero_grad(set_to_none=True)
            Z = model(xb)
            Zp = model(_swap_noise(xb, swap_p)) if loss == "js_free" else None
            L = coupled_loss(Z, yb, task, loss, beta=b, lam=lam, Zp=Zp)
            if not torch.isfinite(L):
                diverged = True
                break
            L.backward()
            opt.step()
            running += L.item() * idx.numel()
        if diverged:
            break

        Zva = _outputs(model, Xva, eval_batch_size)
        val = _criterion(Zva.mean(1), yva, task).item()          # loss of the mean prediction / logits
        logit = float(Zva.abs().max().item()) if task != "regression" else float("nan")
        with torch.no_grad():
            dtr = centroid_div(_outputs(model, Xtr[div_tr_idx], eval_batch_size), task, per_member=True).mean(0)
            dva = centroid_div(Zva[div_va_idx], task, per_member=True).mean(0)
        hist["train"].append(running / n); hist["val"].append(val); hist["logit"].append(logit)
        hist["beta"].append(b.detach().cpu().numpy().tolist())
        hist["div_tr"].append(float(dtr.mean())); hist["div_va"].append(float(dva.mean()))
        if not math.isfinite(val) or (task != "regression" and logit > diverge_logit):
            diverged = True
            break
        if adaptive:
            g = (dtr - dva) / dtr.clamp_min(1e-12)
            b = (b - eta * g).clamp(0.0, beta_max)

        if val < best_val - 1e-6:
            best_val, best_epoch, waited = val, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
            if waited >= patience and ep + 1 >= min_epochs:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    out = {"best_val": best_val, "best_epoch": best_epoch, "epochs_run": len(hist["val"]),
           "seconds": time.time() - t0, "n_params": model.num_parameters(), "diverged": diverged,
           "history": hist}
    sets = {"va": Xva, "te": data["Xte"], **{k: data["X" + k] for k in extra_sets}}
    for k, X in sets.items():
        Zk = _outputs(model, X, eval_batch_size)
        out[f"{k}_out"] = combine_outputs(Zk, task).cpu().numpy()
        if keep_members:
            out[f"{k}_members"] = Zk.cpu().numpy()
    out["test_out"] = out["te_out"]
    return out


# ---------------------------------------------------------------------------
# Self-test:  python coupling.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    def check(ok, msg):
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        return ok

    print("CHECKS")
    torch.manual_seed(0)
    B, K, C = 64, 5, 3
    y = torch.randint(0, C, (B,))

    # 1. exact centroid identity: mean CE_i - mean KL(qbar||q_i) = CE(centroid)
    Z = torch.randn(B, K, C, dtype=torch.float64) * 2
    lhs = _member_losses(Z, y, "multiclass").mean() - centroid_div(Z, "multiclass").mean()
    rhs = F.cross_entropy(Z.mean(1), y)
    check(abs(lhs.item() - rhs.item()) < 1e-9,
          f"mean CE_i - mean KL(qbar||q_i) == CE(mean logits)  ({lhs.item():.6f} vs {rhs.item():.6f})")
    pm = centroid_div(Z, "multiclass", per_member=True).mean(1)
    check(torch.allclose(pm, centroid_div(Z, "multiclass")), "per-member KL averages to -ln Z")

    # 2. beta loss gradients: beta=0 independent, beta=1 joint, forward value unchanged
    for bval in (0.0, 1.0, 0.3):
        Zg = torch.randn(B, K, C, requires_grad=True)
        coupled_loss(Zg, y, "multiclass", "beta", beta=torch.full((K,), bval)).backward()
        g_mix = Zg.grad.clone()
        Zi = Zg.detach().clone().requires_grad_(True)
        (_member_losses(Zi, y, "multiclass").sum() / K).backward()
        Zj = Zg.detach().clone().requires_grad_(True)
        F.cross_entropy(Zj.mean(1), y).backward()
        want = (1 - bval) * Zi.grad + bval * Zj.grad
        check(torch.allclose(g_mix, want, atol=1e-6),
              f"beta={bval}: gradient = (1-beta) * independent + beta * joint")

    # 3. centroid_kl with lam <= 1 is bounded below by 0; logit-NCL is not
    Zb = torch.randn(B, K, C) * 50
    ck = coupled_loss(Zb, y, "multiclass", "centroid_kl", lam=1.0)
    nc = coupled_loss(Zb, y, "multiclass", "logit_ncl", lam=1.0)
    check(ck.item() >= -1e-6 and nc.item() < 0, f"huge logits: centroid_kl {ck.item():.2f} >= 0, "
          f"logit_ncl {nc.item():.1f} < 0 (unbounded)")
    js = _js(Zb, "multiclass")
    check(0 <= js.item() <= math.log(K) + 1e-6, f"JS = {js.item():.3f} in [0, ln K = {math.log(K):.3f}]")

    # 4. end-to-end, all tasks and losses
    N, F_IN = 500, 8
    X = torch.randn(N, F_IN)
    sig = X[:, 0] * 2 + torch.sin(3 * X[:, 1]) - X[:, 2] * X[:, 3]
    targets = {"regression": (sig, 1), "binary": ((sig > 0).float(), 1),
               "multiclass": (torch.bucketize(sig, torch.tensor([-1.0, 1.0])), 3)}
    for task, (yy, od) in targets.items():
        d = {"Xtr": X[:300], "ytr": yy[:300], "Xva": X[300:400], "yva": yy[300:400], "Xte": X[400:],
             "Xsel": X[350:400]}
        runs = [dict(loss="beta", beta=0.5), dict(loss="beta", beta=1.0, schedule="decouple", tau=3),
                dict(loss="beta", adaptive=True), dict(loss="centroid_kl", lam=0.5)]
        if task != "regression":
            runs += [dict(loss="js_free", lam=0.5), dict(loss="logit_ncl", lam=0.5)]
        ok = True
        for r in runs:
            o = train_coupled(d, task=task, output_dim=od, n_features=F_IN, num_experts=4, epochs=6,
                              batch_size=64, patience=3, extra_sets=("sel",), keep_members=True, **r)
            shp = (100,) if od == 1 else (100, od)
            ok &= (o["test_out"].shape == shp and o["sel_out"].shape[0] == 50
                   and (o["diverged"] or np.isfinite(o["test_out"]).all())
                   and o["te_members"].shape[1] == 4)
        check(ok, f"{task:10s}: {len(runs)} loss/schedule variants train; outputs and members returned")

    # 5. beta = 0 pack == independent homogeneous experts' average (same init as hetero homo_select)
    from hetero import sample_hparams
    d = {"Xtr": X[:300], "ytr": sig[:300], "Xva": X[300:400], "yva": sig[300:400], "Xte": X[400:]}
    torch.manual_seed(0)
    m = CoupledPack(F_IN, 1, 4, 0.7, 0)
    torch.manual_seed(0)
    from hetero import HeteroExpert as HE
    sub = make_feature_subsets(F_IN, 4, feature_frac=0.7, seed=0, ensure_coverage=True)
    ref = [HE(sub[i], 1, 1, 0.1, 0.1) for i in range(4)]
    same = all(torch.equal(p, q) for e, r in zip(m.experts, ref) for p, q in zip(e.parameters(), r.parameters()))
    check(same, "a pack at fixed settings is initialised exactly like hetero.py's homo_select experts")
