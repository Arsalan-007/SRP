"""
muon.py  —  SRP v4: the Muon optimizer, as an opt-in alternative to AdamW.

Muon (MomentUm Orthogonalized by Newton-schulz, Keller Jordan et al., 2024) replaces the
raw gradient of a 2D weight matrix with its closest orthogonal matrix before stepping.
The intuition: SGD-with-momentum updates on a weight matrix tend to be dominated by a few
large singular directions, so most of the matrix barely moves. Orthogonalizing the update
spreads it evenly across all directions.

WHY THIS IS NOT A DROP-IN REPLACEMENT FOR AdamW
------------------------------------------------
Three things make a naive swap produce a misleading result, so this module handles all
three explicitly:

1. Muon only applies to 2D hidden weights. Biases, norms, per-feature embeddings and the
   final output projection must stay on AdamW -- orthogonalizing a (1, 32) output matrix
   is meaningless, since it has one singular value. `split_params()` does the split and
   `make_optimizer()` returns the standard hybrid.

2. Its learning rate lives on a completely different scale. Jordan's reference default is
   0.02, roughly 20x this project's AdamW lr of 1e-3. Running Muon at 1e-3 would simply
   under-train and look like a null result. `muon_lr` is therefore a SEPARATE argument and
   never inherits `lr`.

3. The update is rescaled by sqrt(max(1, d_out/d_in)) -- the "fan-in convention" from the
   reference implementation. This is not numerically equivalent to the constant-update-RMS
   convention of Liu et al. (2025), which is what would let you reuse an AdamW learning
   rate directly. We follow the reference.

DEVIATION FROM THE REFERENCE, AND WHY
--------------------------------------
The reference runs Newton-Schulz in bfloat16, which is a speed optimisation for the very
large matrices in a language model. Our weight matrices are tiny -- (16, 38) and (32, 16)
in the untuned architecture, at most a few hundred square once tuned -- so bfloat16 buys
no measurable speed here and costs precision. We orthogonalize in float32.

WHAT TO EXPECT ON THIS ARCHITECTURE
------------------------------------
90% of the untuned model's parameters are Muon-eligible (17,920 of 19,841), so the
optimizer does reach most of the network. But every published Muon result we are aware of
is on transformers with matrices two to three orders of magnitude larger. A null result
here is a plausible, informative outcome -- not evidence that the implementation is wrong.

Self-test:  python muon.py
"""

from typing import Iterable, List, Tuple

import torch

__all__ = ["Muon", "zeropower_via_newtonschulz5", "split_params", "make_optimizer"]


# ---------------------------------------------------------------------------
# Newton-Schulz orthogonalization
# ---------------------------------------------------------------------------
# Quintic iteration with the coefficients from the reference implementation. These are
# tuned so the iteration converges fast for singular values in [0, 1] while deliberately
# NOT converging to exactly 1 -- the fixed point overshoots, which empirically trains
# better than exact orthogonalization.
_NS_COEFFS = (3.4445, -4.7750, 2.0315)


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate the orthogonal factor of a 2D matrix `G` (i.e. U V^T of its SVD).

    Returns a matrix of the same shape whose singular values are all approximately 1.
    """
    if G.ndim != 2:
        raise ValueError(f"Newton-Schulz needs a 2D matrix, got shape {tuple(G.shape)}")
    a, b, c = _NS_COEFFS
    X = G.float()
    transposed = G.size(0) > G.size(1)
    if transposed:                       # iterate on the short side: cheaper, same result
        X = X.T
    # Normalise so every singular value starts inside the iteration's basin of convergence.
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


# ---------------------------------------------------------------------------
# The optimizer
# ---------------------------------------------------------------------------
class Muon(torch.optim.Optimizer):
    """Muon, for 2D hidden weight matrices only.

    Use `make_optimizer()` rather than constructing this directly -- on its own it will
    reject the biases and output projections that every real model also contains.
    """

    def __init__(self, params: Iterable[torch.nn.Parameter], lr: float = 0.02,
                 momentum: float = 0.95, nesterov: bool = True,
                 weight_decay: float = 0.01, ns_steps: int = 5):
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be >= 1, got {ns_steps}")
        super().__init__(list(params), dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                            weight_decay=weight_decay, ns_steps=ns_steps))
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(
                        f"Muon only accepts 2D parameters, got shape {tuple(p.shape)}. "
                        "Use make_optimizer(), which routes everything else to AdamW.")

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, mom = group["lr"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.lerp_(p.grad, 1.0 - mom)
                g = p.grad.lerp(buf, mom) if group["nesterov"] else buf
                u = zeropower_via_newtonschulz5(g, steps=group["ns_steps"])
                # Reference "fan-in" scaling: a matrix that is taller than it is wide gets
                # a proportionally larger step.
                scale = max(1.0, p.size(-2) / p.size(-1)) ** 0.5
                if group["weight_decay"]:
                    p.mul_(1.0 - lr * group["weight_decay"])   # decoupled, AdamW-style
                p.add_(u, alpha=-lr * scale)
        return loss


# ---------------------------------------------------------------------------
# Parameter routing
# ---------------------------------------------------------------------------
def split_params(model: torch.nn.Module) -> Tuple[List[torch.nn.Parameter],
                                                  List[torch.nn.Parameter]]:
    """Split a model's parameters into (muon, adamw).

    Muon gets 2D weights EXCEPT per-feature embeddings and the final output projection.
    Both exclusions follow the reference recipe, which keeps embeddings and the output
    head on AdamW: an embedding table is a lookup rather than a linear map, and the output
    projection often has a tiny d_out (1 for regression) that makes orthogonalization
    degenerate.
    """
    named = list(model.named_parameters())
    # The final output projection = the last 2D weight anywhere under a module named "head".
    head_2d = [n for n, p in named if p.ndim == 2 and ("head." in n or n.startswith("head"))]
    output_proj = head_2d[-1] if head_2d else None

    muon, adamw = [], []
    for n, p in named:
        if not p.requires_grad:
            continue
        if p.ndim == 2 and "embedding" not in n.lower() and n != output_proj:
            muon.append(p)
        else:
            adamw.append(p)
    return muon, adamw


def make_optimizer(model: torch.nn.Module, name: str = "adamw", *, lr: float = 1e-3,
                   weight_decay: float = 1e-4, muon_lr: float = 0.02,
                   muon_momentum: float = 0.95) -> torch.optim.Optimizer:
    """Build the optimizer for `model`.

    name="adamw" -> plain AdamW over every parameter: the project default, and what every
                    result reported so far was trained with.
    name="muon"  -> Muon on the hidden 2D weights, AdamW on everything else, as a single
                    torch optimizer so the training loop does not change.
    """
    name = name.lower()
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name != "muon":
        raise ValueError(f"unknown optimizer {name!r}; choose 'adamw' or 'muon'")

    muon_params, adamw_params = split_params(model)
    if not muon_params:
        raise ValueError("no 2D hidden weights found -- nothing for Muon to optimize")

    # One optimizer object holding two kinds of group keeps train_model's loop untouched.
    opt = Muon(muon_params, lr=muon_lr, momentum=muon_momentum, weight_decay=weight_decay)
    if adamw_params:
        aux = torch.optim.AdamW(adamw_params, lr=lr, weight_decay=weight_decay)
        opt.add_param_group(aux.param_groups[0])
        # Mark the borrowed group so Muon.step() skips it and AdamW.step() handles it.
        opt._adamw = aux
        _wrap_hybrid(opt, aux, muon_params)
    return opt


def _wrap_hybrid(muon_opt: "Muon", adamw_opt: torch.optim.AdamW,
                 muon_params: List[torch.nn.Parameter]) -> None:
    """Make `muon_opt` drive both optimizers, so callers see one object."""
    muon_opt.param_groups = muon_opt.param_groups[:1]          # Muon owns only its own group
    muon_step, muon_zero = muon_opt.step, muon_opt.zero_grad

    def step(closure=None):
        loss = muon_step(closure)
        adamw_opt.step()
        return loss

    def zero_grad(set_to_none: bool = True):
        muon_zero(set_to_none=set_to_none)
        adamw_opt.zero_grad(set_to_none=set_to_none)

    muon_opt.step, muon_opt.zero_grad = step, zero_grad


# ---------------------------------------------------------------------------
# Self-test:  python muon.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import torch.nn as nn

    def check(ok, msg):
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        return ok

    print("CHECKS")
    failures = 0
    torch.manual_seed(0)

    # 1. Newton-Schulz really does orthogonalize
    for shape in ((32, 16), (16, 32), (64, 64)):
        G = torch.randn(*shape)
        O = zeropower_via_newtonschulz5(G, steps=5)
        s = torch.linalg.svdvals(O)
        failures += not check(O.shape == G.shape and (s > 0.6).all() and (s < 1.4).all(),
                              f"shape {shape}: singular values pulled to ~1 "
                              f"(min {s.min():.3f}, max {s.max():.3f})")

    # 2. a rank-deficient matrix still comes back finite
    G = torch.randn(16, 4) @ torch.randn(4, 32)          # rank 4, shape (16, 32)
    O = zeropower_via_newtonschulz5(G)
    failures += not check(torch.isfinite(O).all(), "rank-deficient input gives a finite update")

    # 3. non-2D input is rejected rather than silently mishandled
    try:
        zeropower_via_newtonschulz5(torch.randn(8))
        failures += not check(False, "1D input raises")
    except ValueError:
        failures += not check(True, "1D input raises instead of silently mishandling it")

    # 4. the optimizer refuses parameters it cannot handle
    try:
        Muon([nn.Parameter(torch.randn(8))])
        failures += not check(False, "Muon rejects a 1D parameter")
    except ValueError:
        failures += not check(True, "Muon rejects a 1D parameter with a clear message")

    # 5. it actually minimises something
    torch.manual_seed(0)
    W = nn.Parameter(torch.randn(16, 8))
    target = torch.randn(16, 8)
    opt = Muon([W], lr=0.02, weight_decay=0.0)
    first = ((W - target) ** 2).mean().item()
    for _ in range(200):
        opt.zero_grad()
        ((W - target) ** 2).mean().backward()
        opt.step()
    last = ((W - target) ** 2).mean().item()
    failures += not check(last < first * 0.5, f"minimises a quadratic ({first:.4f} -> {last:.4f})")

    # 6. decoupled weight decay shrinks a parameter with zero gradient
    W = nn.Parameter(torch.ones(8, 4))
    opt = Muon([W], lr=0.1, weight_decay=0.5)
    W.grad = torch.zeros_like(W)
    opt.step()
    failures += not check(torch.allclose(W.detach(), torch.full((8, 4), 0.95), atol=1e-6),
                          f"decoupled weight decay applied exactly (1.0 -> {W[0, 0].item():.4f})")

    # 7. the hybrid split sends the right tensors to the right optimizer
    model = nn.Sequential()
    model.add_module("embedding", nn.Linear(4, 8))
    body = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 16))
    model.add_module("body", body)
    model.add_module("head", nn.Sequential(nn.Linear(16, 1)))
    muon_p, adamw_p = split_params(model)
    muon_shapes = sorted(tuple(p.shape) for p in muon_p)
    failures += not check(muon_shapes == [(16, 8), (16, 16)],
                          f"Muon gets only the hidden 2D weights {muon_shapes}; "
                          f"embedding, biases and output projection go to AdamW")

    # 8. the hybrid optimizer steps BOTH kinds of parameter
    torch.manual_seed(0)
    model = nn.Sequential()
    model.add_module("body", nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 16)))
    model.add_module("head", nn.Sequential(nn.Linear(16, 1)))
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = make_optimizer(model, "muon", lr=1e-3, weight_decay=0.0, muon_lr=0.02)
    x, y = torch.randn(32, 8), torch.randn(32, 1)
    opt.zero_grad()
    ((model(x) - y) ** 2).mean().backward()
    opt.step()
    moved = {n for n, p in model.named_parameters() if not torch.equal(p.detach(), before[n])}
    failures += not check(len(moved) == len(before),
                          f"every parameter moved: {len(moved)} of {len(before)} "
                          f"(hidden weights via Muon, biases and head via AdamW)")

    # 9. adamw mode is untouched -- the default path must stay exactly what it was
    opt = make_optimizer(model, "adamw", lr=1e-3, weight_decay=1e-4)
    failures += not check(type(opt) is torch.optim.AdamW
                          and len(opt.param_groups[0]["params"]) == len(list(model.parameters())),
                          "name='adamw' returns a plain AdamW over all parameters, unchanged")

    # 10. an unknown name fails loudly
    try:
        make_optimizer(model, "lion")
        failures += not check(False, "unknown optimizer name raises")
    except ValueError:
        failures += not check(True, "unknown optimizer name raises instead of defaulting")

    print(f"\n{'all checks passed' if not failures else str(failures) + ' CHECK(S) FAILED'}")
    raise SystemExit(1 if failures else 0)
