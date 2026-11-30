"""
selection.py  —  SRP v4, notebooks 22-27

Offline combiners and diagnostics on FROZEN members. Inputs are raw member outputs Z of
shape (n, M) or (n, M, C) — predictions (regression), logits (binary), logits or log-probs
(multiclass) — exactly what stacking.py takes. Members are averaged in probability space.

Combiners (each returns weights over the M members)
---------------------------------------------------
crossfit_greedy   k-fold cross-fitted greedy selection (Direction 4): greedy on k-1 folds,
                  scored on the held-out fold; weights = average of the k selections; the
                  reported score is OUT-OF-FOLD, so it is not optimistic by construction.
bagged_caruana    Caruana et al. (2006): Caruana-with-replacement on random halves of the
                  MODEL library, averaged over bags (the classic remedy, resamples models,
                  not rows).
kl_priced         Direction 5: minimise a PAC-Bayes-lambda-shaped objective over the simplex
                      J(rho) = min_lam  T(rho)/(1-lam/2) + (2 KL(rho||u) + ln(2 sqrt(n)/delta)) / (lam (1-lam/2) n)
                  with T(rho) = rho' M rho the SECOND-ORDER risk of the averaged predictor
                  (exact MSE for regression, exact Brier score for classification, both divided
                  by a fixed scale so T is in [0, 1]-ish). KL to uniform is the "selectivity price":
                  it is minimised exactly at uniform weights, unlike L1, which is constant on
                  the simplex. No hyperparameter is tuned: the price comes from n and delta.
pac_mv            Masegosa et al. (NeurIPS 2020) tandem bound for the rho-weighted MAJORITY
                  VOTE with 0-1 tandem losses: L(MV) <= 4 * J(rho). Classification only. The
                  bound is a real certificate when M is estimated on rows that did not train
                  or early-stop the members (notebook 24's D_sel).
bound_greedy      greedy WITH replacement that adds the member that most lowers J and stops
                  when no addition lowers it (the bound as the stopping rule).

Diagnostics
-----------
diversity_decomposition   ANOVA split of the squared-loss ambiguity of a pool into a within-
                          group and a between-group part (Direction 2: between coupling levels).
error_correlation         Pearson correlation of two predictors' per-row errors.
ambiguity_terms           exact squared-loss (MSE / Brier) decomposition of a weighted ensemble:
                          ensemble loss = average member loss - ambiguity.
output_loss / output_metric / ece

Self-test:  python selection.py
"""

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.model_selection import KFold

from hetero import greedy_select, prob_loss, prob_to_output, to_prob
from stacking import caruana

__all__ = ["as_probs", "output_loss", "output_metric", "weighted_output", "crossfit_greedy",
           "bagged_caruana", "second_order_matrix", "tandem01_matrix", "kl_priced", "pac_mv",
           "bound_greedy", "mv_output", "diversity_decomposition", "error_correlation",
           "ambiguity_terms", "ece"]


# ---------------------------------------------------------------------------
# Conversions
# ---------------------------------------------------------------------------
def _y(y, task):
    t = torch.as_tensor(np.asarray(y))
    return t.long() if task == "multiclass" else t.float()


def as_probs(Z, task) -> List[torch.Tensor]:
    """(n, M[, C]) raw outputs -> list of M probability tensors."""
    Zt = torch.as_tensor(np.asarray(Z), dtype=torch.float32)
    return [to_prob(Zt[:, k], task) for k in range(Zt.shape[1])]


def output_loss(out, y, task) -> float:
    """Loss (MSE / log-loss / NLL, standardised units) of a raw output."""
    p = to_prob(torch.as_tensor(np.asarray(out), dtype=torch.float32), task)
    return prob_loss(p, _y(y, task), task).item()


def output_metric(out, y, task, y_std: float = 1.0) -> float:
    """RMSE in original units (regression) or accuracy (classification)."""
    out, y = np.asarray(out), np.asarray(y)
    if task == "regression":
        return float(np.sqrt(np.mean((out.reshape(-1) - y.reshape(-1)) ** 2)) * y_std)
    pred = (out.reshape(-1) > 0).astype(int) if task == "binary" else out.argmax(1)
    return float((pred == y.reshape(-1)).mean())


def weighted_output(P: List[torch.Tensor], w, task) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    p = sum(float(w[k]) * P[k] for k in range(len(P)) if w[k] > 0) / float(w.sum())
    return prob_to_output(p, task).numpy()


def ece(out, y, task, n_bins: int = 15) -> float:
    """Expected calibration error of the top-class probability."""
    p = to_prob(torch.as_tensor(np.asarray(out), dtype=torch.float32), task).numpy()
    y = np.asarray(y).reshape(-1)
    if task == "binary":
        conf = np.maximum(p, 1 - p); pred = (p > 0.5).astype(int)
    else:
        conf = p.max(1); pred = p.argmax(1)
    correct = (pred == y).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


# ---------------------------------------------------------------------------
# Cross-fitted greedy and bagged Caruana
# ---------------------------------------------------------------------------
@torch.no_grad()
def crossfit_greedy(P: List[torch.Tensor], y, task, n_folds: int = 5, seed: int = 0,
                    max_size: Optional[int] = None):
    """Returns (weights over members, out-of-fold loss, out-of-fold output)."""
    yt = _y(y, task)
    n, M = yt.shape[0], len(P)
    oof = torch.empty_like(P[0])
    w = np.zeros(M)
    for tr, te in KFold(n_folds, shuffle=True, random_state=seed).split(np.arange(n)):
        tr, te = torch.as_tensor(tr), torch.as_tensor(te)
        chosen, _ = greedy_select([p[tr] for p in P], yt[tr], task, max_size or M)
        oof[te] = torch.stack([P[j][te] for j in chosen]).mean(0)
        for j in chosen:
            w[j] += 1.0 / (len(chosen) * n_folds)
    return w, prob_loss(oof, yt, task).item(), prob_to_output(oof, task).numpy()


@torch.no_grad()
def bagged_caruana(P: List[torch.Tensor], y, task, n_bags: int = 20, frac: float = 0.5,
                   n_iter: int = 50, seed: int = 0) -> np.ndarray:
    yt = _y(y, task)
    M = len(P)
    rng = np.random.RandomState(seed)
    w = np.zeros(M)
    m = max(1, int(round(frac * M)))
    for _ in range(n_bags):
        idx = np.sort(rng.choice(M, size=m, replace=False))
        wb = caruana([P[j] for j in idx], yt, task, n_iter=n_iter)
        w[idx] += wb / n_bags
    return w


# ---------------------------------------------------------------------------
# Second-order (tandem) risks and the selectivity-priced objective
# ---------------------------------------------------------------------------
def _resid(P, y, task) -> np.ndarray:
    """(M, n[, C]) residual of every member in probability space."""
    yt = _y(y, task)
    if task == "regression":
        return np.stack([(p - yt).numpy() for p in P]).astype(np.float64)
    if task == "binary":
        return np.stack([(p - yt).numpy() for p in P]).astype(np.float64)
    C = P[0].shape[1]
    e = F.one_hot(yt, C).float()
    return np.stack([(p - e).numpy() for p in P]).astype(np.float64)


def second_order_matrix(P, y, task):
    """M_ij = mean_rows <r_i, r_j>, so rho' M rho is EXACTLY the MSE (regression) or Brier
    score (classification) of the rho-weighted average. Returned with its scale: divided by
    the mean member loss (regression) or by 2, the maximum Brier score (classification)."""
    R = _resid(P, y, task)
    R2 = R.reshape(R.shape[0], R.shape[1], -1)
    Mx = np.einsum("inc,jnc->ij", R2, R2) / R.shape[1]
    scale = float(np.mean(np.diag(Mx))) if task == "regression" else 2.0
    return Mx, max(scale, 1e-12)


def tandem01_matrix(P, y, task):
    """Empirical 0-1 tandem loss: M_ij = mean 1[h_i wrong and h_j wrong]."""
    yt = _y(y, task).numpy()
    if task == "binary":
        wrong = np.stack([((p.numpy() > 0.5).astype(int) != yt) for p in P]).astype(np.float64)
    else:
        wrong = np.stack([(p.numpy().argmax(1) != yt) for p in P]).astype(np.float64)
    return wrong @ wrong.T / wrong.shape[1]


def _objective(theta: torch.Tensor, Mx: torch.Tensor, n: int, delta: float):
    rho = torch.softmax(theta, 0)
    M = rho.shape[0]
    T = (rho @ Mx @ rho).clamp_min(1e-12)
    kl = (rho * (rho.clamp_min(1e-300).log() + np.log(M))).sum()
    c = 2 * kl + np.log(2 * np.sqrt(n) / delta)
    lam = 2.0 / (torch.sqrt(2 * n * T / c + 1) + 1)      # optimal lambda in (0, 1) (Masegosa et al.)
    return T / (1 - lam / 2) + c / (lam * (1 - lam / 2) * n), rho, lam, T, kl


def _minimise_simplex(Mx: np.ndarray, n: int, delta: float):
    Mt = torch.as_tensor(Mx, dtype=torch.float64)
    M = Mx.shape[0]

    def f(th):
        t = torch.tensor(th, dtype=torch.float64, requires_grad=True)
        J = _objective(t, Mt, n, delta)[0]
        J.backward()
        return J.item(), t.grad.numpy().copy()

    res = minimize(f, np.zeros(M), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    with torch.no_grad():
        J, rho, lam, T, kl = _objective(torch.as_tensor(res.x), Mt, n, delta)
    return rho.numpy(), float(J), float(lam), float(T), float(kl)


def kl_priced(P, y, task, delta: float = 0.05) -> Dict:
    """Soft weights minimising the selectivity-priced second-order objective."""
    Mx, scale = second_order_matrix(P, y, task)
    rho, J, lam, T, kl = _minimise_simplex(Mx / scale, len(np.asarray(y)), delta)
    return {"weights": rho, "objective": J, "lambda": lam, "second_order": T * scale, "kl": kl,
            "n_eff": float(np.exp(-(rho[rho > 0] * np.log(rho[rho > 0])).sum()))}


def pac_mv(P, y, task, delta: float = 0.05) -> Dict:
    """Masegosa et al. tandem bound: L(rho-MV) <= 4 J. Classification only."""
    if task == "regression":
        raise ValueError("pac_mv is defined for classification (0-1 loss) only")
    Mx = tandem01_matrix(P, y, task)
    rho, J, lam, T, kl = _minimise_simplex(Mx, len(np.asarray(y)), delta)
    return {"weights": rho, "bound": min(1.0, 4 * J), "lambda": lam, "tandem": T, "kl": kl}


def bound_greedy(P, y, task, delta: float = 0.05, n_iter: int = 50) -> Dict:
    """Greedy with replacement on the priced objective J; stops when J stops decreasing."""
    Mx, scale = second_order_matrix(P, y, task)
    Mt = torch.as_tensor(Mx / scale, dtype=torch.float64)
    n, M = len(np.asarray(y)), Mx.shape[0]

    def J_of(counts):
        rho = counts / counts.sum()
        theta = torch.as_tensor(np.log(np.maximum(rho, 1e-300)), dtype=torch.float64)
        with torch.no_grad():
            return _objective(theta, Mt, n, delta)[0].item()

    counts = np.zeros(M)
    counts[int(np.argmin(np.diag(Mx)))] = 1
    best = J_of(counts)
    for _ in range(n_iter - 1):
        trials = []
        for k in range(M):
            c = counts.copy(); c[k] += 1
            trials.append(J_of(c))
        k = int(np.argmin(trials))
        if trials[k] >= best - 1e-12:
            break
        counts[k] += 1
        best = trials[k]
    return {"weights": counts / counts.sum(), "objective": best, "size": int(counts.sum())}


def mv_output(P, w, task) -> np.ndarray:
    """rho-weighted MAJORITY VOTE of hard member predictions, in output form."""
    w = np.asarray(w, dtype=np.float64) / np.sum(w)
    if task == "binary":
        v = sum(float(w[k]) * (P[k].numpy() > 0.5) for k in range(len(P)))
        return (v - 0.5).astype(np.float32)                       # logit-like: > 0 <=> class 1
    C = P[0].shape[1]
    v = sum(float(w[k]) * np.eye(C)[P[k].numpy().argmax(1)] for k in range(len(P)))
    return np.log(v + 1e-9).astype(np.float32)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def _flat(p: torch.Tensor) -> np.ndarray:
    a = p.numpy().astype(np.float64)
    return a.reshape(a.shape[0], -1)


def diversity_decomposition(P: List[torch.Tensor], groups: Sequence[str]) -> Dict:
    """Squared-loss ambiguity of the uniform pool, split ANOVA-style by group:
         DIV = (1/m) sum_i ||q_i - qbar||^2 = within + between
         within  = sum_c (m_c/m) DIV_c,   between = sum_c (m_c/m) ||qbar_c - qbar||^2
    (averaged over rows). Exact for regression and for Brier loss on probability vectors."""
    Q = np.stack([_flat(p) for p in P])                  # (m, n, d)
    groups = np.asarray(groups)
    qbar = Q.mean(0)
    total = float(((Q - qbar) ** 2).sum(-1).mean())
    within = between = 0.0
    for g in np.unique(groups):
        Qg = Q[groups == g]
        frac = Qg.shape[0] / Q.shape[0]
        qg = Qg.mean(0)
        within += frac * float(((Qg - qg) ** 2).sum(-1).mean())
        between += frac * float(((qg - qbar) ** 2).sum(-1).mean())
    return {"total": total, "within": within, "between": between,
            "between_share": between / total if total > 0 else float("nan")}


def error_correlation(pa: torch.Tensor, pb: torch.Tensor, y, task) -> float:
    """Pearson correlation of per-row errors: residual (regression) or 1 - p(true class)."""
    yt = _y(y, task)

    def err(p):
        if task == "regression":
            return (p - yt).numpy()
        if task == "binary":
            return (1 - torch.where(yt > 0.5, p, 1 - p)).numpy()
        return (1 - p.gather(1, yt.view(-1, 1)).squeeze(1)).numpy()

    a, b = err(pa), err(pb)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def ambiguity_terms(P: List[torch.Tensor], w, y, task) -> Dict:
    """Exact squared-loss decomposition: ens_loss = avg_member_loss - ambiguity (MSE/Brier)."""
    R = _resid(P, y, task)
    R = R.reshape(R.shape[0], R.shape[1], -1)
    w = np.asarray(w, dtype=np.float64); w = w / w.sum()
    rbar = np.einsum("i,ind->nd", w, R)
    member = np.einsum("i,in->", w, (R ** 2).sum(-1)) / R.shape[1]
    amb = np.einsum("i,in->", w, ((R - rbar) ** 2).sum(-1)) / R.shape[1]
    ens = float((rbar ** 2).sum(-1).mean())
    return {"ens_loss": ens, "avg_member_loss": float(member), "ambiguity": float(amb)}


# ---------------------------------------------------------------------------
# Self-test:  python selection.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    def check(ok, msg):
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        return ok

    print("CHECKS")
    rng = np.random.RandomState(0)
    n, M = 1500, 8
    y = rng.randn(n)
    Z = np.stack([y + s * rng.randn(n) for s in (0.4, 0.5, 0.5, 0.7, 1.0, 2.0, 3.0, 3.0)], 1)
    P = as_probs(Z, "regression")

    # 1. second-order matrix reproduces the ensemble MSE exactly
    w = rng.rand(M); w /= w.sum()
    Mx, scale = second_order_matrix(P, y, "regression")
    mse = np.mean((Z @ w - y) ** 2)
    check(abs(w @ Mx @ w - mse) < 1e-8, f"rho' M rho = ensemble MSE ({w @ Mx @ w:.5f} vs {mse:.5f})")

    # 2. ambiguity decomposition is exact
    a = ambiguity_terms(P, w, y, "regression")
    check(abs(a["ens_loss"] - (a["avg_member_loss"] - a["ambiguity"])) < 1e-9 and abs(a["ens_loss"] - mse) < 1e-6,
          "ensemble loss = average member loss - ambiguity, exactly")

    # 3. KL-priced weights: on the simplex, prefer good members, never collapse to one with small n
    r = kl_priced(P, y, "regression")
    check(abs(r["weights"].sum() - 1) < 1e-8 and r["weights"][0] > r["weights"][-1] and r["n_eff"] > 1.5,
          f"kl_priced: simplex weights, good > noisy ({r['weights'][0]:.3f} > {r['weights'][-1]:.3f}), "
          f"effective members {r['n_eff']:.2f}")
    r_small = kl_priced([p[:30] for p in P], y[:30], "regression")
    check(r_small["n_eff"] >= r["n_eff"] - 1e-6,
          f"fewer rows -> higher price -> closer to uniform (n_eff {r_small['n_eff']:.2f} at n=30 vs "
          f"{r['n_eff']:.2f} at n={n})")

    # 4. bound-guided greedy returns valid weights
    bg = bound_greedy(P, y, "regression")
    check(abs(bg["weights"].sum() - 1) < 1e-9 and bg["size"] >= 1, f"bound_greedy: {bg['size']} picks")

    # 5. cross-fitted greedy and bagged caruana
    wcf, oof, _ = crossfit_greedy(P, y, "regression", seed=0)
    wbc = bagged_caruana(P, y, "regression", seed=0)
    ins = output_loss(weighted_output(P, wcf, "regression"), y, "regression")
    check(abs(wcf.sum() - 1) < 1e-9 and abs(wbc.sum() - 1) < 1e-9 and oof >= ins - 0.05,
          f"crossfit weights sum to 1, OOF loss {oof:.4f} vs in-sample {ins:.4f}; bagged caruana sums to 1")

    # 6. classification: tandem bound holds on the MV error, MV output works
    yc = rng.randint(0, 3, n)
    Zc = np.stack([np.eye(3)[yc] * 2 + rng.randn(n, 3) * s for s in (1, 1, 1.5, 2, 2, 3, 4, 4)], 1)
    Pc = as_probs(Zc, "multiclass")
    pm = pac_mv(Pc, yc, "multiclass")
    mv_err = 1 - output_metric(mv_output(Pc, pm["weights"], "multiclass"), yc, "multiclass")
    check(pm["bound"] >= mv_err and pm["bound"] <= 1, f"tandem bound {pm['bound']:.3f} >= MV error {mv_err:.3f}")
    yb = (y > 0).astype(np.float32)
    Zb = np.stack([(2 * yb - 1) * 2 + rng.randn(n) * s for s in (1, 1, 2, 3, 3, 5, 5, 5)], 1)
    Pb = as_probs(Zb, "binary")
    pb = pac_mv(Pb, yb, "binary")
    kb = kl_priced(Pb, yb, "binary")
    check(np.isfinite(pb["bound"]) and abs(kb["weights"].sum() - 1) < 1e-8,
          f"binary: tandem bound {pb['bound']:.3f}, kl_priced runs")

    # 7. diversity decomposition: total = within + between; identical groups -> between = 0
    d = diversity_decomposition(P, ["a"] * 4 + ["b"] * 4)
    d0 = diversity_decomposition([P[0]] * 4 + [P[0]] * 4, ["a"] * 4 + ["b"] * 4)
    check(abs(d["total"] - d["within"] - d["between"]) < 1e-9 and d0["total"] < 1e-12,
          f"diversity: total {d['total']:.4f} = within {d['within']:.4f} + between {d['between']:.4f}")
    check(np.isfinite(error_correlation(Pc[0], Pc[1], yc, "multiclass"))
          and 0 <= ece(Zc[:, 0], yc, "multiclass") <= 1, "error correlation and ECE run")
