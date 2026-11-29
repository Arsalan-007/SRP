"""
stacking.py  —  SRP v4, notebook 21

Post-hoc combiners for K already-trained, FROZEN experts. Nothing here trains an expert.

The proposal (professor's idea): a single linear layer on top of the experts' outputs,
trained on VALIDATION data, with an L1 penalty for sparsity. An expert whose weight goes to
exactly 0 is dropped, so the sparsity IS the selection.

    regression / binary :  s   = sum_k w_k * z_k + b          z_k = prediction / logit
    multiclass          :  s_c = sum_k w_k * z_{k,c} + b_c    one weight per expert, shared by classes

    minimise over w >= 0, b :   mean_i Loss(s_i, y_i)  +  lambda * sum_k alpha_k * w_k

* w >= 0 (Breiman 1996, "Stacked Regressions": unconstrained stacking weights overfit by letting
  the layer subtract one expert from another). Because w >= 0, |w_k| = w_k, so the L1 term is
  LINEAR and the whole problem is smooth and convex: L-BFGS-B with bounds finds the global
  optimum and puts exact zeros on the bound.
* No sum-to-1 constraint. With one, sum_k |w_k| = 1 for every feasible w and a plain L1 penalty
  would do nothing. Without it, the layer can also rescale the combined logits (calibration).
* alpha_k, the per-expert penalty strength, gives three variants:
    plain        alpha_k = 1
    adaptive     alpha_k = 1 / (w_pilot_k + eps)^gamma     (adaptive lasso, Zou 2006; the pilot is
                 the unpenalised fit, so alpha reflects each expert's CONTRIBUTION given the others)
    performance  alpha_k = (L_k / min_j L_j)^gamma         (each expert's INDIVIDUAL validation loss:
                 the literal "weaker experts get stronger penalties" rule)
* lambda is chosen by K-fold cross-validation WITHIN the validation set (the test set is never
  used), with the 1-standard-error rule (the sparsest lambda within one SE of the best CV loss),
  then the layer is refit on the full validation set. The lambda grid is relative,
  lambda = rho * lambda_max, where lambda_max is the smallest lambda at which every w_k = 0.

Baselines on the same frozen experts (averaging in probability space, like hetero.py):
    uniform         average all K
    best_single     the expert with the lowest validation loss
    greedy          hetero.greedy_select: start from the best single, add without replacement
    caruana         greedy WITH replacement (Caruana et al. 2004), best prefix kept

Self-test:  python stacking.py
"""

from typing import Callable, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.model_selection import KFold

from hetero import greedy_select, prob_loss, prob_to_output, to_prob

__all__ = ["fit_layer", "lambda_max", "cv_select", "alpha_plain", "alpha_adaptive",
           "alpha_performance", "caruana", "combine_all", "LAYER_VARIANTS"]

LAYER_VARIANTS = ("layer_l1", "layer_adaptive", "layer_perf")


# ---------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------
def _t(Z, y, task):
    Zt = torch.as_tensor(np.asarray(Z), dtype=torch.float64)
    yt = torch.as_tensor(np.asarray(y))
    yt = yt.long() if task == "multiclass" else yt.double()
    return Zt, yt


def _scores(Z: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if Z.dim() == 2:
        return Z @ w + b[0]
    return torch.einsum("nkc,k->nc", Z, w) + b


def _loss(s: torch.Tensor, y: torch.Tensor, task: str) -> torch.Tensor:
    if task == "regression":
        return F.mse_loss(s, y)
    if task == "binary":
        return F.binary_cross_entropy_with_logits(s, y)
    return F.cross_entropy(s, y)


def _n_bias(Z: torch.Tensor) -> int:
    return 1 if Z.dim() == 2 else Z.shape[2]


def fit_layer(Z: torch.Tensor, y: torch.Tensor, task: str, lam: float, alpha: np.ndarray,
              init: Optional[np.ndarray] = None, fix_w_zero: bool = False,
              max_iter: int = 1000) -> np.ndarray:
    """Solve min_{w>=0, b} Loss + lam * sum(alpha * w). Returns theta = [w (K), b (1 or C)].
    Starts from the plain average (w = 1/K, b = 0) unless `init` is given (warm start)."""
    K, nb = Z.shape[1], _n_bias(Z)
    a = torch.as_tensor(alpha, dtype=torch.float64)
    theta0 = np.r_[np.zeros(K) if fix_w_zero else np.full(K, 1.0 / K), np.zeros(nb)] \
        if init is None else np.asarray(init, dtype=np.float64)

    def f(th):
        t = torch.tensor(th, dtype=torch.float64, requires_grad=True)
        w, b = t[:K], t[K:]
        obj = _loss(_scores(Z, w, b), y, task) + lam * (a * w).sum()
        obj.backward()
        return obj.item(), t.grad.numpy().copy()

    wb = (0.0, 0.0) if fix_w_zero else (0.0, None)
    res = minimize(f, theta0, jac=True, method="L-BFGS-B",
                   bounds=[wb] * K + [(None, None)] * nb,
                   options={"maxiter": max_iter, "ftol": 1e-12, "gtol": 1e-9})
    th = res.x.copy()
    th[:K][th[:K] < 1e-10] = 0.0
    return th


def predict_layer(Z: torch.Tensor, theta: np.ndarray) -> torch.Tensor:
    K = Z.shape[1]
    t = torch.as_tensor(theta, dtype=torch.float64)
    return _scores(Z, t[:K], t[K:])


def lambda_max(Z: torch.Tensor, y: torch.Tensor, task: str, alpha: np.ndarray) -> float:
    """Smallest lambda at which the optimum is w = 0: fit the bias alone, then by the KKT
    conditions w_k stays at 0 iff  dLoss/dw_k + lambda * alpha_k >= 0  at that point."""
    K = Z.shape[1]
    th = fit_layer(Z, y, task, 0.0, np.ones(K), fix_w_zero=True)
    t = torch.tensor(th, dtype=torch.float64, requires_grad=True)
    _loss(_scores(Z, t[:K], t[K:]), y, task).backward()
    g = t.grad[:K].numpy()
    return float(max(np.max(-g / alpha), 1e-8))


# ---------------------------------------------------------------------------
# Per-expert penalty strengths
# ---------------------------------------------------------------------------
def alpha_plain(Z, y, task):
    return np.ones(Z.shape[1])


def alpha_adaptive(Z, y, task, gamma: float = 1.0, eps: float = 1e-3):
    """Adaptive lasso: penalty inversely proportional to the expert's weight in the
    unpenalised fit, i.e. to its contribution GIVEN the other experts."""
    pilot = fit_layer(Z, y, task, 0.0, np.ones(Z.shape[1]))[:Z.shape[1]]
    return 1.0 / (pilot + eps) ** gamma


def alpha_performance(Z, y, task, gamma: float = 1.0):
    """Penalty proportional to the expert's INDIVIDUAL validation loss (best expert = 1)."""
    L = np.array([_loss(Z[:, k], y, task).item() for k in range(Z.shape[1])])
    return (L / L.min()) ** gamma


ALPHA_FN = {"layer_l1": alpha_plain, "layer_adaptive": alpha_adaptive,
            "layer_perf": alpha_performance}


# ---------------------------------------------------------------------------
# Choosing lambda: CV inside the validation set, 1-SE rule
# ---------------------------------------------------------------------------
def cv_select(Z: torch.Tensor, y: torch.Tensor, task: str, alpha_fn: Callable,
              rhos: np.ndarray, n_folds: int = 5, seed: int = 0) -> Dict:
    """rhos must be DESCENDING (sparsest first). alpha and lambda_max are recomputed inside
    every fold from that fold's training part only, so no fold sees its own held-out rows."""
    n = Z.shape[0]
    L = np.zeros((n_folds, len(rhos)))
    nnz = np.zeros((n_folds, len(rhos)))
    for f, (tr, te) in enumerate(KFold(n_folds, shuffle=True, random_state=seed).split(np.arange(n))):
        tr, te = torch.as_tensor(tr), torch.as_tensor(te)
        Ztr, ytr, Zte, yte = Z[tr], y[tr], Z[te], y[te]
        alpha = alpha_fn(Ztr, ytr, task)
        lmax = lambda_max(Ztr, ytr, task, alpha)
        init = None
        for j, rho in enumerate(rhos):
            th = fit_layer(Ztr, ytr, task, rho * lmax, alpha, init=init)
            init = th                                   # warm start along the path
            with torch.no_grad():
                L[f, j] = _loss(predict_layer(Zte, th), yte, task).item()
            nnz[f, j] = int((th[:Z.shape[1]] > 0).sum())
    mean, se = L.mean(0), L.std(0, ddof=1) / np.sqrt(n_folds)
    j_min = int(np.argmin(mean))
    j_1se = int(min(j for j in range(len(rhos)) if mean[j] <= mean[j_min] + se[j_min]))
    return {"rho": float(rhos[j_1se]), "j_1se": j_1se, "j_min": j_min, "cv_mean": mean,
            "cv_se": se, "cv_nnz": nnz.mean(0), "cv_loss_at_choice": float(mean[j_1se])}


# ---------------------------------------------------------------------------
# Probability-space baselines
# ---------------------------------------------------------------------------
@torch.no_grad()
def caruana(P: list, y: torch.Tensor, task: str, n_iter: int = 50) -> np.ndarray:
    """Greedy selection WITH replacement; returns weights = counts / size of the best prefix."""
    K = len(P)
    counts, best_counts, best = np.zeros(K), None, float("inf")
    total = torch.zeros_like(P[0])
    for it in range(1, n_iter + 1):
        losses = [prob_loss((total + P[k]) / it, y, task).item() for k in range(K)]
        k = int(np.argmin(losses))
        counts[k] += 1
        total += P[k]
        if losses[k] < best - 1e-12:
            best, best_counts = losses[k], counts.copy()
    return best_counts / best_counts.sum()


def _probs(Z: np.ndarray, task: str) -> list:
    Zt = torch.as_tensor(np.asarray(Z), dtype=torch.float32)
    return [to_prob(Zt[:, k], task) for k in range(Zt.shape[1])]


def _weighted_prob_output(P: list, w: np.ndarray, task: str) -> np.ndarray:
    p = sum(float(w[k]) * P[k] for k in range(len(P)) if w[k] > 0) / float(w.sum())
    return prob_to_output(p, task).numpy()


# ---------------------------------------------------------------------------
# Everything at once
# ---------------------------------------------------------------------------
def combine_all(Zva: np.ndarray, yva: np.ndarray, Zte: np.ndarray, task: str, seed: int = 0,
                n_folds: int = 5, grid_size: int = 20, rho_min: float = 1e-4,
                variants=("uniform", "best_single", "greedy", "caruana", "layer_l0") + LAYER_VARIANTS
                ) -> Dict[str, Dict]:
    """All combiners on one set of frozen experts. Z arrays are (n, K) or (n, K, C) raw outputs.
    Returns {name: {"test_out", "weights", "nnz", "val_loss", ...}}. `test_out` is in the form
    training.regression_metrics / classification_metrics expect (prediction / logits)."""
    K = Zva.shape[1]
    out = {}
    Pva, Pte = _probs(Zva, task), _probs(Zte, task)
    yva_t = torch.as_tensor(np.asarray(yva))
    yva_t = yva_t.long() if task == "multiclass" else yva_t.float()

    def prob_combo(name, w):
        p = sum(float(w[k]) * Pva[k] for k in range(K) if w[k] > 0) / float(w.sum())
        out[name] = {"test_out": _weighted_prob_output(Pte, w, task), "weights": w,
                     "nnz": int((w > 0).sum()), "val_loss": prob_loss(p, yva_t, task).item()}

    if "uniform" in variants:
        prob_combo("uniform", np.ones(K))
    if "best_single" in variants:
        single = [prob_loss(p, yva_t, task).item() for p in Pva]
        w = np.zeros(K); w[int(np.argmin(single))] = 1.0
        prob_combo("best_single", w)
    if "greedy" in variants:
        chosen, _ = greedy_select(Pva, yva_t, task, K)
        w = np.zeros(K); w[chosen] = 1.0
        prob_combo("greedy", w)
    if "caruana" in variants:
        prob_combo("caruana", caruana(Pva, yva_t, task))

    Zv, yv = _t(Zva, yva, task)
    Zt = torch.as_tensor(np.asarray(Zte), dtype=torch.float64)

    def layer_result(name, th, extra=None):
        with torch.no_grad():
            vl = _loss(predict_layer(Zv, th), yv, task).item()
            s = predict_layer(Zt, th).float().numpy()
        out[name] = {"test_out": s, "weights": th[:K], "bias": th[K:], "nnz": int((th[:K] > 0).sum()),
                     "val_loss": vl, **(extra or {})}

    if "layer_l0" in variants:
        layer_result("layer_l0", fit_layer(Zv, yv, task, 0.0, np.ones(K)))

    rhos = np.r_[np.logspace(0, np.log10(rho_min), grid_size), 0.0]
    for name in LAYER_VARIANTS:
        if name not in variants:
            continue
        cv = cv_select(Zv, yv, task, ALPHA_FN[name], rhos, n_folds=n_folds, seed=seed)
        alpha = ALPHA_FN[name](Zv, yv, task)
        lam = cv["rho"] * lambda_max(Zv, yv, task, alpha)
        layer_result(name, fit_layer(Zv, yv, task, lam, alpha),
                     {"rho": cv["rho"], "lambda": lam, "alpha": alpha,
                      "cv_loss": cv["cv_loss_at_choice"], "cv_path": cv})
    return out


# ---------------------------------------------------------------------------
# Self-test:  python stacking.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    def check(ok, msg):
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        return ok

    print("CHECKS")
    rng = np.random.RandomState(0)
    n, K = 2000, 8
    y = rng.randn(n)
    # experts 0-2 good, 3-4 biased +1/-1 (complementary pair), 5-7 pure noise
    Z = np.stack([y + 0.5 * rng.randn(n) for _ in range(3)]
                 + [y + 1.0 + 0.3 * rng.randn(n), y - 1.0 + 0.3 * rng.randn(n)]
                 + [rng.randn(n) for _ in range(3)], 1)
    Zt, yt = _t(Z, y, "regression")

    # 1. lambda_max really zeroes every weight, and just below it something enters
    a = np.ones(K)
    lm = lambda_max(Zt, yt, "regression", a)
    th_hi = fit_layer(Zt, yt, "regression", lm * 1.01, a)
    th_lo = fit_layer(Zt, yt, "regression", lm * 0.8, a)
    check((th_hi[:K] == 0).all() and (th_lo[:K] > 0).any(),
          f"lambda_max={lm:.4f}: all weights exactly 0 above it, some non-zero below")

    # 2. weights are never negative, and the noise experts get exactly zero at moderate lambda
    th = fit_layer(Zt, yt, "regression", lm * 0.05, a)
    check((th[:K] >= 0).all() and (th[5:K] == 0).all(),
          f"w >= 0 everywhere; pure-noise experts 5-7 get exactly 0 (w = {np.round(th[:K], 3)})")

    # 3. lambda = 0 is at least as good in-sample as the plain average
    th0 = fit_layer(Zt, yt, "regression", 0.0, a)
    l0 = _loss(predict_layer(Zt, th0), yt, "regression").item()
    lavg = F.mse_loss(Zt.mean(1), yt).item()
    check(l0 <= lavg + 1e-9, f"unpenalised layer MSE {l0:.4f} <= plain average {lavg:.4f}")

    # 4. the complementary pair: individually poor, jointly useful
    ap = alpha_performance(Zt, yt, "regression")
    aa = alpha_adaptive(Zt, yt, "regression")
    check(ap[3] > ap[0] and ap[4] > ap[0] and th0[3] > 0 and th0[4] > 0,
          f"biased experts 3-4 are individually worse (perf alpha {ap[3]:.2f}, {ap[4]:.2f} vs "
          f"{ap[0]:.2f}) yet the unpenalised layer uses both (w = {th0[3]:.3f}, {th0[4]:.3f})")
    check(aa[5:].min() > aa[:5].max(),
          "adaptive alpha penalises the noise experts more than every useful one")

    # 5. CV picks a lambda, refit, and combine_all runs for every task
    rhos = np.r_[np.logspace(0, -4, 12), 0.0]
    cv = cv_select(Zt, yt, "regression", alpha_plain, rhos, seed=0)
    check(0 <= cv["j_min"] and cv["j_1se"] <= cv["j_min"],
          f"1-SE rule picks a lambda at least as sparse as the CV minimum (rho={cv['rho']:.2e})")

    for task, C in (("regression", None), ("binary", None), ("multiclass", 3)):
        if task == "regression":
            yy, ZZ = y, Z
        elif task == "binary":
            yy = (y > 0).astype(np.float32)
            ZZ = np.stack([(2 * yy - 1) * 2 + rng.randn(n) * s for s in (1, 1, 2, 3, 3, 5, 5, 5)], 1)
        else:
            yy = np.digitize(y, [-0.5, 0.5])
            base = np.eye(3)[yy] * 3
            ZZ = np.stack([base + rng.randn(n, 3) * s for s in (1, 1, 2, 3, 3, 5, 5, 5)], 1)
        va, te = slice(0, 1500), slice(1500, None)
        res = combine_all(ZZ[va], yy[va], ZZ[te], task, seed=0, grid_size=8)
        names_ok = set(res) == {"uniform", "best_single", "greedy", "caruana", "layer_l0", *LAYER_VARIANTS}
        shp = (500,) if C is None else (500, C)
        shapes_ok = all(r["test_out"].shape == shp and np.isfinite(r["test_out"]).all() for r in res.values())
        greedy_ok = res["greedy"]["val_loss"] <= res["best_single"]["val_loss"] + 1e-9
        check(names_ok and shapes_ok and greedy_ok,
              f"{task:10s}: all {len(res)} combiners run, test output {shp}, greedy <= best single on val; "
              f"nnz l1/adaptive/perf = {res['layer_l1']['nnz']}/{res['layer_adaptive']['nnz']}/"
              f"{res['layer_perf']['nnz']} of {ZZ.shape[1]}")
