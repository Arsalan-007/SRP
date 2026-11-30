"""
pack.py  —  SRP v4, notebooks 22-27

An extended copy of hetero.train_hetero (notebook 20). hetero.py itself is NOT modified, so
notebooks 20 and 21 stay exactly reproducible. With default arguments `train_pack` performs
the same computation as `train_hetero` (checked by the self-test: identical test outputs).

What it adds, each switched off by default
------------------------------------------
selectors=("greedy", "crossfit")
    Several ensemble-selection procedures run side by side on the SAME training run. Expert
    training never depends on selection (experts are independent and retire on their own
    validation loss), so every selector sees exactly the same experts; only its choice of
    members and its stopping epoch differ. Training continues until every selector has run out
    of patience.
      greedy    notebook 20: greedy selection on all validation rows, rebuilt every epoch.
      crossfit  notebook 24 (Direction 4): the validation rows are split into k folds; greedy
                runs on k-1 folds and is scored on the held-out fold. The stopping score is the
                OUT-OF-FOLD loss, and the deployed weights are the average of the k fold
                selections (bagged).

track_sets=("te", "sel", ...)
    Every candidate also stores its probabilities on data["X<name>"]. This is needed for
    (a) per-epoch val->test optimism curves (notebook 24, diagnostics only: decisions never
    look at these sets) and (b) member outputs on a separate selection split (notebook 22).

sage={...}                (notebook 23, Direction 1: selection-aware gap-filling)
    After each epoch's selection, experts that do not contribute to the selected ensemble
    (the "gap set") are trained, in the next epoch, towards that ensemble's residuals on the
    TRAINING rows; selected experts keep their plain loss. The reference ensemble is
    frozen (no gradient), so no expert can collude with it.
      regression     target  y~ = y + gamma * (y - F(x))
      classification row weights a(x) = (1 - alpha) + alpha * CE(F(x), y) / mean_batch CE(F, y)
    ref = "selected"  F = the primary selector's ensemble; gap = experts with LOO contribution
                      <= eps (non-members have contribution 0)             -> the proposal
    ref = "all"       F = uniform mean of ALL experts; every expert in the gap set
                      -> the "all-ensemble residual" ablation (online boosting, not selection-aware)
    ref = "ring"      expert i's reference is expert i+1 alone; every expert in the gap set
                      -> a GENet-style neighbour ablation

exploit={...}             (notebook 27, Direction 7: in-run exploit / explore)
    Every `every` epochs, experts that have not contributed for `patience` checks are
    replaced by a perturbed copy of a high-contribution expert.
      fitness = "contribution"  LOO contribution to the selected ensemble, weights inherited  -> proposal
      fitness = "individual"    the expert's own validation loss, weights inherited           -> PBT control
      fitness = "restart"       contribution fitness, but the new expert starts from scratch  -> NES-style control

keep_expert_outputs=True  as in hetero.py, plus outputs on every track set.

Self-test:  python pack.py
"""

import copy
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import KFold

from hetero import (TASKS, _EPS, HeteroExpert, _criterion, _predict_prob, _predict_raw,
                    greedy_select, prob_loss, prob_to_output, to_prob)
from weak_learners import make_feature_subsets

__all__ = ["train_pack", "row_prob_loss", "SAGE_DEFAULT", "EXPLOIT_DEFAULT", "SELECTORS"]

SELECTORS = ("greedy", "crossfit")
SAGE_DEFAULT = dict(ref="selected", gamma=0.5, alpha=0.5, eps=0.0)
EXPLOIT_DEFAULT = dict(fitness="contribution", every=5, patience=2, frac=0.25,
                       factors=(0.8, 1.25), max_dropout=0.5)


# ---------------------------------------------------------------------------
# Per-row losses
# ---------------------------------------------------------------------------
def _row_criterion(out: torch.Tensor, y: torch.Tensor, task: str) -> torch.Tensor:
    """Per-row training criterion on RAW outputs (same as hetero._criterion, unreduced)."""
    if task == "regression":
        return (out.float() - y.float()) ** 2
    if task == "binary":
        return F.binary_cross_entropy_with_logits(out.float(), y.float(), reduction="none")
    return F.cross_entropy(out, y.long(), reduction="none")


def row_prob_loss(p: torch.Tensor, y: torch.Tensor, task: str) -> torch.Tensor:
    """Per-row loss of a PROBABILITY-space prediction (unreduced hetero.prob_loss)."""
    if task == "regression":
        return (p - y.float()) ** 2
    if task == "binary":
        p, yf = p.clamp(_EPS, 1 - _EPS), y.float()
        return -(yf * p.log() + (1 - yf) * (1 - p).log())
    return -p.clamp_min(_EPS).log().gather(1, y.long().view(-1, 1)).squeeze(1)


# ---------------------------------------------------------------------------
# Weighted members
# ---------------------------------------------------------------------------
def _combine(probs: List[torch.Tensor], weights: List[float]) -> torch.Tensor:
    """Weighted average. Equal weights use a plain mean, so results are bit-identical to
    hetero.py's torch.stack(...).mean(0)."""
    if max(weights) - min(weights) < 1e-12:
        return torch.stack(probs).mean(0)
    return sum(w * p for p, w in zip(probs, weights)) / sum(weights)


def _wavg(members: List, key: str, name: Optional[str] = None) -> torch.Tensor:
    """Weighted average of member probabilities. members = [(record, weight)]."""
    probs = [r[key] if name is None else r[key][name] for r, _ in members]
    return _combine(probs, [w for _, w in members])


def _loo_contrib(members: List, y: torch.Tensor, task: str) -> Dict[int, float]:
    """Leave-one-EXPERT-out contribution: loss without all snapshots of expert e, minus the
    ensemble loss. Positive = the ensemble is worse without e. Sole member -> +inf."""
    base = prob_loss(_wavg(members, "val"), y, task).item()
    out = {}
    for e in sorted(set(r["expert"] for r, _ in members)):
        rest = [(r, w) for r, w in members if r["expert"] != e]
        out[e] = float("inf") if not rest else prob_loss(_wavg(rest, "val"), y, task).item() - base
    return out


class _Selector:
    """One ensemble-selection procedure with its own memory, best state and patience."""

    def __init__(self, kind: str, yva: torch.Tensor, task: str, max_members: int,
                 patience: int, n_folds: int = 5, seed: int = 0):
        if kind not in SELECTORS:
            raise ValueError(f"selector must be one of {SELECTORS}, got {kind!r}")
        self.kind, self.y, self.task = kind, yva, task
        self.max_members, self.patience = max_members, patience
        self.prev: List = []                    # [(record, weight)] chosen last epoch
        self.members: List = []                 # chosen this epoch
        self.best: List = []
        self.best_oof: Optional[torch.Tensor] = None
        self.best_score, self.best_insample, self.best_epoch, self.wait = float("inf"), float("inf"), -1, 0
        self.done = False
        self.hist = {"score": [], "insample": [], "size": [], "track": {}}
        if kind == "crossfit":
            n, dev = yva.shape[0], yva.device
            self.folds = [(torch.as_tensor(tr, device=dev), torch.as_tensor(te, device=dev))
                          for tr, te in KFold(n_folds, shuffle=True, random_state=seed).split(np.arange(n))]

    def select(self, cands: List[Dict]):
        vals = [c["val"] for c in cands]
        if self.kind == "greedy":
            chosen, score = greedy_select(vals, self.y, self.task, self.max_members)
            members = [(cands[j], 1.0 / len(chosen)) for j in chosen]
            return members, score, score, None
        oof = torch.empty_like(vals[0])
        weights = np.zeros(len(cands))
        for tr, te in self.folds:
            chosen, _ = greedy_select([v[tr] for v in vals], self.y[tr], self.task, self.max_members)
            oof[te] = torch.stack([vals[j][te] for j in chosen]).mean(0)
            for j in chosen:
                weights[j] += 1.0 / (len(chosen) * len(self.folds))
        score = prob_loss(oof, self.y, self.task).item()
        members = [(cands[j], float(weights[j])) for j in np.flatnonzero(weights > 0)]
        insample = prob_loss(_wavg(members, "val"), self.y, self.task).item()
        return members, score, insample, oof


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_pack(data: Dict[str, torch.Tensor], *, task: str, output_dim: int, n_features: int,
               hparams: List[Dict], feature_frac: float = 0.7, seed: int = 0,
               epochs: int = 400, batch_size: int = 512, ens_patience: int = 20,
               expert_patience: int = 10, max_members: Optional[int] = None,
               hidden_dim: int = 16, embed_dim: int = 32, d_embedding: int = 8,
               n_frequencies: int = 16, activation: str = "gelu",
               eval_batch_size: int = 4096, verbose: bool = False,
               selectors: Sequence[str] = ("greedy",), sel_folds: int = 5,
               track_sets: Sequence[str] = (), keep_expert_outputs: bool = False,
               sage: Optional[Dict] = None, exploit: Optional[Dict] = None,
               log: Optional[Callable[[str], None]] = None) -> Dict:
    """See the module docstring. `data` holds Xtr, ytr, Xva, yva, Xte (+ X<name>, y<name> for
    each track set). The FIRST selector is the primary one: its result fills the top-level,
    hetero-compatible keys, and SAGE / exploit read its ensemble."""
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    K = len(hparams)
    hp = [dict(h) for h in hparams]
    max_members = max_members or K
    device = data["Xtr"].device
    say = log or print
    sage = None if sage is None else {**SAGE_DEFAULT, **sage}
    exploit = None if exploit is None else {**EXPLOIT_DEFAULT, **exploit}
    if sage is not None and sage["ref"] not in ("selected", "all", "ring"):
        raise ValueError(f"sage ref must be selected/all/ring, got {sage['ref']!r}")
    if exploit is not None and exploit["fitness"] not in ("contribution", "individual", "restart"):
        raise ValueError(f"exploit fitness must be contribution/individual/restart, got {exploit['fitness']!r}")
    for name in track_sets:
        if "X" + name not in data:
            raise KeyError(f"track set {name!r} needs data['X{name}']")

    subsets = make_feature_subsets(n_features, K, feature_frac=feature_frac, seed=seed,
                                   ensure_coverage=True)
    arch = dict(hidden_dim=hidden_dim, embed_dim=embed_dim, d_embedding=d_embedding,
                n_frequencies=n_frequencies, activation=activation)
    torch.manual_seed(seed)
    experts = [HeteroExpert(subsets[i], output_dim, h["depth"], h["dropout"], h["sigma"], **arch).to(device)
               for i, h in enumerate(hp)]
    opt = torch.optim.AdamW([{"params": e.parameters(), "lr": h["lr"], "weight_decay": h["weight_decay"]}
                             for e, h in zip(experts, hp)])

    Xtr, ytr, Xva, yva = data["Xtr"], data["ytr"], data["Xva"], data["yva"]
    n = Xtr.shape[0]
    gen = torch.Generator().manual_seed(seed)
    sels = [_Selector(k, yva, task, max_members, ens_patience, sel_folds, seed) for k in selectors]
    primary = sels[0]

    alive = [True] * K
    exp_best, exp_wait = [float("inf")] * K, [0] * K
    exp_best_module: List[Optional[nn.Module]] = [None] * K
    exp_best_epoch = [-1] * K
    cur_val: List[Optional[torch.Tensor]] = [None] * K
    best_all: List[nn.Module] = []
    hist = {"ens_val": [], "all_val": [], "best_single_val": [], "alive": [], "ens_size": []}
    sage_ref, sage_gap = None, [False] * K
    sage_hist = {"gap_size": [], "switches": []}
    prev_member_set: Optional[set] = None
    exploit_events, bad_streak = [], [0] * K
    xrng = np.random.RandomState(seed + 7919)
    t0 = time.time()

    def sage_term(i, out, yb, idx):
        ref = sage_ref if sage_ref.dim() == 1 else sage_ref[i]
        r = ref[idx]
        if task == "regression":
            return F.mse_loss(out.float(), yb.float() + sage["gamma"] * (yb.float() - r))
        a = (1 - sage["alpha"]) + sage["alpha"] * r / r.mean().clamp_min(1e-12)
        return (a * _row_criterion(out, yb, task)).mean()

    for ep in range(epochs):
        # ---- train every live expert (plain loss, or the SAGE loss for gap experts)
        live = [i for i in range(K) if alive[i]]
        for i in live:
            experts[i].train()
        perm = torch.randperm(n, generator=gen).to(device)
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            xb, yb = Xtr[idx], ytr[idx]
            opt.zero_grad(set_to_none=True)
            if sage_ref is None:
                loss = sum(_criterion(experts[i](xb), yb, task) for i in live)
            else:
                loss = sum(sage_term(i, experts[i](xb), yb, idx) if sage_gap[i]
                           else _criterion(experts[i](xb), yb, task) for i in live)
            loss.backward()
            opt.step()

        # ---- validate live experts, retire the ones that stalled
        trained_now = []
        for i in live:
            cur_val[i] = _predict_prob(experts[i], Xva, task, eval_batch_size)
            v = prob_loss(cur_val[i], yva, task).item()
            trained_now.append(i)
            if v < exp_best[i] - 1e-6:
                exp_best[i], exp_wait[i] = v, 0
                if keep_expert_outputs:
                    exp_best_module[i] = copy.deepcopy(experts[i]).eval()
                    exp_best_epoch[i] = ep
            else:
                exp_wait[i] += 1
                if exp_wait[i] >= expert_patience:
                    alive[i] = False

        # ---- this epoch's candidate states, shared by all selectors
        cur_recs = []
        for i in trained_now:
            rec = {"expert": i, "epoch": ep, "val": cur_val[i], "module": None, "track": {}}
            for name in track_sets:
                rec["track"][name] = _predict_prob(experts[i], data["X" + name], task, eval_batch_size)
            cur_recs.append(rec)

        improved_primary = False
        primary_cands = cur_recs + [r for r, _ in primary.prev]
        for sel in sels:
            if sel.done:
                continue
            cands = cur_recs + [r for r, _ in sel.prev]
            members, score, insample, oof = sel.select(cands)
            for r, _ in members:
                if r["module"] is None:            # snapshot only what was actually selected
                    r["module"] = copy.deepcopy(experts[r["expert"]]).eval()
            sel.members = members
            sel.hist["score"].append(score)
            sel.hist["insample"].append(insample)
            sel.hist["size"].append(len(members))
            for name in track_sets:
                yk = data.get("y" + name)
                if yk is not None:
                    sel.hist["track"].setdefault(name, []).append(
                        prob_loss(_wavg(members, "track", name), yk, task).item())
            if score < sel.best_score - 1e-6:
                sel.best_score, sel.best_insample, sel.best_epoch, sel.wait = score, insample, ep, 0
                sel.best, sel.best_oof = members, oof
                improved_primary |= sel is primary
            else:
                sel.wait += 1
                if sel.wait >= sel.patience:
                    sel.done = True
            sel.prev = members

        members = primary.members
        all_val = prob_loss(torch.stack(cur_val).mean(0), yva, task).item()
        hist["ens_val"].append(primary.hist["score"][-1] if primary.hist["score"] else float("nan"))
        hist["all_val"].append(all_val)
        hist["best_single_val"].append(min(prob_loss(c["val"], yva, task).item() for c in primary_cands))
        hist["alive"].append(sum(alive))
        hist["ens_size"].append(len(members))
        if improved_primary:
            best_all = [copy.deepcopy(e).eval() for e in experts]

        member_set = set(r["expert"] for r, _ in members)
        sage_hist["switches"].append(np.nan if prev_member_set is None
                                     else len(member_set ^ prev_member_set))
        prev_member_set = member_set

        # ---- SAGE: next epoch's reference ensemble and gap set
        if sage is not None:
            if sage["ref"] == "selected":
                ptr = _combine([_predict_prob(r["module"], Xtr, task, eval_batch_size) for r, _ in members],
                               [w for _, w in members])
                contrib = _loo_contrib(members, yva, task)
                sage_gap = [contrib.get(i, 0.0) <= sage["eps"] for i in range(K)]
            else:
                probs = [_predict_prob(e, Xtr, task, eval_batch_size) for e in experts]
                ptr = torch.stack(probs).mean(0) if sage["ref"] == "all" \
                    else torch.stack([probs[(i + 1) % K] for i in range(K)])
                sage_gap = [True] * K
            if task == "regression":
                sage_ref = ptr.float()
            elif ptr.dim() == (1 if task == "binary" else 2):
                sage_ref = row_prob_loss(ptr, ytr, task)
            else:                                   # ring: one reference per expert
                sage_ref = torch.stack([row_prob_loss(ptr[i], ytr, task) for i in range(K)])
            sage_hist["gap_size"].append(int(sum(sage_gap[i] for i in range(K) if alive[i])))

        # ---- exploit / explore
        if exploit is not None and (ep + 1) % exploit["every"] == 0:
            ev = _exploit_step(exploit, experts, hp, opt, members, cur_val, exp_best, yva, task,
                               bad_streak, xrng, subsets, output_dim, arch, device, seed, ep)
            for e in ev:
                i = e["target"]
                alive[i], exp_best[i], exp_wait[i] = True, float("inf"), 0
                exp_best_module[i], exp_best_epoch[i] = None, -1
            exploit_events += ev

        if verbose and (ep + 1) % 25 == 0:
            say(f"    epoch {ep + 1:3d} | ens val {hist['ens_val'][-1]:.4f} | all-avg val {all_val:.4f} "
                f"| alive {sum(alive):2d}/{K} | members {len(members)}")
        if all(s.done for s in sels) or not any(alive):
            break

    # ---- test predictions (the test set is touched only here, after selection is final)
    Xte = data["Xte"]

    sel_results = {}
    for sel in sels:
        mp = [_predict_prob(r["module"], Xte, task, eval_batch_size) for r, _ in sel.best]
        ws = [w for _, w in sel.best]
        sel_results[sel.kind] = {
            "test_out": prob_to_output(_combine(mp, ws), task).cpu().numpy(),
            "member_test_probs": torch.stack(mp).cpu().numpy(), "member_weights": np.array(ws),
            "oof_out": (None if sel.best_oof is None
                        else prob_to_output(sel.best_oof, task).cpu().numpy()),
            "val_out": prob_to_output(_wavg(sel.best, "val"), task).cpu().numpy(),
            "track_out": {name: prob_to_output(_wavg(sel.best, "track", name), task).cpu().numpy()
                          for name in track_sets},
            "score": sel.best_score, "insample": sel.best_insample, "best_epoch": sel.best_epoch,
            "members": [(r["expert"], r["epoch"], w) for r, w in sel.best],
            "history": sel.hist,
        }
    pr = sel_results[primary.kind]
    all_p = torch.stack([_predict_prob(m, Xte, task, eval_batch_size) for m in best_all]).mean(0)
    member_ids = [m[0] for m in pr["members"]]
    bep = primary.best_epoch

    extra = {}
    if keep_expert_outputs:
        best = [m if m is not None else copy.deepcopy(e).eval() for m, e in zip(exp_best_module, experts)]
        sets = {"va": Xva, "te": Xte, **{name: data["X" + name] for name in track_sets}}
        extra = {"expert_outputs": {k: torch.stack([_predict_raw(m, X, eval_batch_size) for m in best], 1)
                                    .cpu().numpy() for k, X in sets.items()},
                 "expert_best_val": list(exp_best), "expert_best_epoch": list(exp_best_epoch)}
        extra["expert_val_out"] = extra["expert_outputs"]["va"]
        extra["expert_test_out"] = extra["expert_outputs"]["te"]
    return {
        **extra,
        "test_out": pr["test_out"],
        "test_out_all": prob_to_output(all_p, task).cpu().numpy(),
        "best_epoch": bep, "epochs_run": len(hist["ens_val"]),
        "seconds": time.time() - t0,
        "n_params": sum(e.num_parameters() for e in experts),
        "val_ens": primary.best_score, "val_all": hist["all_val"][bep],
        "val_best_single": hist["best_single_val"][bep],
        "ens_size": len(pr["members"]), "n_distinct": len(set(member_ids)),
        "member_experts": member_ids, "member_epochs": [m[1] for m in pr["members"]],
        "hparams": hparams, "hparams_final": hp, "history": hist,
        "selectors": sel_results, "sage_history": sage_hist, "exploit_events": exploit_events,
    }


# ---------------------------------------------------------------------------
# Exploit / explore
# ---------------------------------------------------------------------------
def _set_dropout(module: nn.Module, p: float):
    for m in module.body.modules():
        if isinstance(m, nn.Dropout):
            m.p = p


def _exploit_step(cfg, experts, hp, opt, members, cur_val, exp_best, yva, task, bad_streak,
                  rng, subsets, output_dim, arch, device, seed, ep) -> List[Dict]:
    K = len(experts)
    q = max(1, int(round(cfg["frac"] * K)))
    if cfg["fitness"] == "individual":
        own = np.array([prob_loss(cur_val[i], yva, task).item() if cur_val[i] is not None else exp_best[i]
                        for i in range(K)])
        order = np.argsort(own)                     # best first
        fit = -own
        bad = set(order[-q:].tolist())
        sources = order[:q].tolist()
    else:
        contrib = _loo_contrib(members, yva, task)
        fit = np.array([min(contrib.get(i, 0.0), 1e9) for i in range(K)])
        bad = {i for i in range(K) if fit[i] <= 0}
        pos = [i for i in np.argsort(-fit) if fit[i] > 0]
        sources = pos[:q]
    for i in range(K):
        bad_streak[i] = bad_streak[i] + 1 if i in bad else 0
    if not sources:
        return []
    ready = [i for i in range(K) if bad_streak[i] >= cfg["patience"] and i not in sources]
    ready = sorted(ready, key=lambda i: fit[i])[:q]  # least fit first
    events = []
    lo, hi = cfg["factors"]
    for i in ready:
        j = int(sources[rng.randint(len(sources))])
        new = dict(hp[j])
        new["lr"] = float(hp[j]["lr"] * rng.choice([lo, hi]))
        new["weight_decay"] = float(hp[j]["weight_decay"] * rng.choice([lo, hi]))
        if hp[j]["dropout"] > 0:
            new["dropout"] = float(min(cfg["max_dropout"], hp[j]["dropout"] * rng.choice([lo, hi])))
        if cfg["fitness"] == "restart":
            new["sigma"] = float(hp[j]["sigma"] * rng.choice([lo, hi]))
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed * 100003 + ep * 101 + i)
                module = HeteroExpert(subsets[i], output_dim, new["depth"], new["dropout"],
                                      new["sigma"], **arch).to(device)
        else:
            module = copy.deepcopy(experts[j])
            _set_dropout(module, new["dropout"])
        module.train()
        g = opt.param_groups[i]
        for p in g["params"]:
            opt.state.pop(p, None)
        g["params"] = list(module.parameters())
        g["lr"], g["weight_decay"] = new["lr"], new["weight_decay"]
        experts[i] = module
        hp[i] = new
        bad_streak[i] = 0
        events.append({"epoch": ep, "target": i, "source": j, "hparams": new})
    return events


# ---------------------------------------------------------------------------
# Self-test:  python pack.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from hetero import sample_hparams, train_hetero

    def check(ok, msg):
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        return ok

    print("CHECKS")
    torch.manual_seed(0)
    N, F_IN = 600, 10
    X = torch.randn(N, F_IN)
    signal = X[:, 0] * 2 + torch.sin(3 * X[:, 1]) - X[:, 2] * X[:, 3]
    targets = {"regression": (signal, 1), "binary": ((signal > 0).float(), 1),
               "multiclass": (torch.bucketize(signal, torch.tensor([-1.0, 1.0])), 3)}
    kw = dict(n_features=F_IN, hparams=sample_hparams(6, seed=1), seed=0, epochs=12, batch_size=64,
              ens_patience=4, expert_patience=3)

    def mk(y):
        return {"Xtr": X[:400], "ytr": y[:400], "Xva": X[400:500], "yva": y[400:500],
                "Xte": X[500:], "yte": y[500:], "Xsel": X[450:500], "ysel": y[450:500]}

    # 1. defaults reproduce hetero.train_hetero exactly
    for task, (y, od) in targets.items():
        a = train_hetero(mk(y), task=task, output_dim=od, **kw)
        b = train_pack(mk(y), task=task, output_dim=od, **kw)
        check(np.allclose(a["test_out"], b["test_out"], atol=1e-6) and a["best_epoch"] == b["best_epoch"]
              and a["member_experts"] == b["member_experts"]
              and np.allclose(a["test_out_all"], b["test_out_all"], atol=1e-6),
              f"{task:10s}: train_pack(defaults) == train_hetero (test outputs, best epoch, members)")

    # 2. two selectors on one run: greedy part unchanged, crossfit scored out of fold
    y, od = targets["multiclass"]
    a = train_pack(mk(y), task="multiclass", output_dim=od, **kw)
    b = train_pack(mk(y), task="multiclass", output_dim=od, selectors=("greedy", "crossfit"),
                   track_sets=("te", "sel"), keep_expert_outputs=True, **kw)
    cf = b["selectors"]["crossfit"]
    wsum = sum(m[2] for m in cf["members"])
    check(np.allclose(a["test_out"], b["selectors"]["greedy"]["test_out"], atol=1e-6)
          and abs(wsum - 1) < 1e-6 and np.isfinite(cf["score"])
          and cf["test_out"].shape == (100, 3) and np.isfinite(cf["test_out"]).all(),
          f"greedy+crossfit: greedy result unchanged, bagged weights sum to {wsum:.3f}, "
          f"OOF {cf['score']:.4f} vs in-sample {cf['insample']:.4f}")
    g = b["selectors"]["greedy"]
    check(np.allclose(g["track_out"]["te"], g["test_out"], atol=1e-5)
          and b["expert_outputs"]["sel"].shape == (50, 6, 3)
          and len(g["history"]["track"]["te"]) == len(g["history"]["score"]),
          "tracked test outputs equal the final test outputs; expert outputs on extra sets returned")

    # 3. SAGE: runs for every reference and task, gap sets recorded, loss reduces to plain at gamma=0
    for task, (y, od) in targets.items():
        for ref in ("selected", "all", "ring"):
            r = train_pack(mk(y), task=task, output_dim=od, sage={"ref": ref}, **kw)
            ok = np.isfinite(r["test_out"]).all() and len(r["sage_history"]["gap_size"]) == r["epochs_run"]
            if not ok:
                break
        check(ok, f"{task:10s}: SAGE selected / all / ring all train; gap set recorded every epoch")
    y, od = targets["regression"]
    a = train_pack(mk(y), task="regression", output_dim=od, **kw)
    b = train_pack(mk(y), task="regression", output_dim=od, sage={"ref": "all", "gamma": 0.0}, **kw)
    check(np.allclose(a["test_out"], b["test_out"], atol=1e-5),
          "SAGE with gamma=0 trains exactly like plain independent experts")
    y, od = targets["binary"]
    a = train_pack(mk(y), task="binary", output_dim=od, **kw)
    b = train_pack(mk(y), task="binary", output_dim=od, sage={"ref": "all", "alpha": 0.0}, **kw)
    check(np.allclose(a["test_out"], b["test_out"], atol=1e-5),
          "SAGE with alpha=0 trains exactly like plain independent experts")

    # 4. exploit / explore: events happen, replaced experts are trainable copies
    for fit in ("contribution", "individual", "restart"):
        y, od = targets["multiclass"]
        r = train_pack(mk(y), task="multiclass", output_dim=od,
                       exploit={"fitness": fit, "every": 2, "patience": 1}, **{**kw, "epochs": 14})
        ev = r["exploit_events"]
        ok = np.isfinite(r["test_out"]).all() and all(e["target"] != e["source"] for e in ev)
        check(ok, f"exploit fitness={fit:12s}: {len(ev)} replacement events, test output finite")

    # 5. row losses agree with the reduced ones
    p = torch.rand(50, 3); p = p / p.sum(1, keepdim=True); yy = torch.randint(0, 3, (50,))
    check(abs(row_prob_loss(p, yy, "multiclass").mean().item() - prob_loss(p, yy, "multiclass").item()) < 1e-6,
          "row_prob_loss averages to hetero.prob_loss")
