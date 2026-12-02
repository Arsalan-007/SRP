"""
tuning.py  —  SRP v4

Optuna hyperparameter search, shared by the notebooks.

Neural studies
--------------
Several worker processes share ONE study through a journal file, so a study with N
trials finishes ~N_workers times faster. Every trial:
  * builds a model from the sampled parameters (always model seed 0, so trials compare
    configurations rather than lucky initialisations),
  * trains it with the shared `training.train_model` contract,
  * reports the validation loss after every epoch so the MedianPruner can stop trials
    that are clearly worse than the median at the same epoch,
  * returns the best VALIDATION loss of the final prediction. The test set is never seen.
The chosen configuration is then re-trained on several seeds and evaluated on test.

Search spaces
-------------
`num_learners` (K) is searched jointly with the parameters it interacts with. The best K
depends on how wide each expert is and how many columns it sees, so tuning K with
everything else frozen would just return the best K for the step-3 defaults.

XGBoost
-------
Tuned with the same number of Optuna trials as each neural study, so neither side of the
comparison gets more search effort than the other.
"""

import sys
import time
from typing import Dict, Optional

import numpy as np
import optuna
import torch
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

from attention import AttentionConfig
from embeddings import EmbeddingConfig
from feature_gating import FeatureGateConfig
from model import PlainMLP, SRPConfig, SRPModel, make_arm
from training import evaluate, train_model
from weak_learners import WeakLearnerConfig, default_ens

__all__ = ["NN_ARMS", "STEP3_DEFAULTS", "suggest_params", "build_model", "run_config",
           "create_study", "optuna_worker", "tune_xgb", "make_xgb", "xgb_metrics",
           "load_study"]

NN_ARMS = ("meanpool", "causal", "conf_uniform")

# Arms that pool at the OUTPUT level and share one head across experts. They take the same
# capacity knobs as meanpool (head width/depth) but no attention knobs.
_OUTPUT_POOL_ARMS = ("conf_uniform", "conf_static", "conf_dynamic", "conf_sigmoid",
                     "conf_gumbel", "expert_beta", "conf_beta")

# The step-3 configurations, expressed in this module's parameter format.
# The expert fields come from weak_learners.default_ens() so they cannot drift from the
# rest of the codebase; only the per-arm training/aggregator knobs are spelled out here.
_ENS = {k: v for k, v in default_ens().items()
        if k in ("num_learners", "hidden_dim", "embed_dim", "depth", "feature_frac", "dropout")}
STEP3_DEFAULTS = {
    "meanpool": dict(**_ENS, lr=1e-3, weight_decay=1e-4, head_hidden=148, head_depth=2),
    "causal":   dict(**_ENS, lr=1e-3, weight_decay=1e-4, num_heads=4, attn_depth=2),
}


# ---------------------------------------------------------------------------
# Search space & model construction
# ---------------------------------------------------------------------------
def suggest_params(trial: optuna.Trial, arm: str, k_range=(2, 64), wide: bool = False,
                   search_shared: bool = False, embed_space: str = "default") -> Dict:
    """Sample one configuration.

    wide: widen the capacity knobs (hidden_dim, embed_dim, depth, head width). The narrow
        default is what notebooks 09-19 searched and is kept so re-running them reproduces.
        Covertype showed capacity is the binding constraint there (+1.73% from hidden
        16 -> 256, notebook 20), so a "what is the ceiling?" search must set wide=True —
        otherwise it reports the ceiling of the cap, not of the architecture.
    embed_space: "default" is the space the completed tuning run used, kept so that run
        reproduces. "final" applies what notebook 23 measured afterwards: sigma reaches down
        to 0.003 (Jannis's optimum sat below the old 0.01 floor) and "none" is dropped,
        because a controlled 720-run sweep found a periodic embedding beats no embedding on
        7 of 8 benchmarks at p<0.0001 — the joint search only picked "none" on five of them
        because it lacks the power to resolve a sub-1% effect while nine other knobs move.
    search_shared: let Optuna choose the TabM-style shared weight matrix with rank-1
        per-expert adapters (weak_learners.SharedWeightEnsemble) instead of independent
        experts. Notebook 20 found this wins on Covertype and loses on CA/HI, so the right
        choice is per-dataset — which is exactly what a per-dataset search is for.
    """
    hi_hidden, hi_head = (512, 512) if wide else (64, 256)
    embed_choices = [16, 32, 64, 128, 256] if wide else [16, 32, 64]
    p = {
        "num_learners": trial.suggest_int("num_learners", k_range[0], k_range[1], log=True),
        "hidden_dim":   trial.suggest_int("hidden_dim", 8, hi_hidden, log=True),
        "embed_dim":    trial.suggest_categorical("embed_dim", embed_choices),
        "depth":        trial.suggest_int("depth", 1, 3 if wide else 2),
        "feature_frac": trial.suggest_float("feature_frac", 0.3, 1.0),
        "dropout":      trial.suggest_float("dropout", 0.0, 0.3),
        "lr":           trial.suggest_float("lr", 3e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
    }
    if search_shared:
        p["shared"] = trial.suggest_categorical("shared", [False, True])
    if arm == "meanpool" or arm in _OUTPUT_POOL_ARMS:
        # The head is the only aggregation capacity these arms have, so its size is searched.
        p["head_hidden"] = trial.suggest_int("head_hidden", 32, hi_head, log=True)
        p["head_depth"] = trial.suggest_int("head_depth", 1, 2)
    elif arm == "causal":
        p["num_heads"] = trial.suggest_categorical("num_heads", [2, 4])
        p["attn_depth"] = trial.suggest_int("attn_depth", 1, 3)
    else:
        raise ValueError(f"unknown arm {arm!r}; choose from {NN_ARMS}")

    if arm in ("expert_beta", "conf_beta"):
        # Weight on the per-expert accountability term. A CPU run on California (5 seeds,
        # step-3 defaults) put the optimum near 0.3: +3.47% over conf_uniform at beta=0.3
        # against +1.93% at 0.1 and +2.45% at 1.0, so the useful range is roughly a decade
        # either side of 0.3 and log spacing resolves it better than uniform.
        # The floor is 1e-3, not 0.0, because make_arm() REJECTS beta<=0 for these arms
        # (model.py) -- a sampled 0.0 would crash the trial, not disable the term. At 1e-3
        # the term contributes ~0.1% of the loss, which is "off" for practical purposes,
        # so the search can still walk back to the conf_uniform behaviour on its own.
        p["expert_loss_beta"] = trial.suggest_float("expert_loss_beta", 1e-3, 1.0, log=True)

    # Per-feature embeddings (embeddings.py) are now part of the architecture, so a real
    # hyperparameter search has to cover them too — searching everything else with the
    # embedding frozen at one setting would just find the best config FOR that setting.
    if embed_space not in ("default", "final"):
        raise ValueError(f"embed_space must be 'default' or 'final', got {embed_space!r}")
    modes = ["linear", "periodic"] if embed_space == "final" else ["none", "linear", "periodic"]
    lo_sigma = 0.003 if embed_space == "final" else 0.01
    p["embedding_mode"] = trial.suggest_categorical("embedding_mode", modes)
    if p["embedding_mode"] != "none":
        p["d_embedding"] = trial.suggest_categorical("d_embedding", [4, 8, 16])
        if p["embedding_mode"] == "periodic":
            p["n_frequencies"] = trial.suggest_categorical("n_frequencies", [8, 16, 32])
            p["sigma"] = trial.suggest_float("sigma", lo_sigma, 1.0, log=True)
    return p


def _embedding_config(params: Dict) -> EmbeddingConfig:
    mode = params.get("embedding_mode", "none")
    if mode == "none":
        return EmbeddingConfig(mode="none")
    kw = dict(mode=mode, d_embedding=params["d_embedding"])
    if mode == "periodic":
        kw.update(n_frequencies=params["n_frequencies"], sigma=params["sigma"])
    elif mode == "tabpack":
        # Opt-in, like piecewise_linear: NOT in suggest_params's categorical list, because
        # adding it there would change the search space and break comparability with the
        # completed per-dataset tuning run. Set params["embedding_mode"]="tabpack".
        kw["sigma"] = params.get("sigma", 0.1)
    elif mode == "piecewise_linear":
        # Not part of suggest_params's default search space (needs training-data bin edges,
        # computed by run_config below — an opt-in mode, like gate_mode/ncl_lambda). Set
        # params["embedding_mode"]="piecewise_linear" and optionally "n_bins" directly.
        kw["n_bins"] = params.get("n_bins", 16)
    return EmbeddingConfig(**kw)


def _gate_config(params: Dict) -> FeatureGateConfig:
    """Not part of `suggest_params`'s default search space (feature_gating.py is a
    separate, later hypothesis — see notebook 10). Opt in per-run by adding
    "gate_mode" (and optionally "gate_hidden_dim") to a params dict before calling
    `build_model`/`run_config`; absent, this is a no-op, same as every arm before
    gating existed."""
    mode = params.get("gate_mode", "none")
    if mode == "none":
        return FeatureGateConfig(mode="none")
    return FeatureGateConfig(mode=mode, hidden_dim=params.get("gate_hidden_dim", 0))


def build_model(arm: str, params: Dict, in_dim: int, seed: int, task: str = "regression",
                output_dim: int = 1, batched: bool = True, bin_edges=None) -> SRPModel:
    """Model for one parameter set. Sets torch.manual_seed(seed) before construction.

    bin_edges: required iff params["embedding_mode"]="piecewise_linear" — computed by
    run_config() below from training data; build_model() itself stays data-optional."""
    ens = WeakLearnerConfig(num_learners=params["num_learners"], hidden_dim=params["hidden_dim"],
                            embed_dim=params["embed_dim"], depth=params["depth"],
                            dropout=params["dropout"], feature_frac=params["feature_frac"],
                            seed=seed, batched=batched, gate=_gate_config(params),
                            shared=params.get("shared", False))
    torch.manual_seed(seed)
    emb = _embedding_config(params)
    if arm == "meanpool":
        cfg = SRPConfig(aggregator="meanpool", head_hidden=params["head_hidden"],
                        head_depth=params["head_depth"], head_dropout=params["dropout"],
                        task=task, output_dim=output_dim, embedding=emb)
        return SRPModel(in_dim, ens, None, cfg, bin_edges=bin_edges)
    if arm == "meanpool_ncl":
        # Not part of suggest_params's default search space (ncl.py is a separate, later
        # hypothesis — see notebook 11). Opt in via params["ncl_lambda"] (and optionally
        # "ncl_detach_mean"); absent, ncl_lambda defaults to 0.0 — plain independent
        # per-learner training under output-level pooling, isolating the pooling-point
        # change from the penalty itself, same idea as _gate_config above.
        cfg = SRPConfig(aggregator="meanpool", pool_level="output",
                        ncl_lambda=params.get("ncl_lambda", 0.0),
                        ncl_detach_mean=params.get("ncl_detach_mean", False),
                        head_hidden=params["head_hidden"], head_depth=params["head_depth"],
                        head_dropout=params["dropout"], task=task, output_dim=output_dim,
                        embedding=emb)
        return SRPModel(in_dim, ens, None, cfg, bin_edges=bin_edges)
    if arm in ("conf_uniform", "conf_static", "conf_dynamic", "conf_sigmoid", "conf_gumbel",
               "expert_beta", "conf_beta"):
        # Output-level pooling with a loss/weighting variant. make_arm() already owns the
        # name -> SRPConfig mapping, and its head defaults (head_hidden=embed_dim, depth=1,
        # dropout=0.1) are exactly what BASE_PARAMS passes, so reuse it rather than
        # restating every config here. Opt into beta via params["expert_loss_beta"].
        return make_arm(arm, in_dim, ens, None, task=task, output_dim=output_dim,
                        embedding=emb, bin_edges=bin_edges,
                        expert_loss_beta=params.get("expert_loss_beta", 0.0),
                        head_hidden=params.get("head_hidden"),
                        head_depth=params.get("head_depth", 1),
                        head_dropout=params.get("dropout", 0.1))
    if arm == "causal":
        att = AttentionConfig(embed_dim=params["embed_dim"], num_heads=params["num_heads"],
                              attn_depth=params["attn_depth"], dropout=params["dropout"],
                              need_weights=False)
        cfg = SRPConfig(aggregator="causal", readout="last", head_dropout=params["dropout"],
                        task=task, output_dim=output_dim, embedding=emb)
        return SRPModel(in_dim, ens, att, cfg, bin_edges=bin_edges)
    raise ValueError(f"unknown arm {arm!r}; choose from {NN_ARMS}")


def _tensors(arrays: Dict[str, np.ndarray], device=None) -> Dict[str, torch.Tensor]:
    from training import to_tensors
    return to_tensors(arrays, device)


def run_config(arm: str, params: Dict, arrays: Dict[str, np.ndarray], seed: int,
               task: str = "regression", output_dim: int = 1, epochs: int = 200,
               patience: int = 20, threads: Optional[int] = None) -> Dict:
    """Train one configuration on one seed with the standard protocol; val + test metrics."""
    if threads:
        torch.set_num_threads(threads)
    data = _tensors(arrays)
    bin_edges = None
    if params.get("embedding_mode") == "piecewise_linear":
        from embeddings import compute_quantile_bins
        bin_edges = compute_quantile_bins(arrays["Xtr"], params.get("n_bins", 16))
    model = build_model(arm, params, data["Xtr"].shape[1], seed, task, output_dim, bin_edges=bin_edges)
    # Optimizer is opt-in through params, same convention as ncl_lambda above: absent, this
    # is exactly the AdamW path every result so far was produced with. See muon.py.
    model, hist = train_model(model, data, seed=seed, epochs=epochs, patience=patience,
                              lr=params["lr"], weight_decay=params["weight_decay"],
                              optimizer=params.get("optimizer", "adamw"),
                              muon_lr=params.get("muon_lr", 0.02))
    val = evaluate(model, data["Xva"], arrays["yva"], task)
    test = evaluate(model, data["Xte"], arrays["yte"], task)
    return {"arm": arm, "seed": seed, "K": params["num_learners"],
            "n_params": model.num_parameters(),
            **{f"val_{k}": v for k, v in val.items()}, **{f"test_{k}": v for k, v in test.items()},
            "best_epoch": hist["best_epoch"] + 1, "seconds": hist["seconds"]}


# ---------------------------------------------------------------------------
# Parallel Optuna study
# ---------------------------------------------------------------------------
def _storage(path: str) -> JournalStorage:
    return JournalStorage(JournalFileBackend(str(path)))


def _sampler(seed: int) -> optuna.samplers.TPESampler:
    # constant_liar: running trials count as "bad" so parallel workers spread out
    # instead of all sampling the same promising region.
    return optuna.samplers.TPESampler(seed=seed, multivariate=True, constant_liar=True,
                                      n_startup_trials=10)


def _pruner() -> optuna.pruners.MedianPruner:
    return optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=20)


def create_study(study_name: str, storage_path: str) -> optuna.Study:
    return optuna.create_study(study_name=study_name, storage=_storage(storage_path),
                               direction="minimize", sampler=_sampler(0), pruner=_pruner(),
                               load_if_exists=True)


def load_study(study_name: str, storage_path: str) -> optuna.Study:
    return optuna.load_study(study_name=study_name, storage=_storage(storage_path))


def optuna_worker(arm: str, study_name: str, storage_path: str, n_trials: int, worker_seed: int,
                  arrays: Dict[str, np.ndarray], task: str = "regression", output_dim: int = 1,
                  threads: int = 2, trial_epochs: int = 150, trial_patience: int = 15,
                  project_dir: Optional[str] = None, wide: bool = False,
                  search_shared: bool = False, max_params: Optional[int] = None,
                  embed_space: str = "default") -> int:
    """Run `n_trials` trials of a shared study inside one worker process.

    max_params: prune before training any model above this parameter count. With wide=True
        the space reaches ~22M-parameter models whose trials cost hours, which would eat the
        budget without being informative; the cap keeps every trial comparably priced."""
    if project_dir and project_dir not in sys.path:
        sys.path.insert(0, project_dir)
    torch.set_num_threads(threads)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.load_study(study_name=study_name, storage=_storage(storage_path),
                              sampler=_sampler(worker_seed), pruner=_pruner())
    data = _tensors(arrays)
    in_dim = data["Xtr"].shape[1]

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, arm, wide=wide, search_shared=search_shared,
                                embed_space=embed_space)
        model = build_model(arm, params, in_dim, seed=0, task=task, output_dim=output_dim)
        n_params = model.num_parameters()
        trial.set_user_attr("n_params", n_params)
        if max_params is not None and n_params > max_params:
            raise optuna.TrialPruned()

        def report(epoch, val_loss):
            trial.report(val_loss, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        t0 = time.time()
        model, hist = train_model(model, data, seed=0, epochs=trial_epochs,
                                  patience=trial_patience, lr=params["lr"],
                                  weight_decay=params["weight_decay"], epoch_callback=report)
        trial.set_user_attr("best_epoch", hist["best_epoch"] + 1)
        trial.set_user_attr("seconds", time.time() - t0)
        return hist["best_val"]

    study.optimize(objective, n_trials=n_trials)
    return worker_seed


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------
def _xgb_suggest(trial: optuna.Trial) -> Dict:
    return {
        "n_estimators":     trial.suggest_int("n_estimators", 100, 1000, log=True),
        "max_depth":        trial.suggest_int("max_depth", 3, 12),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
    }


def make_xgb(params: Dict, task: str, seed: int = 0, n_jobs: int = -1):
    from xgboost import XGBClassifier, XGBRegressor
    common = dict(tree_method="hist", random_state=seed, n_jobs=n_jobs, **params)
    return XGBRegressor(**common) if task == "regression" else XGBClassifier(**common)


def xgb_metrics(model, X, y, task: str) -> Dict[str, float]:
    from training import classification_metrics, regression_metrics
    if task == "regression":
        return regression_metrics(y, model.predict(X))
    if task == "binary":
        p = model.predict_proba(X)[:, 1]
        logits = np.log(np.clip(p, 1e-12, 1)) - np.log(np.clip(1 - p, 1e-12, 1))
        return classification_metrics(y, logits, task)
    return classification_metrics(y, model.predict_proba(X), task)


def tune_xgb(arrays: Dict[str, np.ndarray], task: str, n_trials: int = 40, seed: int = 0,
             n_jobs: int = -1) -> optuna.Study:
    """TPE search scored on the validation set (R² for regression, accuracy otherwise)."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    key = "r2" if task == "regression" else "acc"
    ytr = arrays["ytr"] if task == "regression" else arrays["ytr"].astype(int)

    def objective(trial):
        m = make_xgb(_xgb_suggest(trial), task, seed, n_jobs).fit(arrays["Xtr"], ytr)
        return xgb_metrics(m, arrays["Xva"], arrays["yva"], task)[key]

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True))
    study.optimize(objective, n_trials=n_trials)
    return study
