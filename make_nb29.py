"""Generate v4/29_covertype_ceiling.ipynb — does Covertype improve with a longer budget?

Run:  python3 make_nb29.py
"""
import json, os

def _lines(src):
    # nbformat joins `source` with "" -- each line must keep its own trailing newline.
    return [l + "\n" for l in src.strip("\n").split("\n")]

def md(src):   return {"cell_type": "markdown", "metadata": {}, "source": _lines(src)}
def code(src): return {"cell_type": "code", "metadata": {}, "execution_count": None,
                       "outputs": [], "source": _lines(src)}

cells = []

cells.append(md(r"""
# 29 — Covertype's ceiling: is 0.9686 a budget artefact?

Covertype is the one benchmark where our reported number is **known** to be a lower bound,
and it is limited in two independent ways:

1. **Epochs.** `tune_all.py` trained with a **200-epoch cap**. In notebook 23's sweep —
   at the *default*, much narrower architecture — Covertype's mean best epoch was **212**,
   with individual runs reaching **347**. Every other benchmark converged in under 50 epochs
   except California (136). So Covertype's tuned models were plausibly still improving when
   the cap stopped them.
2. **Search.** Its Optuna study selected trial **#120 of 120** and was still improving at the
   final trial. That is a separate limit and this notebook does not address it.

This notebook addresses (1) only, and adds a third possibility the first does not cover:
the run may have been stopped by **patience**, not by the cap. A patience of 20 on a noisy
validation curve stops a model that would still have improved. So the budget is widened on
both axes.

## Arms

All use Covertype's tuned configuration, loaded from `tune_all.py`'s own `summary.json`.
Nothing about the model changes — only how long it is allowed to train.

| arm | epoch cap | patience | |
|---|---|---|---|
| `cap200_p20` | 200 | 20 | **exact reproduction of the tuning protocol** |
| `cap1500_p20` | 1500 | 20 | more epochs, same stopping rule |
| `cap1500_p50` | 1500 | 50 | more epochs, more tolerant stopping rule |

`cap200_p20` is the control: if it does not reproduce the published $0.9686 \pm 0.0010$,
something other than the budget differs and the rest of the notebook is not interpretable.

## Pre-registered decision rules

* **MAIN.** `cap1500_p50` beats `cap200_p20` with a paired $t$-test $p<0.05$ over 5 seeds and
  a positive mean → **Covertype's number should be restated at the longer budget.**
* **DIAGNOSTIC — which limit bound it?** Report each arm's mean best epoch.
  * If `cap1500_*` best epochs sit **below 200**, the cap was never binding and the ceiling is
    real at this configuration.
  * If they sit **above 200**, the published number was truncated.
* **PATIENCE.** If `cap1500_p50` beats `cap1500_p20` significantly, the stopping *rule* was the
  binding constraint, not the cap — a separate and more interesting finding, because it would
  apply to every dataset, not just this one.

A run that reaches 1500 epochs without early-stopping is flagged: the ceiling would still be
unreached and the experiment would need rerunning with a larger cap.
"""))

cells.append(code(r"""
import os, sys, time, json, subprocess, warnings
warnings.filterwarnings("ignore")
PROJECT_DIR = os.getcwd(); sys.path.insert(0, PROJECT_DIR)
os.environ["PYTHONPATH"] = PROJECT_DIR + os.pathsep + os.environ.get("PYTHONPATH", "")

import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from scipy import stats
from joblib import Parallel, delayed

import benchmarks_rtdl
from training import get_device
from plotting import apply_style, INK, INK_SECONDARY, _strip_axes

DEVICE = get_device()

# Smoke test:
#   SRP_SUBSAMPLE=2000 SRP_SEEDS=2 SRP_CAPS=3,6 SRP_PATIENCES=2,3 SRP_JOBS=2 \
#   OMP_NUM_THREADS=2 jupyter nbconvert --to notebook --execute 29_covertype_ceiling.ipynb ...
KEY       = os.environ.get("SRP_KEY", "CO")
SEEDS     = tuple(range(int(os.environ.get("SRP_SEEDS", "5"))))
SUBSAMPLE = int(os.environ.get("SRP_SUBSAMPLE", "0")) or None
REUSE     = os.environ.get("SRP_REUSE", "1") == "1"
TUNING_DIR = os.environ.get("SRP_TUNING_DIR", os.path.join(PROJECT_DIR, "results", "tuning"))
ARM = "conf_uniform"

# (cap, patience) pairs. The first MUST be the tuning protocol, it is the control.
_caps = [int(x) for x in os.environ.get("SRP_CAPS", "200,1500,1500").split(",")]
_pats = [int(x) for x in os.environ.get("SRP_PATIENCES", "20,20,50").split(",")]
assert len(_caps) == len(_pats), "SRP_CAPS and SRP_PATIENCES must have the same length"
BUDGETS = list(zip(_caps, _pats))
ARMS = [f"cap{c}_p{p}" for c, p in BUDGETS]
BASE = ARMS[0]
PROPOSAL = ARMS[-1]

THREADS_PER_JOB = 2
N_JOBS = int(os.environ.get("SRP_JOBS", "0")) or (
    5 if DEVICE.type == "cuda" else max(1, min(8, (os.cpu_count() or 2) // THREADS_PER_JOB)))

RUN_DIR = os.path.join(PROJECT_DIR, "runs"); os.makedirs(RUN_DIR, exist_ok=True)
STAMP = time.strftime("%Y%m%d_%H%M%S")
LOG_PATH = os.path.join(RUN_DIR, f"29_progress_{STAMP}_{os.getpid()}.log")
REPORT_DIR = os.path.join(PROJECT_DIR, "results",
                          "covertype_ceiling" + ("_SMOKE" if SUBSAMPLE else ""))
FIG_DIR = os.path.join(os.path.dirname(PROJECT_DIR), "figures")

# The number this notebook is testing, from results/tuning/CO/conf_uniform/summary.json.
PUBLISHED_MEAN, PUBLISHED_STD = 0.9686, 0.0010

def log(msg):
    print(msg, flush=True)
    with open(LOG_PATH, "a") as f: f.write(time.strftime("%H:%M:%S ") + msg + "\n")
def show(df, fmt=None):
    try: display(df.style.format(fmt or {}, na_rep="—"))
    except (AttributeError, ImportError): display(df.round(4))

apply_style()
gpu = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU only"
log(f"device: {DEVICE} ({gpu}) | key={KEY} | seeds={len(SEEDS)} | budgets={BUDGETS} | "
    f"{N_JOBS} workers | log {LOG_PATH}")
if SUBSAMPLE:
    log(f"SMOKE TEST: {SUBSAMPLE} rows per split -- numbers below are NOT real results.")
"""))

cells.append(md("## Module self-tests"))
cells.append(code(r"""
for module in ("embeddings.py", "model.py"):
    out = subprocess.run([sys.executable, module], cwd=PROJECT_DIR, capture_output=True, text=True,
                         env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
    text = out.stdout + out.stderr
    n_pass, n_fail = text.count("[PASS]"), text.count("[FAIL]")
    log(f"  {module:16s} exit {out.returncode}, {n_pass} PASS, {n_fail} FAIL")
    assert out.returncode == 0 and n_fail == 0 and n_pass > 0, text[-3000:]
log("self-tests passed")
"""))

cells.append(md("## Covertype's tuned configuration and data"))
cells.append(code(r"""
f = os.path.join(TUNING_DIR, KEY, ARM, "summary.json")
assert os.path.exists(f), (
    f"no tuned config at {f}. Set SRP_TUNING_DIR to the directory tune_all.py wrote.")
SUMMARY = json.load(open(f))
PARAMS = SUMMARY["best_params"]
log(f"tuned config ({SUMMARY.get('n_trials')} trials, reported "
    f"{SUMMARY['mean']:.4f} +/- {SUMMARY['std']:.4f}):")
for k, v in sorted(PARAMS.items()):
    log(f"    {k:18s} {v}")

d = benchmarks_rtdl.load_benchmark(KEY)
a = d.arrays()
if SUBSAMPLE:
    n = SUBSAMPLE
    a = {"Xtr": a["Xtr"][:n], "ytr": a["ytr"][:n],
         "Xva": a["Xva"][:n // 2], "yva": a["yva"][:n // 2],
         "Xte": a["Xte"][:n], "yte": a["yte"][:n]}
DATA, ARRAYS = d, a
log(d.summary())
"""))

cells.append(md(r"""
## Training

One job per (budget, seed). Each records not only the score but **the epoch its best
validation checkpoint occurred at**, which is the diagnostic that decides whether the
200-epoch cap was ever the binding constraint.
"""))
cells.append(code(r"""
def run_one(cfg_name, params, epochs, patience, seed, arrays, task, output_dim,
            arm, device_str, project_dir, threads):
    import sys, time
    if project_dir not in sys.path: sys.path.insert(0, project_dir)
    import numpy as np, torch
    from tuning import build_model
    from training import train_model, evaluate, to_tensors

    torch.set_num_threads(threads)
    data = to_tensors(arrays, device_str)
    torch.manual_seed(seed); np.random.seed(seed)
    model = build_model(arm, params, data["Xtr"].shape[1], seed, task, output_dim)
    t0 = time.time()
    model, hist = train_model(model, data, seed=seed, epochs=epochs, patience=patience,
                              lr=params["lr"], weight_decay=params["weight_decay"])
    secs = time.time() - t0
    test = evaluate(model, data["Xte"], arrays["yte"], task)
    val = evaluate(model, data["Xva"], arrays["yva"], task)
    m = "rmse" if task == "regression" else "acc"
    return {"arm": cfg_name, "seed": seed, "epochs_cap": epochs, "patience": patience,
            "val": val[m], "test": test[m],
            "best_epoch": hist["best_epoch"] + 1, "epochs_run": hist["epochs_run"],
            "hit_cap": int(hist["epochs_run"] >= epochs),
            "n_params": model.num_parameters(), "minutes": secs / 60}

def report_path(cfg_name, seed):
    return os.path.join(REPORT_DIR, cfg_name, f"seed{seed}", "row.json")

jobs = [(f"cap{c}_p{p}", c, p, s) for (c, p) in BUDGETS for s in SEEDS]
ROWS, todo = [], []
for name, c, p, s in jobs:
    path = report_path(name, s)
    if REUSE and os.path.exists(path):
        ROWS.append({**json.load(open(path)), "cached": True})
    else:
        todo.append((name, c, p, s))
log(f"{len(jobs)} runs: {len(ROWS)} reused from disk, {len(todo)} to train "
    f"on {N_JOBS} workers ({DEVICE}) ...")

t0 = time.time()
for r in Parallel(n_jobs=N_JOBS, return_as="generator")(
        delayed(run_one)(name, PARAMS, c, p, s, ARRAYS, DATA.task, DATA.output_dim,
                         ARM, str(DEVICE), PROJECT_DIR, THREADS_PER_JOB)
        for name, c, p, s in todo):
    r["cached"] = False
    ROWS.append(r)
    dpath = os.path.join(REPORT_DIR, r["arm"], f"seed{r['seed']}")
    os.makedirs(dpath, exist_ok=True)
    json.dump({k: v for k, v in r.items() if k != "cached"},
              open(os.path.join(dpath, "row.json"), "w"), indent=1)
    flag = "  <-- HIT THE CAP, still improving" if r["hit_cap"] else ""
    log(f"  [{len(ROWS):2d}/{len(jobs)}] {r['arm']:14s} seed {r['seed']}  "
        f"test {r['test']:.4f}  best epoch {r['best_epoch']:4d}/{r['epochs_run']:4d}  "
        f"({r['minutes']:.1f} min){flag}")
R = pd.DataFrame(ROWS)
R.to_csv(os.path.join(RUN_DIR, f"29_results_{STAMP}_{os.getpid()}.csv"), index=False)
log(f"{len(todo)} run(s) trained in {(time.time()-t0)/60:.1f} min")
assert len(R) == len(jobs), f"expected {len(jobs)} rows, have {len(R)}"
"""))

cells.append(md("## Results"))
cells.append(code(r"""
T = R.groupby("arm").agg(test_mean=("test", "mean"), test_std=("test", "std"),
                         val_mean=("val", "mean"),
                         best_epoch=("best_epoch", "mean"),
                         max_best_epoch=("best_epoch", "max"),
                         epochs_run=("epochs_run", "mean"),
                         hit_cap=("hit_cap", "sum"),
                         minutes=("minutes", "mean")).reindex(ARMS)
show(T, {"test_mean": "{:.4f}", "test_std": "{:.4f}", "val_mean": "{:.4f}",
         "best_epoch": "{:.0f}", "epochs_run": "{:.0f}", "minutes": "{:.1f}"})

print(f"\nControl check -- does {BASE} reproduce the tuning run?")
got, exp = T.loc[BASE, "test_mean"], PUBLISHED_MEAN
within = abs(got - exp) <= 3 * PUBLISHED_STD
print(f"   {BASE}: {got:.4f}  vs reported {exp:.4f} +/- {PUBLISHED_STD:.4f}  "
      f"-> {'REPRODUCES' if within else 'DOES NOT REPRODUCE -- investigate before reading on'}")
"""))

cells.append(code(r"""
def compare(a, b, label):
    w = R[R.arm.isin([a, b])].pivot(index="seed", columns="arm", values="test")
    g = (w[a] - w[b]) / w[b].abs() * 100          # Covertype is accuracy: higher is better
    p = stats.ttest_rel(w[a], w[b]).pvalue if np.ptp(w[a] - w[b]) > 0 else np.nan
    verdict = ("A better" if p < 0.05 and g.mean() > 0 else
               "B better" if p < 0.05 and g.mean() < 0 else "no real difference")
    print(f"{label:<46} {g.mean():+6.3f}%  wins {int((g>0).sum())}/{len(g)}  "
          f"p={p:.4f}  -> {verdict}")
    return g, p, verdict

print("A vs B, paired over seeds:\n")
MAIN = compare(PROPOSAL, BASE, f"{PROPOSAL} vs {BASE} (MAIN)")
if len(ARMS) >= 3:
    EPOCHS_ONLY = compare(ARMS[1], BASE, f"{ARMS[1]} vs {BASE} (more epochs only)")
    PATIENCE_ONLY = compare(ARMS[2], ARMS[1], f"{ARMS[2]} vs {ARMS[1]} (more patience only)")
"""))

cells.append(code(r"""
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
NAVY, SKY, GREY = "#0C2D59", "#00A3E0", "#B8BFC8"

x = np.arange(len(ARMS))
m = [T.loc[a, "test_mean"] for a in ARMS]
e = [T.loc[a, "test_std"] for a in ARMS]
ax1.bar(x, m, yerr=e, width=0.55, color=[GREY] + [NAVY] * (len(ARMS) - 1),
        capsize=5, zorder=3)
ax1.axhline(PUBLISHED_MEAN, color="#C0392B", lw=1.6, ls="--", zorder=4,
            label=f"reported {PUBLISHED_MEAN:.4f}")
for i, v in enumerate(m):
    ax1.text(i, v + max(e) * 1.4, f"{v:.4f}", ha="center", fontsize=10.5, fontweight="bold")
ax1.set_xticks(x); ax1.set_xticklabels(ARMS, fontsize=10)
ax1.set_ylabel("Covertype test accuracy", fontsize=11)
ax1.set_ylim(min(m) - 4 * max(e), max(m) + 5 * max(e))
ax1.legend(frameon=False, fontsize=10)
_strip_axes(ax1)

be = [T.loc[a, "best_epoch"] for a in ARMS]
ax2.bar(x, be, width=0.55, color=[GREY] + [SKY] * (len(ARMS) - 1), zorder=3)
ax2.axhline(200, color="#C0392B", lw=1.6, ls="--", zorder=4,
            label="the tuning run's 200-epoch cap")
for i, v in enumerate(be):
    ax2.text(i, v + max(be) * 0.03, f"{v:.0f}", ha="center", fontsize=10.5, fontweight="bold")
ax2.set_xticks(x); ax2.set_xticklabels(ARMS, fontsize=10)
ax2.set_ylabel("epoch of the best checkpoint", fontsize=11)
ax2.legend(frameon=False, fontsize=10)
_strip_axes(ax2)

fig.suptitle("Left: does a longer budget change the score?   "
             "Right: was the 200-epoch cap ever binding?",
             fontsize=10.5, color=INK_SECONDARY, y=0.02)
fig.tight_layout()
if not SUBSAMPLE:
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"covertype_ceiling.{ext}"), dpi=200, bbox_inches="tight")
plt.show()
"""))

cells.append(code(r"""
sep = "=" * 92
print(sep); print("VERDICT -- is Covertype's 0.9686 limited by the training budget?"); print(sep)

g, p, verdict = MAIN
main_ok = (p < 0.05) and (g.mean() > 0)
best_mean = T["test_mean"].max(); best_arm = T["test_mean"].idxmax()

print(f"\nMAIN -- {PROPOSAL} vs {BASE}: {g.mean():+.3f}%  p={p:.4f}  -> {verdict}")
print(f"   best arm overall: {best_arm} at {best_mean:.4f} "
      f"(reported {PUBLISHED_MEAN:.4f})")

print("\nDIAGNOSTIC -- where did the best checkpoint actually land?")
for a in ARMS:
    be, mx, hc = T.loc[a, "best_epoch"], T.loc[a, "max_best_epoch"], int(T.loc[a, "hit_cap"])
    note = ("ABOVE the old 200 cap -- the published run was truncated"
            if be > 200 else "below the old 200 cap -- the cap was not binding")
    print(f"   {a:14s} mean best epoch {be:6.0f}, max {mx:5.0f}, hit its own cap {hc}/{len(SEEDS)}"
          f"   -> {note}")

still_climbing = int(R[R.arm != BASE]["hit_cap"].sum())
if still_climbing:
    print(f"\n   WARNING: {still_climbing} long run(s) reached their own cap without "
          f"early-stopping. Even this budget is not enough -- rerun with a larger SRP_CAPS.")

if len(ARMS) >= 3:
    ge, pe, _ = EPOCHS_ONLY
    gp, pp, _ = PATIENCE_ONLY
    print(f"\nWHICH LIMIT BOUND IT?")
    print(f"   more epochs alone:   {ge.mean():+.3f}%  p={pe:.4f}")
    print(f"   more patience alone: {gp.mean():+.3f}%  p={pp:.4f}")

print("\n" + "-" * 92)
if main_ok:
    print(f"-> RESTATE COVERTYPE AT THE LONGER BUDGET: {best_mean:.4f}, not {PUBLISHED_MEAN:.4f}.")
    print("   The published number was limited by the training budget, not the architecture.")
else:
    print("-> 0.9686 STANDS. A longer budget does not improve Covertype at this configuration,")
    print("   so the remaining headroom is in the SEARCH (its best trial was #120 of 120),")
    print("   not in training time.")
print(sep)
"""))

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v4", "29_covertype_ceiling.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print(f"wrote {out}  ({len(cells)} cells, {sum(c['cell_type']=='code' for c in cells)} code)")
