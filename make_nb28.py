"""Generate 28_final_model.ipynb — the experiment that decides the project's final model.

Run:  python3 make_nb28.py     (writes 28_final_model.ipynb next to this file)
"""
import json, os

def _lines(src):
    """nbformat joins `source` with "" -- each line must keep its own trailing newline."""
    return [l + "\n" for l in src.strip("\n").split("\n")]

def md(src):   return {"cell_type": "markdown", "metadata": {}, "source": _lines(src)}
def code(src): return {"cell_type": "code", "metadata": {}, "execution_count": None,
                       "outputs": [], "source": _lines(src)}

cells = []

# ----------------------------------------------------------------- 0
cells.append(md(r"""
# 28 — The final model: do our separate improvements stack?

Every result so far comes from a different experiment under different conditions. This
notebook puts the two that survived scrutiny onto **one** model, on **all eight** benchmarks,
and measures whether their gains add up.

**The two ingredients**

1. **The per-dataset tuned configuration** (`tune_all.py`): width, depth, $K$, `feature_frac`,
   dropout, lr, weight decay, weight sharing and the embedding, searched jointly with
   40–120 Optuna trials per dataset. This is our current best model.
2. **The swept $\sigma$** (notebook 23): a controlled sweep of seven PLR scales at a *fixed*
   architecture, 10 seeds, 720 runs, which found that PLR beats no embedding on 7 of 8
   benchmarks once $\sigma$ is chosen per dataset.

These two disagree. The tuning search chose `embedding_mode="none"` on Higgs, Jannis and
YearPrediction and `"linear"` on California and Facebook Comments — five of eight datasets
where the controlled sweep says a periodic embedding helps significantly. The likely reason
is **statistical power**: the joint search varies nine other hyperparameters at once with a
few dozen trials, which cannot resolve a $+0.8\%$ embedding effect, while the sweep held
everything else fixed and used ten seeds.

**The third ingredient, for free:** seed-ensembling. Notebook 22 found that averaging three
independently-seeded mean-pool models is a strong baseline that several more complicated
arms failed to beat. It costs nothing but compute and no method should be adopted without
clearing it.

## The design

A $2\times2$ factorial, so the **interaction** is measurable rather than assumed:

| arm | embedding | models averaged |
|---|---|---|
| `tuned` | whatever the search chose | 1 |
| `tuned_sigma` | periodic at notebook 23's $\sigma$ | 1 |
| `tuned_x3` | whatever the search chose | 3 |
| `tuned_sigma_x3` | periodic at notebook 23's $\sigma$ | 3 |

`tuned` reproduces the existing tuning result and is the reproduction check. Everything else
about the configuration — `num_learners`, `hidden_dim`, `depth`, `feature_frac`, `dropout`,
`lr`, `weight_decay`, `shared`, `head_hidden`, `head_depth` — is held at the tuned values, so
the only things that move are the two under test.

## Pre-registered decision rules

Written before any result is seen; the verdict cell applies them mechanically.

* **MAIN — adopt the final model.** `tuned_sigma_x3` beats `tuned` on **at least 5 of 8**
  datasets with **no significant loss**, and pooled Wilcoxon $p<0.05$.
* **SIGMA — is the swept $\sigma$ better than the searched one?** `tuned_sigma` vs `tuned`:
  at least 3 wins, no significant loss.
* **STACKING — do the two gains add?** Let $g_\sigma$, $g_{x3}$ and $g_{\text{both}}$ be the
  pooled mean gains over `tuned`. The interaction is
  $\delta = g_{\text{both}} - (g_\sigma + g_{x3})$. We call the improvements **additive** if a
  paired test of $\delta$ against zero gives $p \ge 0.05$, **sub-additive** if $\delta<0$
  significantly, **super-additive** if $\delta>0$ significantly.

A dataset counts as a win or loss only at $p<0.05$ on a paired $t$-test over the seeds.
"""))

# ----------------------------------------------------------------- 1 config
cells.append(code(r"""
import os, sys, time, json, glob, subprocess, warnings
warnings.filterwarnings("ignore")
PROJECT_DIR = os.getcwd(); sys.path.insert(0, PROJECT_DIR)
os.environ["PYTHONPATH"] = PROJECT_DIR + os.pathsep + os.environ.get("PYTHONPATH", "")

import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from scipy import stats
from joblib import Parallel, delayed

import benchmarks, benchmarks_rtdl
from training import get_device
from results import save_report
from plotting import apply_style, INK, INK_SECONDARY, _strip_axes

DEVICE = get_device()

# Smoke test (pipeline only, numbers meaningless):
#   SRP_SUBSAMPLE=1500 SRP_SEEDS=2 SRP_EPOCHS=3 SRP_PATIENCE=2 SRP_KEYS=CA SRP_N_ENS=2 \
#   OMP_NUM_THREADS=2 jupyter nbconvert --to notebook --execute 28_final_model.ipynb ...
KEYS      = os.environ.get("SRP_KEYS", "CA,AD,HI,JA,YE,FB,SA,CO").split(",")
SEEDS     = tuple(range(int(os.environ.get("SRP_SEEDS", "5"))))
N_ENS     = int(os.environ.get("SRP_N_ENS", "3"))      # models in the seed-ensemble arms
EPOCHS    = int(os.environ.get("SRP_EPOCHS", "200"))   # tune_all.py's protocol, so `tuned` reproduces
PATIENCE  = int(os.environ.get("SRP_PATIENCE", "20"))
SUBSAMPLE = int(os.environ.get("SRP_SUBSAMPLE", "0")) or None
REUSE     = os.environ.get("SRP_REUSE", "1") == "1"
TUNING_DIR = os.environ.get("SRP_TUNING_DIR", os.path.join(PROJECT_DIR, "results", "tuning"))

ARM = "conf_uniform"        # the arm tune_all.py tuned; predict-then-average, ensemble loss

# sigma chosen on VALIDATION by notebook 23's sweep (grid 0.003 ... 1.0, 10 seeds, 720 runs).
# Source: v4_server/runs_23/23_results_20261130_003900_1134862.csv
SWEPT_SIGMA = {"CA": 0.5, "AD": 1.0, "HI": 0.1, "JA": 0.003,
               "YE": 0.03, "FB": 0.1, "SA": 0.3, "CO": 1.0}

LOADER = {"CA": benchmarks_rtdl, "AD": benchmarks_rtdl, "JA": benchmarks_rtdl,
          "YE": benchmarks_rtdl, "CO": benchmarks_rtdl, "HI": benchmarks,
          "SA": benchmarks, "FB": benchmarks}
SIZE = {"CA": "small", "AD": "small", "JA": "medium", "HI": "medium",
        "YE": "large", "CO": "large", "SA": "medium", "FB": "medium"}
SIZE_ORDER = ["small", "medium", "large"]

ARMS = ["tuned", "tuned_sigma", "tuned_x3", "tuned_sigma_x3"]
BASE = "tuned"
PROPOSAL = "tuned_sigma_x3"

THREADS_PER_JOB = 2
N_JOBS = int(os.environ.get("SRP_JOBS", "0")) or (
    3 if DEVICE.type == "cuda" else max(1, min(8, (os.cpu_count() or 2) // THREADS_PER_JOB)))

RUN_DIR = os.path.join(PROJECT_DIR, "runs"); os.makedirs(RUN_DIR, exist_ok=True)
STAMP = time.strftime("%Y%m%d_%H%M%S")
LOG_PATH = os.path.join(RUN_DIR, f"28_progress_{STAMP}_{os.getpid()}.log")
# _SMOKE suffix: a smoke run must never poison the cache a real run reads back.
REPORT_DIR = os.path.join(PROJECT_DIR, "results", "final_model" + ("_SMOKE" if SUBSAMPLE else ""))
FIG_DIR = os.path.join(os.path.dirname(PROJECT_DIR), "figures")

def log(msg):
    print(msg, flush=True)
    with open(LOG_PATH, "a") as f: f.write(time.strftime("%H:%M:%S ") + msg + "\n")
def show(df, fmt=None, style=None):
    try:
        s = df.style.format(fmt or {}, na_rep="—"); display(style(s) if style else s)
    except (AttributeError, ImportError):
        display(df.round(4))

apply_style()
gpu = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU only"
log(f"device: {DEVICE} ({gpu}) | keys={KEYS} | seeds={len(SEEDS)} | n_ens={N_ENS} | "
    f"epochs<={EPOCHS} patience={PATIENCE} | {N_JOBS} workers | log {LOG_PATH}")
if SUBSAMPLE:
    log(f"SMOKE TEST: {SUBSAMPLE} rows per split -- numbers below are NOT real results.")
"""))

# ----------------------------------------------------------------- 2 self-test
cells.append(md("## Module self-tests\n\nThe run stops here if anything the notebook depends on is broken."))
cells.append(code(r"""
for module in ("embeddings.py", "model.py", "weak_learners.py"):
    out = subprocess.run([sys.executable, module], cwd=PROJECT_DIR, capture_output=True, text=True,
                         env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
    text = out.stdout + out.stderr
    n_pass, n_fail = text.count("[PASS]"), text.count("[FAIL]")
    log(f"  {module:18s} exit {out.returncode}, {n_pass} PASS, {n_fail} FAIL")
    assert out.returncode == 0 and n_fail == 0 and n_pass > 0, text[-3000:]
log("self-tests passed")
"""))

# ----------------------------------------------------------------- 3 configs
cells.append(md(r"""
## The tuned configurations

Loaded from `tune_all.py`'s own `summary.json` files, so this notebook cannot drift from the
run that produced them. The `_sigma` arms take that configuration and change **only** the
embedding: `embedding_mode="periodic"` at notebook 23's validation-selected $\sigma$, keeping
`d_embedding` and `n_frequencies` at the project defaults where the tuned config has none.
"""))
cells.append(code(r"""
def load_tuned(key):
    f = os.path.join(TUNING_DIR, key, ARM, "summary.json")
    assert os.path.exists(f), (
        f"no tuned config for {key} at {f}. Set SRP_TUNING_DIR to the directory "
        f"tune_all.py wrote (it holds <KEY>/{ARM}/summary.json).")
    return json.load(open(f))["best_params"]

def with_swept_sigma(params, key):
    # same configuration, periodic embedding at notebook 23's sigma
    p = dict(params)
    p["embedding_mode"] = "periodic"
    p["sigma"] = SWEPT_SIGMA[key]
    p.setdefault("d_embedding", 8)        # project default when the search chose no embedding
    p.setdefault("n_frequencies", 16)
    return p

TUNED, TUNED_SIGMA = {}, {}
rows = []
for k in KEYS:
    TUNED[k] = load_tuned(k)
    TUNED_SIGMA[k] = with_swept_sigma(TUNED[k], k)
    rows.append({"dataset": k, "searched embedding": TUNED[k].get("embedding_mode", "?"),
                 "searched sigma": TUNED[k].get("sigma", np.nan),
                 "swept sigma": SWEPT_SIGMA[k], "K": TUNED[k]["num_learners"],
                 "hidden": TUNED[k]["hidden_dim"], "depth": TUNED[k]["depth"],
                 "shared": TUNED[k].get("shared", False)})
CFG = pd.DataFrame(rows).set_index("dataset")
show(CFG, {"searched sigma": "{:.4f}", "swept sigma": "{:.3f}"})
log(f"loaded {len(TUNED)} tuned configurations from {TUNING_DIR}")
"""))

# ----------------------------------------------------------------- 4 data
cells.append(md("## Data\n\nIdentical loaders, splits and preprocessing to every other notebook in the project."))
cells.append(code(r"""
DATA, ARRAYS = {}, {}
for k in KEYS:
    d = LOADER[k].load_benchmark(k)
    a = d.arrays()
    if SUBSAMPLE:                      # same slicing convention as notebooks 19-23
        n = SUBSAMPLE
        a = {"Xtr": a["Xtr"][:n], "ytr": a["ytr"][:n],
             "Xva": a["Xva"][:n // 2], "yva": a["yva"][:n // 2],
             "Xte": a["Xte"][:n], "yte": a["yte"][:n]}
    DATA[k], ARRAYS[k] = d, a
    log(d.summary())
HIB = {k: LOADER[k].higher_is_better(k) for k in KEYS}
METRIC = {k: ("rmse" if DATA[k].task == "regression" else "acc") for k in KEYS}
"""))

# ----------------------------------------------------------------- 5 run
cells.append(md(r"""
## Training

One job trains **one model**; the ensemble arms are formed afterwards by averaging the stored
predictions, so `tuned_x3` costs nothing beyond the three single models it reuses. Regression
averages raw predictions, classification averages probabilities.

Every model is cached under `results/final_model/<key>/<config>/seed<n>/`, so the analysis
cells below can be re-run, and an interrupted run resumes where it stopped.
"""))
cells.append(code(r"""
def run_one(key, cfg_name, params, seed, arrays, task, output_dim, epochs, patience,
            arm, device_str, project_dir, threads):
    # train one model and return its val/test OUTPUTS, not just its score
    import sys, time
    if project_dir not in sys.path: sys.path.insert(0, project_dir)
    import numpy as np, torch
    from tuning import build_model
    from training import train_model, to_tensors

    torch.set_num_threads(threads)
    data = to_tensors(arrays, device_str)
    torch.manual_seed(seed); np.random.seed(seed)
    model = build_model(arm, params, data["Xtr"].shape[1], seed, task, output_dim)
    t0 = time.time()
    model, hist = train_model(model, data, seed=seed, epochs=epochs, patience=patience,
                              lr=params["lr"], weight_decay=params["weight_decay"])
    secs = time.time() - t0

    @torch.no_grad()
    def out(X):
        model.eval()
        chunks = [model(X[i:i + 4096])["pred"].float().cpu() for i in range(0, len(X), 4096)]
        z = torch.cat(chunks)
        if task == "regression":   return z.numpy()
        if task == "binary":       return torch.sigmoid(z).numpy()
        return torch.softmax(z, dim=-1).numpy()

    return {"key": key, "cfg": cfg_name, "seed": seed,
            "val_out": out(data["Xva"]), "test_out": out(data["Xte"]),
            "n_params": model.num_parameters(), "best_epoch": hist["best_epoch"] + 1,
            "epochs_run": hist["epochs_run"], "seconds": secs}

def out_path(key, cfg_name, seed):
    return os.path.join(REPORT_DIR, key, cfg_name, f"seed{seed}", "out.npz")

# One model per (dataset, config, seed). N_ENS * len(SEEDS) seeds per config, because the
# x3 arms need N_ENS distinct models for EACH reported seed.
MODEL_SEEDS = sorted({s * 100 + j for s in SEEDS for j in range(N_ENS)})
jobs = [(k, c, sd) for k in KEYS for c in ("tuned", "tuned_sigma") for sd in MODEL_SEEDS]
jobs.sort(key=lambda j: -SIZE_ORDER.index(SIZE[j[0]]))      # largest datasets first

OUT, todo = {}, []
for k, c, sd in jobs:
    p = out_path(k, c, sd)
    if REUSE and os.path.exists(p):
        z = np.load(p); OUT[(k, c, sd)] = {"val_out": z["val"], "test_out": z["test"],
                                           "n_params": int(z["n_params"]), "cached": True}
    else:
        todo.append((k, c, sd))
log(f"{len(jobs)} models: {len(OUT)} reused from disk, {len(todo)} to train "
    f"on {N_JOBS} workers ({DEVICE}) ...")

t0 = time.time()
PARAMS = {"tuned": TUNED, "tuned_sigma": TUNED_SIGMA}
for r in Parallel(n_jobs=N_JOBS, return_as="generator")(
        delayed(run_one)(k, c, PARAMS[c][k], sd, ARRAYS[k], DATA[k].task, DATA[k].output_dim,
                         EPOCHS, PATIENCE, ARM, str(DEVICE), PROJECT_DIR, THREADS_PER_JOB)
        for k, c, sd in todo):
    key, c, sd = r["key"], r["cfg"], r["seed"]
    OUT[(key, c, sd)] = {"val_out": r["val_out"], "test_out": r["test_out"],
                         "n_params": r["n_params"], "cached": False}
    d = os.path.join(REPORT_DIR, key, c, f"seed{sd}"); os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, "out.npz"), val=r["val_out"], test=r["test_out"],
                        n_params=r["n_params"])
    log(f"  [{len(OUT):3d}/{len(jobs)}] {key} {c:12s} seed {sd:4d}  "
        f"best epoch {r['best_epoch']:3d}/{r['epochs_run']:3d}  ({r['seconds']/60:.1f} min)  "
        f"elapsed {(time.time()-t0)/60:.1f} min")
log(f"{len(todo)} model(s) trained in {(time.time()-t0)/60:.1f} min")
assert len(OUT) == len(jobs), f"expected {len(jobs)} models, have {len(OUT)}"
"""))

# ----------------------------------------------------------------- 6 assemble
cells.append(md(r"""
## Forming the four arms

`tuned` and `tuned_sigma` use the first model of each reported seed. `tuned_x3` and
`tuned_sigma_x3` average the `N_ENS` models belonging to that seed. Scoring is the project's
standard: accuracy for classification, and RMSE **multiplied by `y_std`** so regression
numbers are in the target's original units.
"""))
cells.append(code(r"""
def score(out, y, task, y_std):
    if task == "regression":
        return float(np.sqrt(np.mean((np.asarray(out).ravel() - y) ** 2)) * y_std)
    if task == "binary":
        return float(((np.asarray(out).ravel() > 0.5).astype(int) == y).mean())
    return float((np.asarray(out).argmax(1) == y).mean())

rows = []
for k in KEYS:
    task, y_std = DATA[k].task, DATA[k].y_std
    for s in SEEDS:
        members = [s * 100 + j for j in range(N_ENS)]
        for c in ("tuned", "tuned_sigma"):
            single = OUT[(k, c, members[0])]
            ens = [OUT[(k, c, m)] for m in members]
            avg = lambda p: np.mean([e[p] for e in ens], axis=0)
            rows.append({"key": k, "arm": c, "seed": s,
                         "val": score(single["val_out"], ARRAYS[k]["yva"], task, y_std),
                         "test": score(single["test_out"], ARRAYS[k]["yte"], task, y_std),
                         "n_params": single["n_params"]})
            rows.append({"key": k, "arm": f"{c}_x{N_ENS}", "seed": s,
                         "val": score(avg("val_out"), ARRAYS[k]["yva"], task, y_std),
                         "test": score(avg("test_out"), ARRAYS[k]["yte"], task, y_std),
                         "n_params": single["n_params"] * N_ENS})
R = pd.DataFrame(rows).replace({"arm": {f"tuned_x{N_ENS}": "tuned_x3",
                                        f"tuned_sigma_x{N_ENS}": "tuned_sigma_x3"}})
R.to_csv(os.path.join(RUN_DIR, f"28_results_{STAMP}_{os.getpid()}.csv"), index=False)
log(f"{len(R)} arm-scores from {len(OUT)} trained models")

T = R.pivot_table(index="arm", columns="key", values="test", aggfunc="mean").reindex(ARMS)
print("Mean test score by arm")
show(T[[k for k in KEYS]], {k: "{:.4f}" for k in KEYS})
"""))

# ----------------------------------------------------------------- 7 comparisons
cells.append(md("## Comparisons\n\nPaired $t$-test per dataset over the seeds; pooled Wilcoxon over every dataset-seed pair."))
cells.append(code(r"""
def compare(a, b, label):
    rows, pooled = [], []
    for k in KEYS:
        sign = 1.0 if HIB[k] else -1.0
        w = R[(R.key == k) & (R.arm.isin([a, b]))].pivot(index="seed", columns="arm", values="test")
        A, B = w[a], w[b]
        d = sign * (A - B) / B.abs() * 100
        p = stats.ttest_rel(A, B).pvalue if np.ptp(A - B) > 0 else np.nan
        pooled += list(d.values)
        rows.append({"dataset": DATA[k].label, "size": SIZE[k], "gain %": d.mean(),
                     "A wins": f"{int((d > 0).sum())}/{len(d)}", "p": p,
                     "verdict": ("A better" if p < 0.05 and d.mean() > 0 else
                                 "B better" if p < 0.05 and d.mean() < 0 else
                                 "no real difference")})
    T = pd.DataFrame(rows).set_index("dataset")
    pooled = np.array(pooled)
    wp = stats.wilcoxon(pooled).pvalue if np.ptp(pooled) > 0 else np.nan
    print(f"\n### {label}")
    show(T, {"gain %": "{:+.3f}%", "p": "{:.4f}"},
         style=lambda s: s.map(lambda v: {"A better": "background-color:#d8f5e3",
                                          "B better": "background-color:#fbdada"}.get(v, ""),
                               subset=["verdict"]))
    print(f"   pooled {len(pooled)} pairs: mean {pooled.mean():+.3f}%, "
          f"median {np.median(pooled):+.3f}%, Wilcoxon p = {wp:.5f}")
    return T, pooled, wp

SIG  = compare("tuned_sigma",    BASE, "A: swept sigma          vs  B: tuned (searched) embedding")
ENS  = compare("tuned_x3",       BASE, f"A: {N_ENS}-model seed ensemble  vs  B: single tuned model")
BOTH = compare(PROPOSAL,         BASE, "A: BOTH (proposed final model)  vs  B: tuned")
"""))

# ----------------------------------------------------------------- 8 stacking
cells.append(md(r"""
## Do the two improvements stack?

Per dataset and seed, the interaction is
$\delta = g_{\text{both}} - (g_\sigma + g_{x3})$, with every $g$ a percentage gain over
`tuned` on the same seed. $\delta \approx 0$ means the improvements are additive;
$\delta < 0$ means they overlap — the second buys less once the first is in place.
"""))
cells.append(code(r"""
d_sig, d_ens, d_both = SIG[1], ENS[1], BOTH[1]
delta = d_both - (d_sig + d_ens)
p_int = stats.ttest_1samp(delta, 0.0).pvalue

STACK = pd.DataFrame({
    "sigma alone":        [d_sig.mean()],
    f"x{N_ENS} alone":    [d_ens.mean()],
    "sum, if additive":   [d_sig.mean() + d_ens.mean()],
    "both, observed":     [d_both.mean()],
    "interaction":        [delta.mean()],
    "p (interaction)":    [p_int],
}, index=["pooled mean %"])
show(STACK, {c: "{:+.3f}%" for c in STACK.columns if c != "p (interaction)"} |
            {"p (interaction)": "{:.4f}"})

verdict_stack = ("ADDITIVE" if p_int >= 0.05 else
                 "SUB-ADDITIVE (they overlap)" if delta.mean() < 0 else
                 "SUPER-ADDITIVE")
print(f"\n-> the two improvements are {verdict_stack}  "
      f"(interaction {delta.mean():+.3f}%, p = {p_int:.4f})")
"""))

# ----------------------------------------------------------------- 9 figure
cells.append(code(r"""
# One panel per dataset is unreadable at eight datasets; a single gain chart is not.
order = sorted(KEYS, key=lambda k: -BOTH[0].loc[DATA[k].label, "gain %"])
labels = [DATA[k].label for k in order]
g_sig = [SIG[0].loc[l, "gain %"] for l in labels]
g_ens = [ENS[0].loc[l, "gain %"] for l in labels]
g_both = [BOTH[0].loc[l, "gain %"] for l in labels]
sig_both = [BOTH[0].loc[l, "verdict"] == "A better" for l in labels]

fig, ax = plt.subplots(figsize=(9.5, 5.2))
y = np.arange(len(labels)); h = 0.26
ax.barh(y + h, g_sig,  height=h, color="#AAB2BD", label="swept $\\sigma$ only", zorder=3)
ax.barh(y,     g_ens,  height=h, color="#00A3E0", label=f"{N_ENS}-model ensemble only", zorder=3)
ax.barh(y - h, g_both, height=h, color="#0C2D59", label="both (proposed)", zorder=3)
for i, (g, s) in enumerate(zip(g_both, sig_both)):
    ax.text(g + (0.04 if g >= 0 else -0.04), i - h, f"{g:+.2f}%" + ("*" if s else ""),
            va="center", ha="left" if g >= 0 else "right", fontsize=10,
            fontweight="bold" if s else "normal", color="#0C2D59")
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=11)
ax.axvline(0, color=INK, lw=1.4, zorder=4)
ax.set_xlabel("improvement over the tuned model (%)", fontsize=11.5, labelpad=8)
ax.grid(axis="x", color="#EDEFF2", lw=0.9, zorder=0); ax.set_axisbelow(True)
ax.tick_params(length=0); ax.spines["left"].set_visible(False)
ax.legend(frameon=False, fontsize=10.5, loc="lower right")
_strip_axes(ax)
fig.suptitle("* = significant at p < 0.05 over %d seeds" % len(SEEDS),
             fontsize=10, color=INK_SECONDARY, y=0.02)
fig.tight_layout()
if not SUBSAMPLE:
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"final_model.{ext}"), dpi=200, bbox_inches="tight")
plt.show()
"""))

# ----------------------------------------------------------------- 10 verdict
cells.append(code(r"""
sep = "=" * 96
print(sep); print("VERDICT -- is `tuned + swept sigma + seed ensemble` our final model?"); print(sep)

MAIN, MAIN_POOLED, MAIN_WP = BOTH
wins   = MAIN[MAIN.verdict == "A better"]
losses = MAIN[MAIN.verdict == "B better"]
need   = min(5, len(MAIN))
main_ok = (len(wins) >= need) and (len(losses) == 0) and (MAIN_WP < 0.05)

print(f"\nMAIN -- {PROPOSAL} vs {BASE}:")
for ds, r in MAIN.iterrows():
    print(f"   [{r['size']:6s}] {ds:20s} {r['gain %']:+7.3f}%  wins {r['A wins']}  "
          f"p={r.p:.4f}  -> {r.verdict}")
print(f"   pooled: mean {MAIN_POOLED.mean():+.3f}%, Wilcoxon p = {MAIN_WP:.5f} | "
      f"wins {len(wins)}/{len(MAIN)} (need {need}), losses {len(losses)} (need 0)")
print(f"   -> {'ADOPT AS THE FINAL MODEL' if main_ok else 'NOT ADOPTED under the pre-registered rule'}")

SW, _, SWP = SIG
s_wins, s_loss = (SW.verdict == "A better").sum(), (SW.verdict == "B better").sum()
sigma_ok = s_wins >= 3 and s_loss == 0
print(f"\nSIGMA -- swept sigma vs the one the search chose: "
      f"{s_wins} wins, {s_loss} losses, pooled p = {SWP:.5f}")
print(f"   -> {'THE SWEEP BEATS THE SEARCH' if sigma_ok else 'no clear advantage over the searched embedding'}")

print(f"\nSTACKING -- interaction {delta.mean():+.3f}% (p = {p_int:.4f}) -> {verdict_stack}")

print("\n" + "-" * 96)
if main_ok and sigma_ok:
    print("-> FINAL MODEL CONFIRMED: tuned configuration + per-dataset swept sigma +")
    print(f"   {N_ENS}-model seed ensemble. Quote this configuration and these numbers.")
elif main_ok:
    print("-> ADOPT, BUT THE SIGMA SWEEP IS NOT THE REASON: the ensemble carries the gain.")
    print("   Report the ensemble as the change and leave the embedding as the search chose it.")
elif sigma_ok:
    print("-> SIGMA HELPS BUT THE COMBINATION DOES NOT CLEAR THE BAR. Adopt the swept sigma")
    print("   on its own and keep the single tuned model.")
else:
    print("-> KEEP THE TUNED MODEL AS IT STANDS. Neither change earns its place on these eight")
    print("   benchmarks; the tuning search had already found what there was to find.")
print(sep)
"""))

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}

# lives in v4/ with the other server notebooks: it uses os.getcwd() as PROJECT_DIR
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v4", "28_final_model.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print(f"wrote {out}  ({len(cells)} cells, {sum(c['cell_type']=='code' for c in cells)} code)")
