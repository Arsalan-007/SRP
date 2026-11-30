"""
nbtools.py  —  SRP v4, notebooks 22-27

Shared notebook plumbing, so the six research-direction notebooks use one definition of the
datasets, size classes, splits, paired tests and decision-rule bookkeeping (the same
definitions notebooks 20-21 use inline). Nothing here trains a model.
"""

import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

SIZE = {"CA": "small", "AD": "small", "JA": "medium", "HI": "medium", "YE": "large", "CO": "large"}
SIZE_ORDER = ["small", "medium", "large"]
ALL_KEYS = ["CA", "AD", "JA", "HI", "YE", "CO"]

# Notebook 20 means over seeds 0-4 (fallback when its report files are not on this machine).
NB20_MEANS = {
    "meanpool":      {"CA": 0.4796, "AD": 0.8594, "JA": 0.7195, "HI": 0.7250, "YE": 8.8247, "CO": 0.9488},
    "homo_select":   {"CA": 0.4811, "AD": 0.8612, "JA": 0.7223, "HI": 0.7237, "YE": 8.7977, "CO": 0.8422},
    "hetero_select": {"CA": 0.4678, "AD": 0.8675, "JA": 0.7224, "HI": 0.7199, "YE": 8.8268, "CO": 0.8714},
}

FMT = {"gain %": "{:+.3f}%", "std %": "{:.3f}", "p": "{:.3f}"}


# ---------------------------------------------------------------------------
# Environment and logging
# ---------------------------------------------------------------------------
def env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def env_list(name: str, default: str) -> List[str]:
    return [s for s in os.environ.get(name, default).split(",") if s]


def make_logger(run_dir: str, tag: str):
    os.makedirs(run_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(run_dir, f"{tag}_progress_{stamp}.log")
    latest = os.path.join(run_dir, f"{tag}_progress.log")
    try:
        if os.path.islink(latest) or os.path.exists(latest):
            os.remove(latest)
        os.symlink(os.path.basename(path), latest)
    except OSError:
        pass

    def log(msg):
        print(msg, flush=True)
        with open(path, "a") as f:
            f.write(time.strftime("%H:%M:%S ") + str(msg) + "\n")
    log.path, log.stamp = path, stamp
    return log


def show(df, fmt=None, style=None):
    try:
        from IPython.display import display
        s = df.style.format(fmt or {}, na_rep="—")
        display(style(s) if style else s)
    except (AttributeError, ImportError, ValueError):
        print(df.round(4).to_string())


def color_verdict(s):
    return s.map(lambda v: {"A better": "background-color:#d8f5e3",
                            "B better": "background-color:#fbdada"}.get(v, ""), subset=["verdict"])


def default_jobs(device_type: str, threads_per_job: int = 2) -> int:
    n = env_int("SRP_JOBS", 0)
    if n:
        return n
    return 3 if device_type == "cuda" else max(1, min(8, (os.cpu_count() or 2) // threads_per_job))


def run_self_tests(modules: Sequence[str], project_dir: str, log):
    for module in modules:
        out = subprocess.run([sys.executable, module], cwd=project_dir, capture_output=True, text=True)
        text = out.stdout + out.stderr
        n_pass, n_fail = text.count("[PASS]"), text.count("[FAIL]")
        log(f"  {module:14s} exit {out.returncode}, {n_pass} PASS, {n_fail} FAIL")
        if not (out.returncode == 0 and n_fail == 0 and n_pass > 0):
            raise AssertionError(f"{module} self-test failed:\n{text[-4000:]}")
    log("self-tests passed")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data(keys: Sequence[str], subsample: Optional[int], log):
    import benchmarks
    import benchmarks_rtdl
    loader = {k: (benchmarks if k == "HI" else benchmarks_rtdl) for k in keys}
    DATA, ARRAYS = {}, {}
    for k in keys:
        d = loader[k].load_benchmark(k)
        a = d.arrays()
        if subsample:
            m = subsample
            a = {"Xtr": a["Xtr"][:m], "ytr": a["ytr"][:m], "Xva": a["Xva"][:m // 2], "yva": a["yva"][:m // 2],
                 "Xte": a["Xte"][:m], "yte": a["yte"][:m]}
        DATA[k], ARRAYS[k] = d, a
        log(f"[{SIZE.get(k, '?'):6s}] {d.summary()}")
    HIB = {k: loader[k].higher_is_better(k) for k in keys}
    METRIC = {k: ("rmse" if DATA[k].task == "regression" else "acc") for k in keys}
    return DATA, ARRAYS, HIB, METRIC


def split_val(a: Dict[str, np.ndarray], seed: int, frac: float = 0.5) -> Dict[str, np.ndarray]:
    """D_val -> D_es (returned as Xva/yva: early stopping, expert retirement, the online
    selector) and D_sel (Xsel/ysel: post-hoc selection / stacking). Deterministic per seed."""
    n = a["Xva"].shape[0]
    perm = np.random.RandomState(10_000 + seed).permutation(n)
    es, sel = np.sort(perm[:int(round(frac * n))]), np.sort(perm[int(round(frac * n)):])
    out = dict(a)
    out.update(Xva=a["Xva"][es], yva=a["yva"][es], Xsel=a["Xva"][sel], ysel=a["yva"][sel])
    return out


def subsample_train(a: Dict[str, np.ndarray], frac: float, seed: int) -> Dict[str, np.ndarray]:
    if frac >= 1.0:
        return a
    n = a["Xtr"].shape[0]
    idx = np.sort(np.random.RandomState(20_000 + seed).permutation(n)[:max(1, int(round(frac * n)))])
    out = dict(a)
    out.update(Xtr=a["Xtr"][idx], ytr=a["ytr"][idx])
    return out


# ---------------------------------------------------------------------------
# Paired comparisons and decision-rule bookkeeping
# ---------------------------------------------------------------------------
def wide(R: pd.DataFrame, key: str, arm_col: str = "arm", value: str = "score") -> pd.DataFrame:
    return R[R.key == key].pivot_table(index="seed", columns=arm_col, values=value, aggfunc="mean")


def compare(R: pd.DataFrame, a: str, b: str, keys: Sequence[str], hib: Dict[str, bool],
            labels: Optional[Dict[str, str]] = None, arm_col: str = "arm", value: str = "score"):
    """Sign-corrected relative gain of A over B (%), paired t-test per dataset over seeds, and a
    pooled Wilcoxon over all (dataset, seed) pairs. Positive always means A is better."""
    rows, pooled = [], []
    for k in keys:
        w = wide(R, k, arm_col, value)
        if a not in w or b not in w:
            continue
        w = w[[a, b]].dropna()
        if len(w) == 0:
            continue
        sign = 1.0 if hib[k] else -1.0
        A, B = w[a], w[b]
        d = sign * (A - B) / B.abs() * 100
        p = stats.ttest_rel(A, B).pvalue if len(d) > 1 and np.ptp(A - B) > 0 else np.nan
        pooled += list(d.values)
        rows.append({"dataset": (labels or {}).get(k, k), "key": k, "size": SIZE.get(k, "?"),
                     "gain %": d.mean(), "std %": d.std(), "A wins": f"{int((d > 0).sum())}/{len(d)}",
                     "p": p, "verdict": ("A better" if p < 0.05 and d.mean() > 0 else
                                         "B better" if p < 0.05 and d.mean() < 0 else "no real difference")})
    pooled = np.array(pooled)
    wp = stats.wilcoxon(pooled).pvalue if len(pooled) > 5 and np.any(pooled != 0) else np.nan
    t = pd.DataFrame(rows).set_index("dataset") if rows else pd.DataFrame(
        columns=["key", "size", "gain %", "std %", "A wins", "p", "verdict"])
    return t, pooled, wp


def mean_ranks(R: pd.DataFrame, arms: Sequence[str], keys: Sequence[str], hib: Dict[str, bool],
               arm_col: str = "arm", value: str = "score") -> pd.Series:
    """Rank the arms on each dataset by their mean score (1 = best), then average over datasets."""
    ranks = []
    for k in keys:
        m = R[(R.key == k) & (R[arm_col].isin(arms))].groupby(arm_col)[value].mean()
        if len(m) == len(arms):
            ranks.append(m.rank(ascending=not hib[k]))
    return pd.concat(ranks, axis=1).mean(1).sort_values() if ranks else pd.Series(dtype=float)


def score_table(R: pd.DataFrame, arms: Sequence[str], keys: Sequence[str], data, hib,
                arm_col: str = "arm", value: str = "score") -> pd.DataFrame:
    agg = R.groupby(["key", arm_col])[value].agg(["mean", "std"])
    return pd.DataFrame({
        f"{data[k].label} [{SIZE.get(k, '?')}] ({'acc↑' if hib[k] else 'RMSE↓'})":
            {a: (f"{agg.loc[(k, a), 'mean']:.4f} ± {agg.loc[(k, a), 'std']:.4f}"
                 if (k, a) in agg.index else "—") for a in arms}
        for k in keys})


def print_compare(title: str, t: pd.DataFrame, pooled: np.ndarray, wp: float):
    print(f"{title}.  Pooled Wilcoxon over {len(pooled)} pairs: p = {wp:.4f}, "
          f"mean gain {pooled.mean() if len(pooled) else float('nan'):+.3f}%")
    show(t.drop(columns=["key"], errors="ignore"), FMT, color_verdict)


def nb20_scores(project_dir: str, arm: str, keys: Sequence[str], seeds: Sequence[int]) -> pd.DataFrame:
    rows = []
    for k in keys:
        for s in seeds:
            p = os.path.join(project_dir, "results", "hetero_select", k, arm, f"seed{s}", "report.json")
            if os.path.exists(p):
                rows.append({"key": k, "seed": s, "score": json.load(open(p))["champion_value"]})
    return pd.DataFrame(rows, columns=["key", "seed", "score"])


def nb20_mean(project_dir: str, arm: str, key: str, seeds: Sequence[int]) -> float:
    df = nb20_scores(project_dir, arm, [key], seeds)
    return float(df.score.mean()) if len(df) else NB20_MEANS[arm][key]


def save_rows(report_dir: str, rows: List[Dict], data, metric, hib, source_ref: str, config: Dict,
              arm_col: str = "arm"):
    from results import save_report
    for r in rows:
        save_report(os.path.join(report_dir, r["key"], r[arm_col], f"seed{r['seed']}"),
                    dataset=r["key"], label=data[r["key"]].label, arm=r[arm_col], seed=r["seed"],
                    source="reproduced", source_ref=source_ref,
                    config={**config, **{k: v for k, v in r.items() if k in ("extra",)}},
                    n_parameters=r.get("n_params"), metrics={"test": {metric[r["key"]]: r["score"]}},
                    champion_metric=f"test_{metric[r['key']]}", champion_value=r["score"],
                    higher_is_better=hib[r["key"]], time_seconds=r.get("seconds"), checkpoint=None)
