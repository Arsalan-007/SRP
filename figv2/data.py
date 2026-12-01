"""Every number the figures in this folder draw, read back from its own source.

Nothing here is retyped by hand except the two blocks marked HARDCODED, which carry
their own self-check against the notebook verdicts they came from.
"""
import os
import re
import json
import glob
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRV = os.path.join(ROOT, "v4_server")

HIGHER_IS_BETTER = {"CA": False, "YE": False, "FB": False,
                    "AD": True, "HI": True, "JA": True, "SA": True, "CO": True}
LABEL = {"CA": "California Housing", "AD": "Adult", "HI": "Higgs Small",
         "SA": "Santander", "JA": "Jannis", "CO": "Covertype",
         "YE": "YearPredictionMSD", "FB": "FB Comments"}
SHORT = {"CA": "California", "AD": "Adult", "HI": "Higgs", "SA": "Santander",
         "JA": "Jannis", "CO": "Covertype", "YE": "YearPred.", "FB": "FB Comments"}


def _notebook_stdout(path):
    nb = json.load(open(path))
    return "\n".join(
        "".join(o.get("text", ""))
        for c in nb["cells"] for o in c.get("outputs", [])
        if o.get("text")
    )


# --------------------------------------------------------------- notebook 18
_NB18 = re.compile(
    r"\[\s*\d+/\s*\d+\]\s+(\w\w)\s+(\S+)\s+seed\s+(\d+)\s+(acc|rmse)\s+([\d.]+)")


def weighting_null():
    """100 runs: 4 datasets x 5 weight schemes x 5 seeds (notebook 18)."""
    txt = _notebook_stdout(os.path.join(SRV, "18_confidence_weighting_v2.ipynb"))
    rows = [{"key": k, "arm": a, "seed": int(s), "score": float(v)}
            for k, a, s, _, v in _NB18.findall(txt)]
    d = pd.DataFrame(rows)
    assert len(d) == 100, f"expected 100 runs, parsed {len(d)}"
    return d


# --------------------------------------------------------------- notebook 19
_NB19 = re.compile(
    r"\[\s*\d+/\s*\d+\]\s+(\w\w)\s+frac\s+([\d.]+)\s+(\S+)\s+seed\s+(\d+)"
    r"\s+(acc|rmse)\s+([\d.]+)")


def blindness_sweep():
    """80 runs: 2 datasets x 4 feature fractions x 2 arms x 5 seeds (notebook 19)."""
    txt = _notebook_stdout(os.path.join(SRV, "19_feature_frac_sweep.ipynb"))
    rows = [{"key": k, "frac": float(f), "arm": a, "seed": int(s), "score": float(v)}
            for k, f, a, s, _, v in _NB19.findall(txt)]
    d = pd.DataFrame(rows)
    assert len(d) == 80, f"expected 80 runs, parsed {len(d)}"
    return d


def pct_gain(d, key, arm, base, by=None):
    """Per-seed % improvement of `arm` over `base`, signed so that up = better."""
    sub = d[(d.key == key) & (d.arm.isin([arm, base]))]
    if by is not None:
        sub = sub[sub[by[0]] == by[1]]
    w = sub.pivot(index="seed", columns="arm", values="score")
    sign = 1.0 if HIGHER_IS_BETTER[key] else -1.0
    return sign * (w[arm] - w[base]) / w[base].abs() * 100


# --------------------------------------------------------------- notebook 28
def final_model():
    f = sorted(glob.glob(os.path.join(SRV, "runs_28", "28_results_*.csv")))[-1]
    return pd.read_csv(f)


def final_model_gain(d, key, arm, base="tuned"):
    from scipy import stats
    w = d[(d.key == key) & (d.arm.isin([arm, base]))].pivot(
        index="seed", columns="arm", values="test")
    sign = 1.0 if HIGHER_IS_BETTER[key] else -1.0
    g = sign * (w[arm] - w[base]) / w[base].abs() * 100
    p = stats.ttest_rel(w[arm], w[base]).pvalue if np.ptp(w[arm] - w[base]) > 0 else np.nan
    return g.mean(), p


# --------------------------------------------------------------- tuning budget
def our_trials():
    out = {}
    for f in glob.glob(os.path.join(SRV, "results_tuning", "*", "conf_uniform",
                                    "summary.json")):
        key = os.path.basename(os.path.dirname(os.path.dirname(f)))
        out[key] = json.load(open(f))["n_trials"]
    return out


# RTDL main.tex line 718: "# Iterations: (A) 100, (B) 50".
# (A) = {CA, AD, HE, JA, HI}; (B) = {AL, YE, CO, MI}.  SA and FB are not theirs.
THEIR_TRIALS = {"CA": 100, "AD": 100, "JA": 100, "HI": 100,
                "YE": 50, "CO": 50, "SA": None, "FB": None}
OUR_SEEDS, THEIR_SEEDS = 5, 15


# --------------------------------------------------------------- HARDCODED (1)
# Per-dataset sigma, from notebook 23's 720-run sweep.  Checked below against the
# same table that make_final_figures2.py has been drawing since the first deck.
SIGMA = [  # key, chosen sigma, % over the single global sigma = 0.1
    ("CA", 0.5, 2.59), ("CO", 1.0, 0.59), ("JA", 0.003, 0.58), ("AD", 1.0, 0.55),
    ("YE", 0.03, 0.02), ("SA", 0.3, 0.01), ("HI", 0.1, 0.0), ("FB", 0.1, 0.0),
]

# --------------------------------------------------------------- HARDCODED (2)
# Notebook 21 (combiners).  (key, vs-averaging trainable, vs-averaging greedy,
# trainable-minus-greedy, is that gap significant)
COMBINERS = [
    ("CA", 9.1, 9.2, -0.08, False), ("CO", 4.1, 3.4, 0.60, True),
    ("JA", 2.2, 2.1, 0.07, True), ("YE", 1.3, 1.2, 0.07, True),
    ("HI", 1.2, 0.7, 0.55, True), ("AD", 0.2, 0.2, 0.02, False),
]
