# figures_v2 — the deck's figures redrawn in the TabPFN-3.5 style

Nothing in here is wired into any `.tex` file yet. The decks still use `figures/`.

## What changed

Visual language copied from the TabPFN-3.5 paper's own figures, which are themselves
matplotlib. Their palette was sampled pixel-for-pixel out of their rendered PDFs
(`Related Work Research Papers/TabPFN 3.5 figures and content/figures/`), so the colours
here are literally theirs:

| | |
|---|---|
| navy `#101075` | the thing being proposed |
| rose `#B6698D` | the thing being compared against |
| yellow `#FFD400` | the outlier / the result |
| lavender `#9393C1` | not significant, or raw per-seed points |
| grey `#646464` `#747474` `#D1D1D1` | labels, rules, grid |

Other borrowings: frameless legend above the plot rather than inside it, a dotted
rather than solid grid, no top or right spine, a bold title with a small grey subtitle
under it, dashed separators between groups, and values written next to the mark instead
of in a table off to the side.

Their text face is **Saans**, which is proprietary. These use **Lato**, the closest
humanist sans installed on this machine.

## Files

| file | what it shows | where the numbers come from |
|---|---|---|
| `architecture_bee` | the BEE pipeline, top-to-bottom | `v4/weak_learners.default_ens()` |
| `final_model` | swept σ × seed-ensembling, 8 datasets | `v4_server/runs_28/28_results_*.csv` |
| `final_sigma` | per-dataset σ against one global σ | notebook 23 |
| `final_combiners` | trainable weights vs greedy selection | notebook 21 |
| `final_weighting_null` | four weighting schemes, all null | notebook 18, re-parsed from its own run log |
| `feature_frac_sweep` | does weighting help blind experts? | notebook 19, re-parsed from its own run log |
| `budget_comparison` | our search budget against RTDL / TabR / TabM | `v4_server/results_tuning/*/conf_uniform/summary.json` |

## Regenerating

```
python3 figv2/make_charts.py        # the six charts
python3 figv2/make_architecture.py  # the diagram
```

Both refuse to finish if a drawn number disagrees with its source: the charts run 40
value checks against the notebooks and CSVs, and the diagram checks all seven stated
constants against `default_ens()`.

Notebooks 18 and 19 never wrote a CSV, so `figv2/data.py` reads their 100 and 80 per-run
log lines back out of the stored notebook outputs. Those reproduce the printed verdicts
(+4.25% / +1.94% / +0.11% on California, +0.19% / +0.04% / −0.16% on Higgs) exactly.

## If you adopt these

The deck renders in Computer Modern Sans, because Metropolis under pdflatex cannot reach
Fira. These are Lato. To make them match, add to the preamble:

```latex
\usepackage[default]{lato}
```

`lato.sty` is already installed here (`/usr/share/texlive/texmf-dist/tex/latex/lato/`).
