# SRP — MLP Trees: Bagged Expert Ensembles for Tabular Data

A neural architecture for tabular data: K small "weak learner" MLPs, each shown a random
subset of the columns, combined into one prediction — a differentiable analogue of
gradient-boosted trees, built in PyTorch. The project's research question is **how those
experts should be combined**, which is the part the literature usually fixes in advance.

The original design (v1–v3) combined the experts with a causal transformer block; v4
tested that fairly at matched size and found it does not earn its place, and the project
moved to combination rules that add no parameters at all.

## Start here

| You want | Read |
|---|---|
| The project's full logic and every experiment | **[v4/README.md](v4/README.md)** — the project guide |
| To understand or deliver the final presentation | **[PRESENTATION_GUIDE.md](PRESENTATION_GUIDE.md)** |
| The final presentation itself | `alternate2_final_presentation.pdf` (source: `.tex`) |
| The deck's figures, and how they are generated | [figures_v2/](figures_v2/), [figv2/](figv2/) |
| The poster | `poster_final.pdf` |
| What is still open / not yet done | **[TODO.md](TODO.md)** |
| The original design rationale | [q-dev-chat-2026-05-10.md](q-dev-chat-2026-05-10.md) |

**Headline result:** per-dataset tuning plus 3-seed ensembling beats our own
same-budget XGBoost on 5 of 8 benchmarks and the best published neural network on 6 of 8
(from 2 of 8 on both before ensembling). The project's most reliable finding is that
**choosing** a subset of experts on held-out data beats **averaging** all of them on
6 of 6 datasets and 30 of 30 runs — while four ways of learning the combination *during*
training all returned nothing.

## Layout

- **Root (`srp_model.py`, `srp_model_v2.py`, `weak_learners.py`, `diversity.py`,
  `weight_schemes.py`, `preprocessing.py`, `train.py`, `train_v2.py`, `rate.py`)** —
  the original SRP model, training loop, and diversity-regularization experiments.
  `SRP_Colab*.ipynb` are the corresponding exploratory notebooks.

- **`tabjoint_vishal_averaged_experiments/`** — an earlier experiment line (CKA
  similarity analysis, grid search, joint-training variants) that fed into later
  design decisions.

- **`v4/`** — the current, most rigorous iteration, and where all the real work is.
  Every idea is built as an isolated, switchable piece and measured against a baseline
  before being trusted. Numbered notebooks `01`–`29` are the experiments, each with its
  findings computed from the run rather than hand-typed; `v4_server/` holds the same
  notebooks with their full GPU/server run outputs. **Read `v4/README.md` first** — it
  logs every experiment in order, with its parameters and its verdict.

- **`figv2/` and `figures_v2/`** — the presentation's figures and the scripts that build
  them. Each script self-checks its numbers against the notebooks and CSVs they came from
  and fails rather than draw a number it cannot reproduce.

## Data

Dataset arrays (`v4/data/**/*.npy`, `*.npz`, `*.tar`) are **not** tracked in git —
they're large (the raw archive alone is ~3.2GB) and easy to regenerate/refetch.
Only small metadata (`info.json`, `published_gorishniy2022.json`,
`archive_listing.txt`) is kept for reference. Ask the repo owner for the data
folder if you need to run training/benchmarks locally.
