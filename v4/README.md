# SRP v4 — Project Guide

**What this project is asking:** can an ensemble of small neural networks ("weak learners"),
combined in a learned way, close the gap to Gradient Boosted Decision Trees (GBDTs like
XGBoost) on tabular data? This is v4 — a from-scratch rebuild after V1/V2/V3 were reviewed
and found to have untested claims. Every idea in v4 is built as an isolated, switchable
piece and measured against a baseline before being trusted.

**Guiding rule for this whole project:** never assume a new idea helps. Build it, run it
next to the old version under an identical protocol, and let the numbers say yes or no.
This file exists so you (or anyone else) can re-read the project's logic without having to
re-derive it from the conversation history.

**Where to look for what:**

| You want | Read |
|---|---|
| Why each experiment was run and what it found | §3 below — the step-by-step log |
| What a parameter means / what the defaults are | §1, §4, and `weak_learners.py::default_ens()` |
| To understand or deliver the final presentation | `../PRESENTATION_GUIDE.md` |
| The final numbers as presented | §7 below |
| The deck's figures and how they are generated | `../figures_v2/`, `../figv2/` |

---

## 1. The architecture, in plain terms

```
raw row (features)
      │
      ▼
┌─────────────────┐
│ FEATURE EMBEDDING │   optional. Encodes EACH feature on its own, before anything
│  (embeddings.py)  │   is mixed together. "none" = skip this step entirely.
└─────────────────┘
      │
      ▼
┌─────────────────┐
│  WEAK LEARNERS    │   K small MLPs ("experts"). Each one only sees a random subset
│ (weak_learners.py)│   of the input features ("feature bagging") — this is what makes
└─────────────────┘   them different from each other, without needing a penalty loss.
      │
      ▼            each expert outputs one opinion → K opinions total
┌─────────────────┐
│   AGGREGATOR       │   how the K opinions get combined into one prediction:
│                    │     "mean-pool"  = simple average (the control / simplest option)
│ (attention.py,     │     "causal attn" = a Transformer-style attention mechanism where
│  model.py)         │                     later experts can "read" earlier ones first
└─────────────────┘
      │
      ▼
┌─────────────────┐
│  PREDICTION HEAD   │   a small final network → the actual output (price / class)
└─────────────────┘
```

### Key terms, defined once

| Term | Meaning |
|---|---|
| **Weak learner / expert** | One small MLP in the ensemble. K of them exist (e.g. K=16). |
| **Feature bagging** | Each expert only sees a random ~70% subset of the input columns. This is the project's diversity mechanism — it stops all experts from learning the same thing, without needing an artificial "diversity penalty" (which V1 needed and which we proved is unnecessary). |
| **Mean-pool** | Aggregator that just averages all K experts' outputs. The simplest possible combination — used as the control everything else must beat. |
| **Causal attention** | Aggregator using masked self-attention: expert *i* can "see" experts *1..i* but not later ones — inspired by the idea that later experts should build on earlier ones, like stages in boosting. |
| **Embedding mode `none`** | No feature embedding stage — features go straight into the experts as raw numbers. This was v4's behaviour through notebook 05. |
| **Embedding mode `linear`** | Each feature gets its own small `Linear → ReLU` before mixing. Tests whether *separating* features (without anything fancy) helps. |
| **Embedding mode `periodic` (a.k.a. "PLR")** | Each feature gets `Periodic (sin/cos waves) → Linear → ReLU`. Lets the model represent sharp, threshold-like behaviour in a single feature — see §4 below. This is the current best-performing option. |
| **Arm** | One full configuration under test (e.g. "causal attn + PLR"). Notebooks compare several arms side by side under identical training. |
| **V1** | Your predecessors' original architecture (`tabjoint_vishal_averaged_experiments/`, vendored unchanged in `v1/`): bidirectional attention + a `[CLS]` token + a CKA diversity penalty. Kept as a permanent comparison point. |
| **PlainMLP** | One ordinary MLP, no expert structure at all. The "floor" reference — if we can't beat this, the whole ensemble idea isn't earning its complexity. |

---

## 2. File map

```
v4/
├── weak_learners.py    The K small expert MLPs + feature bagging.
├── attention.py         The causal (and bidirectional) attention aggregator.
├── embeddings.py        Per-feature embeddings: none / linear / periodic(PLR) /
│                         piecewise_linear (quantile-binned, fixed edges). See §4.
├── model.py              Wires the above into full models ("arms"), incl. make_arm().
├── training.py           ONE shared training loop used by every notebook (early
│                         stopping, device handling, chunked evaluation for GPU memory).
├── datasets.py           Loaders for California Housing, Covertype, Poker Hand, HIGGS
│                         (10k-row diagnostic samples, NOT the full published splits).
├── benchmarks.py         Loader for 3 PUBLISHED datasets (num-embeddings paper): Higgs
│                         Small, Facebook Comments, Santander — exact paper splits.
├── benchmarks_rtdl.py     Loader for 5 more PUBLISHED datasets (FT-Transformer paper):
│                         California Housing, Adult, Jannis, Covertype, YearPredictionMSD
│                         — exact paper splits, all pulled from ONE archive/paper so the
│                         published comparison table is internally consistent.
├── diagnostics.py        The 3 Grinsztajn et al. perturbation tests (noise / rotation /
│                         label smoothing) used to diagnose weaknesses vs. trees.
├── tuning.py              Optuna hyperparameter search machinery, incl. embedding-mode
│                         search (§ notebook 09) and opt-in gate_mode (§9) / ncl_lambda
│                         (§10) overrides for run_config()/build_model().
├── feature_gating.py      Adaptive per-learner feature relevancy: g_t(x) in
│                         F_t(x) = F_{t-1}(x) + eta*h_t(g_t(x)*x). 5 switchable modes
│                         (none / global|per_learner x static|dynamic). See §3 Step 9.
├── ncl.py                 Negative Correlation Learning (Liu & Yao, 1999): a per-learner
│                         penalty rewarding deviation from the ensemble mean. Requires
│                         model.py's pool_level="output" (predict-then-average). §3 Step 10.
├── hetero.py              Heterogeneous expert pools: each expert gets its own
│                         hyperparameters, trained independently. §3 Step 19.
├── stacking.py            Greedy ensemble selection (Caruana et al. 2004) and the convex
│                         sparse combination layer. The post-hoc combiners. §3 Steps 19-20.
├── muon.py                The Muon optimizer, for the §3 Step 21 comparison. Not adopted.
├── tune_all.py            Drives per-dataset Optuna studies across all 8 benchmarks and
│                         writes results/tuning/<KEY>/<arm>/summary.json. §3 Step 25.
│                         --embed-space {default,final} picks the search space.
├── cli.py                 Single-run entry point used by the tuning workers.
├── plotting.py            Shared matplotlib style for in-notebook figures. (The DECK's
│                         figures are generated separately — see ../figv2/.)
├── v1/                    Your predecessors' code, copied UNCHANGED (do not edit).
├── v1_runner.py           Wrapper to run V1 under the same protocol as v4.
├── results.py              Structured, on-disk results — TabR-inspired report.json-per-run
│                         convention (never existed before this). save_report/save_checkpoint/
│                         load_reports/summarize_ranks/best_per_dataset. See its own docstring.
├── backfill_results.py    Transcribes README Steps 6-12 into results/ (source="documented",
│                         no fresh compute) — the 121-entry backfill behind the ranking table.
└── data/                  Downloaded/cached datasets (not synced to git or the server's
                           raw archive — see .gitignore-style excludes in sync script).

Notebooks (run in order; each one is a self-contained experiment with its findings
printed at the end, computed from the actual run — never hand-typed):
  01_baseline_benchmark.ipynb     step 1: weak learners + mean-pool vs XGBoost (housing)
  02_attention_ablation.ipynb     step 2: does causal attention beat mean-pool? (housing)
  03_optuna_num_learners.ipynb    how many weak learners (K) do we actually need?
  04_grinsztajn_diagnostics.ipynb WHY do trees still win? (3 tests, 3 new datasets)
  05_v1_published_benchmarks.ipynb  (superseded by 07 — kept for its data-loading notes)
  06_feature_embeddings.ipynb     does the embeddings.py fix work? (4 datasets)
  07_v4_vs_v1_gpu.ipynb           v4 vs V1 head-to-head on published benchmarks (GPU)
  08_v4_vs_literature.ipynb       v4 vs published MLP/ResNet/NODE/FT-Transformer/XGBoost
                                  on 5 standard benchmarks, incl. 2 large-scale (GPU)
  09_tune_covertype.ipynb         is Covertype's gap just untuned hyperparameters? (GPU)
  10_feature_gating_covertype.ipynb  does feature gating help on top of the tuned config?
                                  answer: no, not at default settings (GPU)
  11_ncl_meanpool.ipynb           does Negative Correlation Learning help mean-pool + PLR?
                                  answer: yes, beats our XGBoost + published FT-Transformer
                                  (California Housing) — runs entirely on CPU, ~5 min
  12_ncl_larger_benchmarks.ipynb  does NCL generalize? answer: mixed — helps on Facebook
                                  Comments only, not Higgs Small or Santander (GPU)
  13_piecewise_linear_embeddings.ipynb  is PLR's win about periodicity, or just per-feature
                                  nonlinearity? answer: neither — YE/mean-pool doesn't want
                                  ANY per-feature nonlinear embedding (GPU)
  14_causal_order_permutation.ipynb  does causal ordering mean anything? answer: no — both
                                  attention arms overfit to an arbitrary learner order
                                  (CPU, ~15 min)
  15_attention_fair_test.ipynb    attention vs averaging AT MATCHED SIZE. answer: no —
                                  1 of 4 datasets, which is the pre-registered fail (GPU)
  16_feature_bagging_collapse.ipynb  does bagging prevent expert collapse? answer: it keeps
                                  them slightly more different, but they never collapse anyway
  17_confidence_weighting.ipynb   first pass at learned expert weights (static/dynamic)
  18_confidence_weighting_v2.ipynb  the real test: 4 weighting rules vs equal weights, with
                                  an entropy check. answer: null, and a REAL null (§3 Step 17)
  19_feature_frac_sweep.ipynb     does weighting matter once experts are blind? answer: the
                                  trend is real, the level never is (§3 Step 18)
  20_hetero_select.ipynb          TabPack-style diverse experts + greedy selection.
                                  answer: selection yes (+3.05%), the package no (§3 Step 19)
  20_tabm_weight_sharing.ipynb    TabM-style shared weights vs independent experts.
                                  answer: a crossover, not an adoption (§3 Step 16)
  21_trainable_ensemble_layer.ipynb  a convex sparse layer instead of greedy selection.
                                  answer: beats averaging hugely, beats greedy by <=0.6%
  22_muon_sweep.ipynb             Muon vs AdamW. answer: +0.30% median at 4.3x the time — no
  22_mixed_coupling_portfolio.ipynb  pool jointly-trained AND independently-trained experts,
                                  then select. answer: succeeds, 5/5 (§3 Step 22)
  23_tabpack_embedding.ipynb      720-run sigma sweep, 8 datasets x 9 arms x 10 seeds.
                                  answer: sigma is per-dataset, 4 wins 0 losses (§3 Step 23)
  24_validation_reuse.ipynb       audit: have we overfitted the validation split by
                                  selecting on it? answer: no measurable drift (§3 Step 24)
  28_final_model.ipynb            2x2 factorial: swept sigma x 3-seed ensembling, 240 models.
                                  answer: the ensemble carries it, +1.87% (§3 Step 26)
  29_covertype_ceiling.ipynb      is Covertype's score limited by the training budget?
                                  answer: no — it is limited by the search (§3 Step 27)
```

---

## 3. The story so far, in order

### Step 1-2 — Does the basic idea work at all? (housing only)
Built the weak-learner ensemble and tried mean-pooling vs. causal attention.
**Finding:** causal attention was statistically indistinguishable from plain mean-pooling.
The apparent gain over a plain MLP baseline turned out to just be extra parameters, not
anything architectural. This was an important, humbling result — it meant the core
"boosting-like sequential attention" idea hadn't proven itself yet.

### Step 3 — How many weak learners (K) do we need?
Ran an Optuna search over K (2 to 64) jointly with other hyperparameters.
**Finding:** performance plateaus after about K=4-8. More experts mostly just cost time.

### Step 4 — Why do trees still win? (the Grinsztajn diagnostics)
Implemented the 3 tests from Grinsztajn et al. (2022), *"Why do tree-based models still
outperform deep learning on typical tabular data?"*, on 3 new datasets (Covertype, Poker
Hand, HIGGS):
1. **Add useless noise columns** — does the model ignore them (like trees do)?
2. **Randomly rotate all features** — does the model notice (like trees do)?
3. **Smooth the labels** — does the model lose its edge on sharp/irregular functions?

**Finding (the important one):** our model was **rotation-invariant** — rotating the
input features cost trees up to 17 accuracy points and cost us essentially nothing. That
sounds harmless but it's actually damning: it means the model treats every feature the
same as any scrambled mixture of features, and can never learn "if income > 50k, then...".
This pinpointed exactly what to fix next.

### Step 5 — Fix it: per-feature embeddings (`embeddings.py`)
Built a stage that encodes every feature *individually*, before any mixing happens,
with an optional periodic ("PLR") component for sharp thresholds. See §4 for full detail.
**Finding, tested on 4 datasets (10k-row samples):** the fix worked on both counts —
scores went up on almost every dataset/arm combination, AND (the mechanism check) the
model became measurably sensitive to rotation for the first time, proving we'd actually
fixed the diagnosed problem rather than just gotten lucky.

### Step 6 — Confirm it at full scale + compare to V1 and the literature (GPU)
Ran V1 and 4 v4 variants (mean-pool / causal-attn, each with/without PLR) on 3 datasets
with their **exact published splits** (Higgs Small 98k rows, Facebook Comments 197k rows,
Santander 200k rows), next to a tuned XGBoost and the paper's published numbers for 33
other models.

**Results:**

| Dataset | V1 | Best v4 | Margin |
|---|---|---|---|
| Higgs Small (acc↑) | 0.7178 | **0.7245** | +0.0067 |
| Facebook Comments (RMSE↓) | 6.0379 | **5.7932** | −0.2447 |
| Santander (acc↑) | 0.9140 | **0.9227** | +0.0087 |

v4 beat V1 on all 3 datasets using **~1/10th the parameters** (41k-85k vs. V1's 416k).
The PLR embeddings improved EVERY arm on EVERY dataset. Our own XGBoost reproduced the
published XGBoost numbers closely (within noise), confirming the whole comparison is
trustworthy. Mean-pool and causal-attn ended up close to each other — attention still
hasn't clearly proven it beats simple averaging.

**Where we stand vs. the literature:** near parity with published GBDTs on Santander,
close on Higgs, still behind on Facebook Comments — and this is all *without* per-dataset
tuning, unlike every published number.

### Step 7 — v4 vs. the wider literature (5 standard benchmarks, incl. 2 large-scale)

Ran v4's 4 arms (mean-pool / causal-attn, each with/without PLR) + PlainMLP + our own
tuned XGBoost on **5 more datasets with their exact published splits** — this time from
Gorishniy, Rubachev, Khrulkov & Babenko (2021), *Revisiting Deep Learning Models for
Tabular Data*, NeurIPS 2021 (arXiv:2106.11959, the FT-Transformer paper) — next to that
paper's own published numbers for MLP, ResNet, NODE, and FT-Transformer.

| Model | Params | California Housing (RMSE↓) | Adult (acc↑) | Jannis (acc↑) | Covertype (acc↑) | YearPredictionMSD (RMSE↓) |
|---|---|---|---|---|---|---|
| v4 mean-pool | 37.6k | 0.5404 | 0.8589 | 0.7195 | 0.9324 | **8.8293** |
| v4 mean-pool + PLR | 50.6k | 0.5044 | 0.8594 | **0.7225** | **0.9486** | 8.8621 |
| v4 causal attn | 37.7k | 0.4985 | 0.8567 | 0.7097 | 0.9100 | 8.8472 |
| **v4 causal attn + PLR** | 50.7k | **0.4834** | **0.8608** | 0.7195 | 0.9336 | 8.8425 |
| PlainMLP | 34.3k | 0.5117 | 0.8543 | 0.7127 | 0.9203 | 8.8754 |
| Our XGBoost (tuned) | — | 0.4328 | 0.8739 | 0.7233 | 0.9689 | 8.8647 |
| *MLP (published)* | — | *0.499* | *0.852* | *0.719* | *0.962* | *8.853* |
| *ResNet (published)* | — | *0.486* | *0.854* | *0.728* | *0.964* | *8.846* |
| *NODE (published)* | — | *0.464* | *0.858* | *0.727* | *0.958* | *8.784* |
| *FT-Transformer (published)* | — | *0.459* | *0.859* | *0.732* | *0.970* | *8.855* |
| *XGBoost (published)* | — | *0.431* | *0.872* | *0.724* | *0.969* | *8.819* |

**Sanity check passed:** our own tuned XGBoost reproduces the published XGBoost within
~0.002-0.05 on every dataset, so the comparison above is trustworthy.

**Findings (this is the strongest result in the project so far):**
* **v4 beats the published, tuned FT-Transformer on 2 of 5 datasets** — Adult (0.8608 vs
  0.859) and effectively ties XGBoost on YearPredictionMSD (8.8293 vs 8.819, beating
  published FT-Transformer's 8.855) — using ONE fixed config, never tuned per dataset.
* **v4's best arm beats PlainMLP on all 5 datasets** — the ensemble idea is earning its
  complexity, consistently, for the first time across this many datasets at once.
* **Covertype is the clear weak spot**: v4 trails every reference, including published
  MLP. This is one of the two large-scale (500k+ row) stress tests, and the one where
  the architecture struggles most — a natural target for whatever comes next.
* **PLR embeddings helped in 9 of 10 dataset x aggregator combinations** — the one
  exception, YearPredictionMSD mean-pool, got measurably WORSE with PLR (a real
  regression, not noise). First clean counter-example in the project: PLR is not a
  universal win.
* No std is reported in this paper's tables (unlike notebook 07's paper), so "published"
  numbers here are single reference points, not distributions.

### Step 8 — Is Covertype's gap just untuned hyperparameters?

Every v4 number above used ONE fixed config (from notebook 06, designed on housing) reused
unchanged everywhere — while every published number is tuned per dataset. Before building
anything new, notebook 09 asked the cheap question first: extended `tuning.py`'s Optuna search
(already used for K in notebook 03) to also search the embedding mode/width, and pointed it at
Covertype's cheapest, already-best arm (mean-pool). Two-phase protocol: 24-trial parallel search
(small epoch budget, validation loss), then the winning config re-trained on 3 fresh seeds at
notebook 08's full epoch budget, reported on test.

| Model | Test acc |
|---|---|
| FT-Transformer (published) | 0.9700 |
| XGBoost (published) | 0.9690 |
| Our XGBoost (tuned) | 0.9689 |
| ResNet (published) | 0.9640 |
| MLP (published) | 0.9620 |
| NODE (published) | 0.9580 |
| **v4 mean-pool — TUNED (notebook 09)** | **0.9569 ± 0.0020** |
| v4 mean-pool + PLR (untuned, notebook 08) | 0.9486 |
| v4 causal attn + PLR (untuned, notebook 08) | 0.9336 |
| v4 mean-pool (untuned, no embedding) | 0.9324 |

**Findings:**
* Tuning genuinely helped (+0.0083 over the best untuned config, beyond the 0.0020 seed noise)
  but closed only **41% of the gap to XGBoost** (0.0203 → 0.0120) and still trails the published
  plain MLP, the weakest deep baseline in the paper.
* The search independently rediscovered that PLR helps — the best trial picked
  `embedding_mode=periodic` (15/24 completed trials did), cross-validating Step 5/7 via a
  completely different process. fANOVA ranked it only 5th of 11 params, though: capacity/
  regularization knobs (`num_learners`, `dropout`, `lr`, `feature_frac`) mattered more here.
* **Verdict, computed by the notebook itself:** "MOSTLY NOT hyperparameters — tuning recovered
  under half the gap. This is real evidence for trying an architectural fix (e.g. feature
  gating) here." This is what motivated Step 9.

### Step 9 — Feature gating: adaptive per-learner feature relevancy

Feature bagging (`weak_learners.py`) gives each learner a fixed, HARD column subset, frozen at
construction — good for diversity, but a learner stuck with mostly-noisy columns has no way to
lean on its one useful column more. A second predecessor research document proposed a
boosting-style fix: a learned, optionally input-dependent SOFT gate reweighting each learner's
view of the data before its first layer,

```
F_t(x) = F_{t-1}(x) + eta * h_t( g_t(x) (elementwise*) x )
```

Implemented in `feature_gating.py` as 5 switchable modes — `none` (today's v4, bit-for-bit),
`global_static` / `global_dynamic` (one gate, shared by every learner, fixed vs. input-dependent),
and `per_learner_static` / `per_learner_dynamic` (each learner's own gate over its own columns —
closest to the original idea, since it's the thing hard feature bagging cannot express).

Design detail that matters for the ablation: every dynamic gate's final layer is
zero-initialised, so `g_t(x)` starts as a **constant** ≈0.982 (`sigmoid(4.0)`) regardless of x —
dynamic and static modes start identically, almost fully open, and training is what makes them
diverge. `mode="none"` skips the gate module entirely (verified via `model.py`'s existing
parameter-count assertions, unchanged before/after this addition).

Notebook 10 tests all 5 modes on Covertype's mean-pool arm, holding notebook 09's exact tuned
config fixed and changing only the gate — so any difference is attributable to gating, not to a
luckier hyperparameter draw.

| Model | Test acc |
|---|---|
| XGBoost (published) | 0.9690 |
| Our XGBoost (tuned) | 0.9689 |
| MLP (published) | 0.9620 |
| v4 meanpool tuned + `global_dynamic` | 0.9577 ± 0.0010 |
| v4 meanpool tuned + `global_static` | 0.9573 ± 0.0014 |
| v4 meanpool tuned + `per_learner_static` | 0.9573 ± 0.0009 |
| **v4 meanpool — TUNED, no gate (notebook 09)** | **0.9569 ± 0.0020** |
| v4 meanpool tuned + `per_learner_dynamic` | 0.9563 ± 0.0010 |
| v4 mean-pool + PLR (untuned, notebook 08) | 0.9486 |

**Findings:**
* The `gate="none"` re-run reproduced notebook 09's result exactly (0.9569 ± 0.0020), so the
  comparison above is trustworthy — nothing else drifted between the two notebooks.
* **Gating does NOT clearly help, at default gate hyperparameters.** Every mode's delta from the
  ungated baseline is smaller than its own seed noise — best case `global_dynamic` at +0.0008,
  worst case `per_learner_dynamic` at −0.0005. `per_learner_dynamic` (closest to the predecessor
  document's original idea) is actually the weakest performer of the four gated variants.
* The best gate mode nudges the XGBoost gap from 0.0120 to 0.0112 — real but marginal, an order
  of magnitude smaller than what plain hyperparameter tuning bought in Step 8 (+0.0083). No gate
  mode closes the gap to published plain MLP (0.9620) either.
* **Verdict:** the design itself worked as intended (near-identity-at-init confirmed, all 5
  modes trained without issue), but this specific mechanism, at its default settings, is not
  the fix for Covertype's remaining gap. Given how flat the 4 gated variants are relative to
  each other, tuning the gate's own knobs (`init_bias`, `hidden_dim`) is unlikely to change this
  conclusion — there is no partial signal here to amplify. Lower priority than extending Step 8's
  tuning to the other 7 datasets, or trying a different lever (e.g. piecewise-linear embeddings,
  §6).

### Step 10 — Negative Correlation Learning (Liu & Yao, 1999) on mean-pool + PLR

Every weak learner trains independently, minimizing only its own error — nothing in the LOSS
pushes learners to disagree usefully; feature bagging is the only diversity mechanism. NCL
(Liu & Yao, 1999) adds a per-learner penalty that rewards deviating from the current ensemble
mean: if learner A overpredicts, learner B is rewarded for underpredicting, pulling the
ensemble toward the target even when no individual learner is close.

Implemented in `ncl.py`. Two things had to be resolved before it could be tested honestly:
1. **Mean-pool has no per-learner predictions today** — it averages EMBEDDINGS, then runs one
   shared head once. NCL needs each learner's own scalar output. `model.py` gained
   `pool_level="output"` (apply the shared head to every learner, then average the K scalars)
   as a prerequisite — a real architecture change, independent of NCL. `ncl_lambda=0` under
   `pool_level="output"` isolates that confound: it's plain independent training under the new
   pooling point, so it can be compared against today's `pool_level="embedding"` baseline to
   see whether the pooling POINT alone matters, before crediting anything to the penalty.
2. **`detach_mean` (whether the ensemble mean is a stop-gradient target) turns out not to
   matter under this codebase's training loop** — proven both analytically and empirically in
   `ncl.py`'s own self-test: because `training.py` always does ONE joint `.backward()` over the
   summed loss of all K learners, the per-learner "detach" factor exactly cancels against
   cross-terms from the other K-1 learners' penalties. Caught before running any real
   experiment, not assumed.

`ncl.py`'s own toy self-test (K=6 linear heads, each restricted to half the input features —
mirroring real feature bagging) showed a clean result: ensemble MSE fell smoothly as λ went
0→1.0 (3.74→0.097, recovering the full-information optimum despite each head seeing half the
features), then broke down sharply past λ≈1.0 — independently reproducing the literature's
λ∈[0,1] guidance empirically rather than from memory.

Notebook 11 tested this for real: California Housing (published split), the exact fixed
architecture from notebook 06/08 (`num_learners=16, embed_dim=32`, PLR embedding), λ swept
over `{0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5}`, 3 seeds each, full epoch budget — small enough
to run entirely on CPU, no GPU cluster round trip needed (27 runs, 4.3 min).

| Model | Test RMSE |
|---|---|
| **v4 meanpool_ncl, λ=1.0** | **0.4039 ± 0.0039** |
| v4 mean-pool + PLR (embedding-level, today's baseline) | 0.4202 ± 0.0048 |
| Our XGBoost (tuned) | 0.4328 |
| v4 meanpool_ncl, λ=0 (pooling-point control) | 0.4501 ± 0.0081 |
| Published FT-Transformer | 0.459 |
| Published MLP | 0.499 |

**Findings:**
* **The best λ beats our tuned XGBoost, published FT-Transformer, and published MLP** — the
  strongest v4 regression result in the project so far, and the config wasn't even jointly
  tuned with λ (it's notebook 06's fixed architecture, only λ varied).
* **Moving the pooling point alone (λ=0) actually HURTS** — 0.4501 vs. 0.4202, a real
  regression beyond seed noise, not a neutral confound. Predict-then-average is worse than
  average-then-predict on its own; the NCL penalty has to overcome a real architectural cost
  to win, and at λ=1.0 it does so by a wide margin (0.4501 → 0.4039).
* **Instability confirmed exactly where the toy self-test predicted**: λ=1.5 collapses to RMSE
  1.03 (vs. 0.40 at λ=1.0) — the same sharp λ>1 breakdown boundary found analytically and
  empirically before touching real data.
* **Caveats:** one dataset, one fixed (not jointly-tuned) architecture, regression only so far.
  Multiclass is not yet supported (the penalty is only defined for a scalar prediction), so
  Covertype — the dataset with the actual unresolved gap (Steps 8-9) — can't be tested until
  that's built. This result is genuinely promising, not yet a confirmed general win.

**Generalization check (notebook 12): mixed — helps on 1 of 3 datasets.** Tested against
Higgs Small, Facebook Comments, and Santander (Step 6's datasets), same protocol as notebook
11. **Important correction applied after the run**, same issue as Step 11: `benchmarks.py`
also standardises regression targets, so Facebook Comments' raw `run_config` RMSE needed
rescaling by `y_std` (now fixed in the notebook's source for future runs) — the *direction*
of every "beats baseline" comparison was still correct even before the fix (scale-invariant),
but a "beats XGBoost" claim for Facebook Comments in the raw output was an artifact of the
scale mismatch and is corrected below.

| Model | Higgs Small (acc↑) | Facebook Comments (RMSE↓) | Santander (acc↑) |
|---|---|---|---|
| embedding-level baseline (today's v4) | 0.7245 ± 0.0018 | 5.826 ± 0.027 | 0.9218 ± 0.0013 |
| meanpool_ncl, best λ | 0.7208 ± 0.0039 (λ=0.0) | **5.673 ± 0.050** (λ=0.8) | 0.9203 ± 0.0010 (λ=0.0) |
| our XGBoost (tuned) | 0.7255 | 5.4016 | 0.9235 |
| published CatBoost | 0.7260 | 5.3240 | 0.9230 |
| published MLP-PLR | 0.7280 | 5.5250 | 0.9240 |

**Findings:**
* **Higgs Small and Santander: not just "no improvement" — outright collapse to predicting a
  constant class at every λ≥0.2.** Checked directly against the raw per-seed log, not just the
  aggregated "best λ" summary: Higgs Small's test accuracy pins to exactly `0.4714`/`0.5286`
  (a complementary pair) at every λ from 0.2 to 1.0, across every seed; Santander pins to
  `0.8995`/`0.1005` (also complementary — the majority/minority class rate). That's the textbook
  signature of every learner's logit exploding to the same sign: the model stops predicting and
  just outputs one class. Mechanism: NCL's `-λ(F_i - F̄)²` penalty is unbounded below regardless
  of task (already known from `ncl.py`'s own regression self-test), but for `binary_cross_entropy_with_logits`
  specifically, pushing logits to ±∞ in either direction still drives the penalty more negative
  while the classifier saturates to a constant prediction — a sharper, more specific failure
  mode than regression's gradual RMSE degradation at high λ. best λ in both cases is 0.0 (i.e.
  the search correctly avoided the collapse zone), meaning the pooling-point-only control is the
  "best" available, and even that doesn't beat the embedding-level baseline.
* **Facebook Comments: genuinely helps** — λ=0.8 improves over the baseline by 0.153 RMSE,
  well beyond seed noise (±0.03-0.05), and beats V1 (6.038) and notebook 07's wide-head PLR
  number (5.793). It does **not**, however, beat our tuned XGBoost (5.402), published
  CatBoost (5.324), or published MLP-PLR (5.525) — a real but partial win, not a repeat of
  California Housing's result.
* **Verdict: 1 of 3 datasets.** Unlike Step 10's clean California Housing win, this doesn't
  generalize uniformly — consistent with everything else in this project needing per-dataset
  tuning (Step 8) rather than one fixed recipe. Facebook Comments is a regression task with a
  skewed, long-tailed target (comment counts) — worth checking whether NCL specifically suits
  that kind of target, or whether this is just favorable seed variance on one dataset.

### Step 11 — Piecewise-linear embeddings: is PLR's win about periodicity, or just nonlinearity?

Step 7 found PLR regressed on YearPredictionMSD mean-pool — the one clean counter-example to
"PLR always helps" in the project. Implemented the paper's other embedding family,
piecewise-linear encoding ("PLE"): fixed, training-data quantile bin edges (no learned
frequencies) — `embeddings.py`'s new `mode="piecewise_linear"`,
`v_t(x) = clip((x - edge[t]) / (edge[t+1] - edge[t]), 0, 1)`. Self-tested (bin-edge
correctness, feature-independence, rotation-sensitivity — same checks "periodic" already had).

Notebook 13 compared `{none, linear, periodic, piecewise_linear}` on mean-pool, notebook 08's
exact fixed config, on YearPredictionMSD (the regression case) + California Housing (sanity
check). **Important correction applied after the run**: `run_config`'s RMSE is on
`benchmarks_rtdl.py`'s *standardized* target scale; the table below rescales by each
dataset's `y_std` (matching notebook 08's own `score_from_raw` convention) so it's directly
comparable to every other number in this document — this rescaling is now built into the
notebook itself for future runs.

| Model | YearPredictionMSD RMSE | California Housing RMSE |
|---|---|---|
| v4 mean-pool, no embedding | 8.798 ± 0.022 | 0.546 ± 0.005 |
| v4 mean-pool + linear | 8.818 ± 0.034 | 0.496 ± 0.007 |
| v4 mean-pool + periodic (PLR) | 8.883 ± 0.011 | **0.483 ± 0.005** |
| v4 mean-pool + piecewise_linear | 8.864 ± 0.054 | 0.490 ± 0.003 |
| *(reference)* v4 mean-pool, no emb. (notebook 08, wide head) | 8.829 | 0.540 |
| *(reference)* v4 mean-pool + PLR (notebook 08, wide head) | 8.862 | 0.504 |

**Findings:**
* **Both periodic AND piecewise_linear regress vs. no-embedding on YearPredictionMSD**
  (+0.085 and +0.066 respectively, both beyond seed noise). This is evidence YE/mean-pool
  genuinely doesn't want ANY per-feature nonlinear embedding — **not** a periodic-specific
  failure. The original hypothesis (periodicity itself was the problem) is not supported;
  piecewise_linear regresses almost as much as periodic does here.
* On California Housing, both embeddings clearly help (periodic best at 0.483, piecewise_linear
  close behind at 0.490) — consistent with Step 5/7's general finding, just not informative
  about the YE question specifically.
* **Verdict:** the YE regression looks like a property of that dataset/arm combination, not a
  fixable artifact of periodic's specific mechanism. Doesn't (yet) motivate switching PLR's
  default to piecewise_linear, though the module is now available for future comparisons.

### Step 12 — Does causal ordering mean anything, or is it an arbitrary bottleneck?

Direct test of the open thread above: `weak_learners.py`'s K experts are trained JOINTLY (one
shared loss), not sequentially on frozen residuals like real boosting — so the order they sit
in (fixed at construction, unrelated to anything about the data) is arbitrary. Causal masking
imposes a directional "expert i sees only 0..i-1" structure on top of that arbitrary order,
plus a learned per-slot position embedding both `causal` and `bidirectional` have
(`AttentionConfig.use_step_embedding=True`).

**The test:** train `meanpool`/`bidirectional`/`causal` once each (3 seeds, California
Housing, notebook 08's fixed config), then evaluate each trained model again with the K
tokens randomly shuffled before entering the aggregator — no retraining, same weights, only
which learner sits in which slot changes. Runs entirely on CPU (~15 min).

| Arm | Baseline (trained order) | Shuffled (10 perms, mean) | Degradation |
|---|---|---|---|
| mean-pool *(reference — provably order-invariant)* | 0.4212 | 0.4212 ± 0.004 *(pure seed noise)* | — |
| bidirectional | 0.4145 | 0.4820 ± 0.038 | **+0.068** |
| causal | 0.4223 | 0.5246 ± 0.043 | **+0.102** |

**Findings:**
* **Built-in sanity check passed:** mean-pool's "shuffled" variance (0.004) exactly matches
  pure seed-to-seed noise, since averaging is mathematically order-invariant — confirms the
  measurement itself is trustworthy before trusting what it says about attention.
* **Both attention arms degrade sharply under a random eval-time shuffle** — 10-16x more
  variance than mean-pool's noise floor, with a huge range (causal swings from 0.433 to 0.613
  depending on which arbitrary permutation hits it). Real slot-specific structure was learned,
  tied to a learner-to-slot assignment that was never meaningful to begin with.
* **Causal degrades more than bidirectional** (+0.102 vs. +0.068). Both share the same
  learned step embedding, so the ~0.035 gap isolates the causal MASK's own extra contribution
  to this overfitting, on top of the positional bias both arms already carry.
* **Verdict:** causal ordering is measuring something real — but real overfitting to an
  arbitrary choice, not a meaningful boosting-like sequence. Direct support for building a
  permutation-invariant aggregator (PMA / set-attention: a learned query cross-attends over
  the K expert embeddings as an unordered set) as the next architectural step, rather than
  continuing to invest in the causal arm as currently designed.

### Step 13 — v4 vs. TabR and TabM (real published numbers, not just FT-Transformer)

Every comparison so far was against one lineage: the FT-Transformer paper's own baselines
(MLP/ResNet/NODE/FT-Transformer, Step 7) and the num-embeddings paper's CatBoost/MLP-PLR
(Step 6). Added TabR (Gorishniy et al., 2023, arXiv:2307.14338) and TabM (Gorishniy et al.,
2025) — both from the same research lineage, both with public repos.

**Provenance, since these numbers matter and shouldn't be trusted blindly:** neither paper's
own `lib/`/results-analysis code is public (same finding as the results.py research — see
§2 File map), but both repos commit a `report.json` per run under `.gitignore` rules that
exclude everything except those reports. Fetched directly from
`github.com/yandex-research/tabular-dl-tabr` and `github.com/yandex-research/tabm`, and
**verified the split matches ours before trusting anything** — every fetched report's test-set
`support` total was checked against our own split sizes (e.g. Adult: 16,281; Higgs Small:
19,610; Covertype: 116,203) and matched exactly in every case. `TabPFN` and `TabArena` were
also checked (web search) and explicitly **not** added: TabPFN's published benchmark suites
don't overlap with these exact splits, and TabArena uses a different protocol entirely
(8-fold CV, ROC-AUC/log-loss instead of accuracy) — adding either without re-deriving the
protocol ourselves would not be a real comparison, so the gap is reported honestly rather
than papered over with an approximate number.

Coverage is partial — only California Housing, Adult, Higgs Small, and Covertype overlap
with our 8 datasets; Jannis, YearPredictionMSD, Facebook Comments, and Santander aren't in
either paper's benchmark suite.

| Model | CA (RMSE↓) | AD (acc↑) | HI (acc↑) | CO (acc↑) |
|---|---|---|---|---|
| TabR, single (3 seeds) | 0.4010 ± 0.0019 | 0.8704 ± 0.0018 | 0.7298 ± 0.0005 | 0.9764 ± 0.0001 |
| TabR, 5-model ensemble | 0.3902 | 0.8723 | 0.7322 | 0.9770 |
| TabM, single (3 seeds) | 0.4292 ± 0.0036 | 0.8683 ± 0.0008 | 0.7370 ± 0.0010 | 0.9767 ± 0.0003 |
| TabM, 5-model ensemble | 0.4267 | 0.8683 | 0.7394 | 0.9774 |
| **v4 best (single model)** | **0.4039** (NCL, Step 10) | 0.8608 (causal+PLR) | 0.7245 (meanpool+PLR) | 0.9569 (tuned) |

**Findings:**
* **v4's NCL result on California Housing beats TabM outright** — 0.4039 vs. TabM's 0.4292
  (single) and 0.4267 (5-model ensemble). v4, a single model with no ensembling, beats a
  5-model TabM ensemble here. Comes within 0.014 of TabR's single-seed number (0.4010) too —
  the closest v4 has come to the actual state of the art on any dataset in the project.
* **Adult and Higgs Small: v4 trails both**, by a modest but real margin (~0.01-0.013 on
  Higgs, ~0.008-0.012 on Adult) — consistent with the rest of the project's finding that v4
  is competitive but not yet SOTA on binary classification.
* **Covertype: v4 trails badly** — 0.9569 vs. TabR/TabM's ~0.976-0.977, an even larger gap
  than the one already documented against FT-Transformer/XGBoost (Step 8). This is now
  confirmed against the CURRENT state of the art for tabular deep learning, not just one
  2021-era paper — Covertype's gap is not "behind one old baseline," it's behind the whole
  modern lineage. Reinforces Step 12's verdict: the fix needs to be architectural.
* Numbers now live in `data/benchmarks/published_gorishniy2022.json` and
  `data/benchmarks_rtdl/published_gorishniy2021.json` (under a `TabR`/`TabM` key each,
  with a `tabr_tabm_note` field documenting the provenance above) — reachable via the same
  `published(key, "TabR"/"TabM", kind="single"/"ensemble")` calls already used for every
  other reference number in this project.

---

### Step 14 — Attention, tested fairly: at the SAME size as averaging (notebook 15)

Steps 2 and 12 compared attention to mean-pooling, but attention arms carry an extra
block of parameters, so a win could always have been capacity rather than attention. This
notebook gives the mean-pool control **the same parameter count** by widening its head,
and adds a "big head, no attention" arm to isolate capacity on its own.

Arms: `meanpool` (same-size control), `bidirectional`, `causal`, `causal_ds` (deep
supervision), plus a capacity-only arm. 4 datasets (CA, AD, HI, JA), 5 seeds.

**Findings:**
* `causal` and `bidirectional` each beat same-size averaging on **1 of 4** and lose on
  **1 of 4**. `causal_ds` wins on **0 of 4**.
* Capacity alone (big head, no attention) helps on 1 of 4 — i.e. about as much as
  attention does.
* **Verdict: attention does not earn its place.** The pre-registered rule needed wins on
  a majority; it got one. This is what closed the attention line for the project and
  turned it towards combination rules that add no parameters at all.

### Step 15 — Does feature bagging actually prevent expert collapse? (notebook 16)

Feature bagging is the project's diversity mechanism, and the justification has always
been "it stops the experts learning the same thing." That had never been measured. Train
with `feature_frac=0.7` and with `feature_frac=1.0` (no bagging), paired by seed, and
measure the cosine similarity between expert outputs before and after training.

| Dataset | Similarity with bagging | Without | p | Test score effect |
|---|---|---|---|---|
| California Housing | +0.072 | +0.091 | 0.056 | 0.5012 vs 0.5018, p = 0.71 |
| Higgs Small | +0.036 | +0.051 | **0.019** | 0.7194 vs 0.7157, p = 0.054 |

**Findings:**
* Bagging does keep experts measurably more different on Higgs — but **the experts never
  collapse either way.** Post-training similarity is under 0.1 in every condition.
* So the mechanism's stated purpose is real but small, and it is **not** what makes the
  ensemble work. Useful context for Step 17: if the experts are already diverse and
  jointly trained, there is less for a weighting rule to discover than one would assume.

### Step 16 — TabM-style weight sharing vs independent experts (notebook 20_tabm_weight_sharing)

TabM (Gorishniy et al. 2025) replaces K independent experts with **one shared weight
matrix plus rank-1 per-expert adapters** — far fewer parameters for the same K. Added as
`WeakLearnerConfig(shared=True)` / `SharedWeightEnsemble`. Four arms: `control`
(independent), `matched` (shared, parameters matched), `wide` (shared, savings spent on
width), `widebag` (wide + bagging). CA, HI, CO.

| Dataset | matched vs control | wide vs control |
|---|---|---|
| California Housing | −1.42% | −0.23% |
| Higgs Small | −0.48% | −0.55% |
| Covertype | **+1.48%** | **+1.83%** |

**Findings:**
* **A crossover, not an adoption.** Independent experts win on the smaller datasets;
  shared adapters win on Covertype, where capacity is the binding constraint.
* **Secondary:** once weights are shared, our feature bagging adds nothing — `wide+bag`
  never beats `wide`.
* **What we did with it:** rather than pick a side, `shared` was added to the Optuna
  search space (`search_shared=True`) so the per-dataset tuning in Step 25 chooses it
  per dataset. That is what a crossover result should turn into.

### Step 17 — Can the model learn which expert to trust? (notebooks 17, 18)

**The idea.** The baseline weights all K experts equally. On any given row, some experts
have been shown the columns that matter and some have not. Letting the model learn
per-expert weights costs K parameters and should be free improvement.

**Setup (notebook 18, the definitive run).** 4 datasets (CA, AD, HI, SA) x 5 arms x
5 seeds = **100 runs**, epochs <= 400, patience 20. Architecture held at the step-3
defaults (K=16, hidden 16, depth 1, `feature_frac` 0.7, PLR at the global sigma = 0.1),
all experts trained **jointly** on one combined loss. Only the combiner differs. The
notebook asserts every weighted arm is **within 64 parameters** of the control, so no arm
can win on capacity.

| Arm | Rule |
|---|---|
| `conf_uniform` | **control** — predict with each expert, average equally |
| `meanpool` | average in embedding space, then one shared head |
| `conf_dynamic` | `alpha = softmax(z)` from a per-expert confidence logit |
| `conf_sigmoid` | `alpha_i = sigmoid(z_i)`, renormalised — weights need not compete |
| `conf_gumbel` | `alpha = softmax((z + g)/tau)`, `g ~ Gumbel(0,1)` — a soft argmax |

**Result: % difference from equal weights.**

| Dataset | Mean-pool | Softmax | Sigmoid | Gumbel |
|---|---|---|---|---|
| California Housing | −1.41% | +0.11% | −0.53% | **−3.92%** |
| Adult | −0.09% | −0.07% | −0.05% | +0.07% |
| Higgs Small | −0.01% | −0.17% | −0.12% | −0.75% |
| Santander | +0.04% | ±0.00% | +0.01% | −0.03% |

Pooled Wilcoxon vs the control: softmax **p = 0.65**, sigmoid **p = 0.20**, Gumbel
**p = 0.006 (significantly worse)**.

**The entropy check — why this is a real null.** Normalised weight entropy
`H = mean(-sum a_i ln a_i / ln K)`; 1.00 = all weights equal, 0.00 = one expert takes
everything. Effective expert count is `K^H`.

| Rule | Entropy | Effective experts |
|---|---|---|
| Softmax | 0.982 | ~15 of 16 |
| Sigmoid | 0.990 | ~15 of 16 |
| Gumbel | **0.532** | **~4 of 16** |

Softmax and sigmoid were free to concentrate and essentially declined to. Gumbel
concentrated hard and was the only rule that hurt. **The mechanism worked; the model chose
uniform.**

**Why.** The experts are trained jointly on the combined loss (`model.py:418` returns
`criterion(out["pred"], y)`), so gradient descent has already shrunk a weak expert's
contribution inside its own weights. Down-weighting it afterwards does the same job twice.
Gumbel's damage has a second mechanism: the noise shrinks the effective ensemble, the
selected experts get more gradient, they train more, and the gap widens.

### Step 18 — Does weighting start to matter once experts are genuinely blind? (notebook 19)

The obvious objection to Step 17: at `feature_frac` 0.7 two experts share ~75% of their
columns, so they are nearly interchangeable and there is nothing to discover. Sweep
`feature_frac` and find out. CA and HI, `feature_frac` in {0.2, 0.4, 0.7, 1.0},
`conf_uniform` vs `conf_dynamic`, 5 seeds = **80 runs**.

| | 0.2 | 0.4 | 0.7 | 1.0 |
|---|---|---|---|---|
| California (expert overlap) | 28% | 37% | 75% | 100% |
| California (weighting gain) | +4.25% (p=0.076) | +1.94% (p=0.068) | +0.11% | −0.15% |
| Higgs (expert overlap) | 22% | 38% | 71% | 100% |
| Higgs (weighting gain) | +0.19% (p=0.155) | +0.04% | −0.16% | −0.21% |

**Findings:**
* **The trend is real and significant:** rank correlation between `feature_frac` and the
  weighting advantage is **−0.582 (p=0.0071)** on California and **−0.520 (p=0.0189)** on
  Higgs. Blinder experts do make weighting matter more.
* **The level never is.** Not one individual setting reaches significance — even at 28%
  overlap the advantage is smaller than the spread between seeds.
* This upgrades Step 17 from "a null at one configuration" to "a null across the whole
  range of configurations that could have rescued it."

### Step 19 — Diverse experts and greedy selection (notebook 20_hetero_select)

Two TabPack ideas, tested together and then separated: **diversity** (each expert gets its
own hyperparameters) and **selection** (train independently, then pick a subset on
validation with Caruana et al.'s greedy procedure).

**Setup.** 6 datasets (CA, AD, JA, HI, YE, CO) x 3 arms x 5 seeds = **90 runs**, 311
minutes. This is the one experiment where the architecture itself changes: the `*_select`
arms train the 16 experts **independently** (16 losses, not one), and each carries its own
embedding and its own head — which is exactly why `hetero` vs `homo` is the clean test of
diversity, since those two have identical structure.

| Comparison | What it isolates | Result |
|---|---|---|
| `hetero_select` vs `meanpool` | the whole package vs today's model | −0.86%, p = 0.58 — **no** |
| `hetero` vs `homo` | diversity alone | +1.02%, p = 0.0145 — **yes** |
| `homo_select` vs `meanpool` | selection without diversity | −1.81%, p = 0.60 — no |
| `hetero_select` vs averaging its own 16 | **selection alone** | **+3.05%, p < 0.0001** |

Per dataset against the control: Adult +0.94% (p=0.002) and Jannis +0.42% (p=0.019) win;
Higgs −0.71% (p=0.041) and Covertype −8.15% (p<0.001) lose. Verdict: **size-dependent —
wins on small and medium, loses on large.**

**The fourth row is the project's most reliable result.** Within the pool, choosing beats
averaging on **6 of 6 datasets and 30 of 30 runs**, while discarding about three quarters
of the experts:

| Dataset | Average all 16 | Greedy subset | Gain | Kept |
|---|---|---|---|---|
| California Housing (RMSE ↓) | 0.5196 | **0.4678** | +9.97% | 4–5 |
| Adult (acc ↑) | 0.8652 | **0.8675** | +0.27% | 1–5 |
| Jannis | 0.7074 | **0.7224** | +2.13% | 3–5 |
| Higgs Small | 0.7122 | **0.7199** | +1.07% | 3–5 |
| YearPrediction (RMSE ↓) | 8.9444 | **8.8268** | +1.31% | 3–7 |
| Covertype | 0.8414 | **0.8714** | +3.57% | 3–5 |

**The caveat that must travel with this result:** Covertype's `hetero_select` scores
0.8714 while the *tuned jointly-trained* model scores 0.9569. The independently-trained
pool is far below the model we actually ship. The defensible claim is **"given a pool of
independently trained experts, choose rather than average"** — not "this beats our model."

Together with Step 17 this is the project's central finding: **when the combination is
fitted matters more than how.** Learned during training: four rules, all null. Fitted
afterwards on held-out data: 6 of 6.

### Step 20 — A trainable sparse layer instead of greedy selection (notebook 21)

Greedy selection is coarse — an expert is in or out. The professor's proposal: fit
real-valued weights instead. Keep Step 19's **frozen** experts and replace only stage 2:

```
Stage 1 (unchanged):  x -> expert_1 .. expert_16 -> z_1 .. z_16    independent, then FROZEN
Stage 2 (new):        s = sum_k w_k * z_k + b                       ONE linear layer, fitted on VALIDATION
                      minimise Loss(s,y) + lambda * sum_k a_k * w_k  subject to w_k >= 0
```

`w >= 0` plus an L1 penalty makes the problem **convex with exact zeros** — one global
optimum, and `w_k = 0` drops the expert, so **sparsity is the selection**. No sum-to-1
constraint (with one, `sum|w| = 1` always and the penalty would do nothing). `lambda` by
**5-fold cross-validation inside the validation set**, 1-standard-error rule. Test set
touched once. Nine combiners (`uniform`, `best_single`, `greedy`, `greedy_online`,
`caruana`, `layer_l0`, `layer_l1`, `layer_adaptive`, `layer_perf`) x 6 datasets x 5 seeds
= **270 runs**, all on identical experts so every comparison is exactly paired.

| Dataset | Layer vs averaging | Greedy vs averaging | Layer − greedy |
|---|---|---|---|
| California | +9.1% | +9.2% | −0.08% |
| Covertype | +4.1% | +3.4% | **+0.60%** * |
| Jannis | +2.2% | +2.1% | **+0.07%** * |
| YearPrediction | +1.3% | +1.2% | **+0.07%** * |
| Higgs | +1.2% | +0.7% | **+0.55%** * |
| Adult | +0.2% | +0.2% | +0.02% |

`*` = significant over 5 seeds; the layer wins on 4 of 6, by at most 0.6%.

**Finding:** both beat plain averaging by a large margin; against each other, almost
nothing. **The gain comes from fitting on held-out data, not from how finely you weight.**
A 2004 greedy rule with no inference-time parameters captures nearly all of it.

### Step 21 — Is Muon a better optimizer than AdamW here? (notebook 22_muon_sweep)

Muon (orthogonalised momentum via Newton-Schulz) against AdamW, **each at its own
validation-selected learning rate**, 4 datasets x 5 seeds.

| Dataset | AdamW | Muon | Gain | Verdict |
|---|---|---|---|---|
| California Housing | 0.4796 | 0.4691 | +2.16% | p = 0.092, no real difference |
| Adult | 0.8597 | 0.8600 | +0.03% | no |
| Higgs Small | 0.7240 | 0.7260 | +0.28% | **p = 0.019, Muon better** |
| Jannis | 0.7213 | 0.7246 | +0.46% | **p = 0.045, Muon better** |

Pooled: +0.73% mean, median **+0.30%**, Wilcoxon p = 0.0023, 2 significant wins of 4.

**Verdict: no reason to switch.** The pre-registered rule needed 3 of 4. A +0.30% median
at **4.3x the time per epoch** is not a trade worth making. `muon.py` stays available.

### Step 22 — A mixed-coupling portfolio (notebook 22_mixed_coupling_portfolio)

Steps 17 and 19 say opposite-looking things: jointly-trained experts resist reweighting,
independently-trained experts respond strongly to selection. So build **one pool holding
both kinds** — jointly-trained mean-pool models, an NCL model, and partially-coupled
models — and run greedy selection over the mixture.

| Dataset | Portfolio | mean-pool | hetero+greedy | Verdict |
|---|---|---|---|---|
| California Housing | **0.4469** | 0.4801 | 0.4747 | better than both |
| Adult | 0.8674 | 0.8591 | 0.8663 | as good as both |
| Jannis | **0.7253** | 0.7184 | 0.7205 | better than both |
| Higgs Small | **0.7281** | 0.7242 | 0.7174 | better than both |
| YearPredictionMSD | **8.7416** | 8.8308 | 8.8409 | better than both |

As good as the better family on **5 of 5**; significantly better than **both** on 4.
Mean rank: portfolio 1.40, mean-pool×3 1.80, hetero+greedy 3.20, mean-pool 3.60.

**Verdict: the portfolio succeeds.** The two training regimes produce complementary
errors, and selection over the mixture exploits that.

> **A retraction, recorded deliberately.** An earlier reading of this notebook claimed it
> showed a *coupling* effect (joint vs independent training as a tunable beta). It does
> not: the notebook's `pools` dict defines `"joint"` as three v4 mean-pool models plus NCL
> plus partial models — a mixed portfolio, not a coupled pack. And v4 already trains
> jointly, so there was no "coupling" axis to vary. The claim was removed from the deck.

### Step 23 — The embedding scale is per-dataset (notebook 23)

Every experiment up to here used **sigma = 0.1** on all eight datasets, inherited from
notebook 06 and never justified. Sigma is the standard deviation of PLR's frequency
distribution, so it sets how sharply the embedding varies with the input value: large
sigma separates nearby values, small sigma stays smooth. There is no reason eight datasets
should want the same one.

**Setup.** 8 datasets x 9 arms x **10 seeds = 720 runs**, epochs <= 400, patience 20.
Arms: `none`, `periodic@sigma` for sigma in {0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 1.0}, and
`tabpack@0.6`. Architecture held at the step-3 defaults; **only the embedding changes**.
Sigma is selected on validation, then that arm's test score reported.

| Dataset | Chosen sigma | Gain over sigma = 0.1 |
|---|---|---|
| California Housing | **0.5** | **+2.59%** |
| Covertype | **1.0** | **+0.59%** |
| Jannis | **0.003** | **+0.58%** |
| Adult | **1.0** | **+0.55%** |
| YearPrediction | 0.03 | +0.02% |
| Santander | 0.3 | +0.01% |
| Higgs Small | 0.1 | search kept the old default |
| Facebook Comments | 0.1 | search kept the old default |

**Findings:**
* **4 wins, 0 losses**, pooled +0.73%, p < 1e-6. The chosen values span 0.003 to 1.0 —
  a factor of **333**.
* **PLR at its tuned sigma beats no embedding on 7 of 8**, pooled +2.10%. This is what
  justified dropping `"none"` from the final search space (`--embed-space final`), and it
  also explains why the joint search had only picked `periodic` on five of eight: with
  nine other knobs moving it lacks the power to resolve a sub-1% effect.
* **Caveat (ours, stated):** Covertype's `none` arm hit the 400-epoch cap on 7 of 10 seeds
  while the PLR arms early-stopped, so part of its +3.88% embedding gain is an unconverged
  baseline.
* **Caveat 2 (found later, Step 26):** none of this survives tuning. Forced onto the tuned
  models the swept sigma gained nothing (p = 0.51) and *hurt* Higgs (−0.30%, p = 0.003)
  and Jannis (−0.55%, p = 0.002). **Capacity and embeddings substitute** — a wide enough
  network learns what a well-scaled embedding would have handed it.

### Step 24 — Have we overfitted the validation split? (notebook 24)

Steps 19 and 20 both fit the combination on validation data, and Step 25 then selects
hyperparameters on the same split. That is three layers of reuse, so it was audited
rather than assumed. 5 datasets, 5 seeds, measuring optimism (validation minus test) at
increasing reuse depth, with a cross-fitted variant and PAC-Bayes-style selectivity
pricing.

**Findings:**
1. **Optimism does not grow with reuse depth** on any of the 5 datasets (the rule needed 3
   to call it a problem).
2. **Cross-fitting does not help** — it reduced |optimism| by −1% where >= 30% was needed,
   and cost one significant test loss.
3. **Selectivity pricing** produced non-vacuous bounds on only 2 of 5.
4. **Flagged by the notebook itself:** on California, Jannis and YearPrediction the
   *magnitude* of the optimism is comparable to the size of Step 19's selection gain.
   It does not invalidate those results — they are measured on the test set — but it is
   the honest reason to want the ensemble inside the search loop rather than bolted on
   after it.

### Step 25 — Per-dataset tuning, all eight datasets (`tune_all.py`)

Step 8 tuned Covertype only; everything else still used one configuration designed on
California Housing in notebook 06, while every published number we compare against is
tuned per dataset. This closes that gap, and answers the interim presentation's promise to
find the architecture's ceiling.

**Protocol.** One Optuna study per dataset, workers sharing a journal file, MedianPruner.
**Every trial uses model seed 0**, so trials compare configurations rather than lucky
initialisations. Objective = best **validation** loss; the test set is never seen during
search. `wide=True` and `search_shared=True`.

| Parameter | Range |
|---|---|
| `num_learners` (K) | 2 – 64, log |
| `hidden_dim` | 8 – 512, log |
| `embed_dim` | {16, 32, 64, 128, 256} |
| `depth` | 1 – 3 |
| `feature_frac` | 0.3 – 1.0 |
| `dropout` | 0.0 – 0.3 |
| `lr` | 3e-4 – 3e-3, log |
| `weight_decay` | 1e-6 – 1e-3, log |
| `head_hidden` / `head_depth` | 32 – 512 log / 1 – 2 |
| `embedding_mode` | {none, linear, periodic} (`default` space) |
| `d_embedding` / `n_frequencies` | {4, 8, 16} / {8, 16, 32} |
| `sigma` | 0.01 – 1.0, log (0.003 – 1.0 in the `final` space) |
| `shared` (TabM-style, Step 16) | {False, True} |

Trials per dataset: CA 120, AD 120, CO 120, JA 102, HI 102, SA 60, FB 60, YE 42.
**XGBoost was tuned with the same number of trials on the same splits**, so neither side
of the comparison gets more search effort.

| Dataset | Before | After | Change |
|---|---|---|---|
| California Housing (RMSE ↓) | 0.5404 | **0.4634** | +14.25% |
| Covertype (acc ↑) | 0.9324 | **0.9686** | +3.88% |
| Facebook Comments (RMSE ↓) | 5.9443 | **5.8053** | +2.34% |
| Santander | 0.9147 | **0.9239** | +1.01% |
| Jannis | 0.7195 | **0.7259** | +0.89% |
| Adult | 0.8589 | **0.8637** | +0.56% |
| Higgs Small | 0.7215 | **0.7239** | +0.33% |
| YearPrediction (RMSE ↓) | **8.8293** | 8.8655 | −0.41% |

**7 of 8 improved.** And the structural result: **the search never chose fewer than 6
experts.** It was free to set K = 2 and collapse to something close to a single MLP, and
on no dataset did it.

Configurations and trial counts live in `results/tuning/<KEY>/<arm>/summary.json`.

### Step 26 — The final model: a 2x2 factorial (notebook 28)

Two candidate final changes were on the table — the swept sigma from Step 23 and seed
ensembling. Rather than guess, run both and the interaction.

**Setup.** Arms `tuned`, `tuned_sigma`, `tuned_x3`, `tuned_sigma_x3`; 8 datasets; 5
reported seeds; `N_ENS = 3`; epochs <= 200, patience 20 (matching `tune_all.py` so `tuned`
reproduces exactly). **240 networks trained** (8 keys x 2 configs x 15 model seeds), 160
scores reported. Read the seed structure carefully: each *reported* seed is itself a
3-model ensemble (model seeds `s*100 + j`), so the reported number is a mean over 5
independent repetitions each averaging 3 models.

| Dataset | sigma + 3 seeds | 3 seeds alone | sigma alone |
|---|---|---|---|
| Facebook Comments | **+6.64%** | +5.63% | +1.21% (ns) |
| California Housing | **+4.84%** | +3.95% | +0.69% (ns) |
| YearPrediction | **+1.79%** | +1.79% | +0.08% (ns) |
| Higgs Small | **+0.58%** | +0.61% | **−0.30%** |
| Covertype | **+0.50%** | +0.56% | +0.02% (ns) |
| Jannis | **+0.34%** | +0.80% | **−0.55%** |
| Adult | +0.21% (ns) | +0.11% (ns) | −0.04% (ns) |
| Santander | **+0.09%** | +0.07% (ns) | −0.00% (ns) |

* **`tuned_sigma_x3` vs `tuned`: 7 of 8, 0 losses, 40 of 40 runs, +1.87% pooled,
  p < 1e-5** -> adopted, per the rule written before the run.
* **sigma alone: 0 wins, 2 losses, p = 0.51.**
* **Interaction: +0.048%, p = 0.78** — purely additive.
* Adult is the dataset that misses significance (p = 0.053); that is what "7 of 8" means.

**The ensemble carries everything, and it costs 3x the training, storage and inference.**

### Step 27 — Is Covertype limited by its training budget? (notebook 29)

After tuning, Covertype sat at 0.9686. The obvious follow-up: would a longer budget find
more? Covertype only, 5 seeds, three budgets — `(200 epochs, patience 20)`, `(1500, 20)`,
`(1500, 50)` = **15 runs**.

**Findings:**
* The control reproduced **0.9686 exactly**.
* Best checkpoints land at epochs **56–98 against a 200-epoch cap** — the cap was never
  binding.
* The most generous budget trained 30 epochs longer and found nothing.
* **Verdict: not budget-limited.** The remaining headroom is in the hyperparameter search,
  and the evidence is that the best trial was number **120 of 120** — the search was still
  improving when it stopped.

> This also corrected an earlier inference of ours. The sigma sweep's mean best epoch on
> Covertype was 212 against a 400 cap, which looked like a binding budget — but that was
> the *narrow default* architecture. The tuned configuration converges three times sooner.

---

## 4. PLR embeddings, explained fully

**PLR = Periodic → Linear → ReLU.** Term from Gorishniy, Rubachev & Babenko (2022),
*"On Embeddings for Numerical Features in Tabular Deep Learning"* (arXiv:2203.05556).

For each input feature, instead of using the raw number directly, we compute:

```
1. PERIODIC:  turn the value into sine/cosine waves at LEARNED frequencies
                 v(x) = [sin(2π·c₁·x), ..., cos(2π·c₁·x), ...]
2. LINEAR:    shrink that down to a small vector (per-feature weights)
3. ReLU:      standard non-linearity
```

Every feature gets its **own private** set of frequencies and weights — feature 3 can
never influence feature 7's embedding. That's what breaks rotation-invariance: after a
rotation, "feature 3" is a different mixture of the originals, so these weights no
longer line up with it, and the model's output changes.

**Why periodic waves specifically?** This targets the "irregular functions" property —
trees represent sharp jumps easily (one split = one threshold), plain smooth neural nets
struggle to. A learned high-frequency sine wave can swing sharply around one particular
value of a feature, giving the network cheap access to threshold-like behaviour it
otherwise can't easily represent.

**Verified, not assumed:** `embeddings.py`'s own tests confirm (a) only the intended
feature's embedding moves when that feature changes, (b) rotated input produces a
genuinely different embedding, and (c) the periodic version reacts ~10x more sharply to
small input changes than the plain linear version.

---

## 5. How to run things

See `sync_to_server.sh` (parent SRP/ folder) for laptop→GPU-server syncing, and the
comments at the top of `07_v4_vs_v1_gpu.ipynb` for environment-variable overrides
(`SRP_SUBSAMPLE`, `SRP_SEEDS`, `SRP_JOBS`, etc.) that let you smoke-test before a long run.

**Golden rule:** always copy a finished notebook's results back from the server BEFORE
syncing new code to it — `--inplace` execution overwrites the notebook file itself.

**Per-dataset tuning** (§3 Step 25). `--embed-space default` reproduces the completed
run; `final` applies what notebook 23 measured afterwards (sigma down to 0.003, `none`
dropped):

```
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python3 tune_all.py --embed-space default --out results/tuning
```

The thread limits are not optional on the 48-core server: without them every worker
spawns its own BLAS pool and the run slows down by an order of magnitude.

**The presentation's figures** are generated outside this folder, each with a self-check
that refuses to finish if a drawn number disagrees with its source:

```
cd ..
python3 figv2/make_charts.py        # 40 value checks against the notebooks and CSVs
python3 figv2/make_architecture.py  # 7 constants checked against default_ens()
```

---

## 6. Final results, as presented

The numbers in `../alternate2_final_presentation.pdf`. "Ours" is the Step 26 model: the
per-dataset tuned configuration, averaged over 3 seeds.

| Dataset | Ours | Our XGBoost | Best published NN | which |
|---|---|---|---|---|
| California Housing (RMSE ↓) | 0.4412 | **0.4328** | 0.4590 | FT-Transformer |
| Adult (acc ↑) | 0.8657 | **0.8739** | 0.8590 | FT-Transformer |
| Jannis | **0.7317** | 0.7233 | 0.7320 | FT-Transformer |
| Higgs Small | 0.7267 | 0.7255 | **0.7290** | FT-Transformer |
| YearPrediction (RMSE ↓) | **8.7253** | 8.8647 | 8.7840 | NODE |
| Covertype | **0.9734** | 0.9689 | 0.9700 | FT-Transformer |
| Facebook Comments (RMSE ↓) | 5.4525 | **5.4016** | 5.5250 | MLP-PLR |
| Santander | **0.9247** | 0.9235 | 0.9240 | MLP-PLR |

* Ahead on **5 of 8** against our own XGBoost, **6 of 8** against the best published
  network. Before ensembling it was 2 of 8 on both.
* The two losses to the published network are Jannis by 0.0003 and Higgs by 0.0023.
* **Pipeline sanity check:** our XGBoost scores 0.4328 on California where the published
  XGBoost scores 0.4327, and matches within 0.002 on all eight. The pipelines agree.

**Protocol, read from each paper's own LaTeX source:**

| | Benchmark | Seeds | Tuning trials | Shares our splits |
|---|---|---|---|---|
| **Ours** | 8 datasets, RTDL splits | **5** | 40–120 | — |
| RTDL (2021) | its own 11 | 15 | 100 / 50 | 6 of 8 |
| TabR (2024) | 10 own + 28 Grinsztajn | 15 | 100 / 50 | 4 of 8 |
| TabM (2025) | TabR's 38 + 8 TabReD | 15 | 100 / 50 | 4 of 8 |
| TabPFN-2.5 | TabArena, 51 | — | training-free | none |

* **Our one real protocol weakness is seeds: 5 against 15.**
* **Not a weakness:** search budget. We ran as many trials or more on five of the six
  comparable datasets, including 120 against 50 on Covertype. Only YearPrediction got
  less (42 against 50).
* **TabPFN is not a fair comparison and is not counted.** TabPFN v1 was built for at most
  1,000 training rows, 100 purely numerical features and 10 classes, classification only.
  Our smallest dataset has 13,209 training rows; three of ours are regression.

---

## 7. Open threads / what's next

**Resolved since the last revision of this file** (kept so nobody re-opens them):

| Thread | Outcome |
|---|---|
| Per-dataset tuning beyond Covertype | **Done** — all 8, Step 25. 7 of 8 improved. |
| Causal / bidirectional attention | **Closed** — at matched size it wins 1 of 4 (Step 14). |
| Build PMA / set-attention pooling | **Superseded** — Step 14 closed the attention line before this was built. Still unbuilt, now a lower priority than the threads below. |
| Does bagging prevent collapse? | **Measured** — slightly, and the experts never collapse anyway (Step 15). |
| TabM-style weight sharing | **Resolved as a crossover** — now a searched hyperparameter (Steps 16, 25). |
| Muon optimizer | **Rejected** — +0.30% median at 4.3x the epoch cost (Step 21). |
| Is one global sigma right? | **No** — it is per-dataset on the narrow model, and irrelevant once tuned (Steps 23, 26). |
| Is Covertype budget-limited? | **No** — it is search-limited (Step 27). |

**Still open, in priority order:**

* **Re-tune with the ensemble inside the search loop.** This is the biggest one. The
  project's best *scientific* result (selection beats averaging, Step 19) lives on an
  independently-trained pool, and its best *score* (Step 26) lives on a jointly-trained
  tuned model. They have never been combined. Every hyperparameter was chosen for a
  single model and then an ensemble was bolted on afterwards.
* **Separate prediction heads per expert.** The `*_select` arms carry one head each and
  the jointly-trained arms share one; the two differences have never been isolated from
  the coupling difference.
* **Match the published 15-seed protocol.** The only axis on which our comparison to
  TabM/TabR is genuinely weaker than theirs. Purely a compute question.
* **Is the greedy subset stable across seeds?** We know it keeps a consistent *number*
  of experts (typically 3–5 of 16) but never checked whether it keeps the *same* ones.
  Cheap to run, and it would say whether selection is finding structure or noise.
* **Covertype's remaining headroom.** Step 27 localised it to the hyperparameter search,
  and the search's best trial was its last — so the next move is simply more trials, or a
  better-shaped space, not more epochs.
* **The validation-reuse flag.** Notebook 24 found no drift with reuse depth, but on three
  datasets the optimism magnitude is comparable to the selection gain (Step 24). Folding
  selection into the search loop would resolve this and the first thread together.
* **More datasets.** ALOI, Helena, Epsilon, Yahoo and Microsoft are already in the
  downloaded `benchmarks_rtdl` archive on the GPU server, just not extracted into
  `data/benchmarks_rtdl/`.
