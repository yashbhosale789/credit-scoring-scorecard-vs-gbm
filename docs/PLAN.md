# Plan: credit-scoring-scorecard-vs-gbm

**Goal:** fill in this headline honestly: Scorecard vs XGBoost: AUC, KS and the interpretability trade-off.

**Priority:** High. **Pinned:** yes. **Hours:** 12-14. **Target dates:** 24 Nov 2026 - 1 Dec 2026, one phase a day.

**How to work:** one new concept per session. Review each phase for correctness, leakage and evaluation mistakes before moving on.

Read [VALIDATION.md](VALIDATION.md) before Phase 1. Open choices are in [DECISIONS.md](DECISIONS.md).

Tests marked `skip` in `tests/test_core.py` define what a function must do. Remove the marker when you reach the phase it names.

## Phase 0: Set up

- [x] Create a virtual environment and `pip install -r requirements.txt`
- [x] Download the data ([data/README.md](../data/README.md))
- [x] Run `ruff check .` and `python -m pytest`: smoke tests pass, core tests skip
- [x] Read the README draft and correct the problem, metric and success criteria

## Phase 1: EDA

**Concept:** Missing values and outliers  
**Files:** `notebooks/01_eda.ipynb`

- [x] First, split off the hold-out and do not look at it again.
- [x] Report the default rate.
- [x] Check missing values.
- [x] Inspect outliers such as age and debt ratio.

**Done when:** Cleaning rules written in DECISIONS.md.

## Phase 2: Baseline

**Concept:** Logistic regression on raw features  
**Files:** `notebooks/02_baseline.ipynb`

- [x] Fit inside a Pipeline.
- [x] Log AUC, KS and Brier.

**Done when:** First row in EXPERIMENTS.md.

## Phase 3: Scorecard

**Concept:** WoE, IV and points scaling  
**Files:** `src/features.py`, `src/train.py`, `notebooks/03_modeling.ipynb`

- [x] Bin features on training rows.
- [x] Drop low-IV features.
- [x] Fit logistic regression on WoE values.
- [x] Scale to points.

**Done when:** WoE test passes and a points table is saved.  
**Watch for:** Binning on all data.

## Phase 4: XGBoost

**Concept:** Boosting and monotonic constraints  
**Files:** `src/train.py`

- [x] Light tuning.
- [x] Try monotonic constraints and note the cost.

**Done when:** Both models run from `python -m src.train`.

## Phase 5: Comparison

**Concept:** KS, Gini, Brier, Platt vs isotonic  
**Files:** `src/evaluate.py`, `reports/figures/`

- [x] Implement `ks_statistic`.
- [x] Compare both models.
- [x] Calibrate with Platt and isotonic, fitted off the training folds.

**Done when:** KS test passes and a comparison table exists.  
**Watch for:** Calibrating on the test set.

## Phase 6: Decision view

**Concept:** Cut-offs  
**Files:** `notebooks/03_modeling.ipynb`

- [x] Plot approval rate against bad rate by cut-off.

**Done when:** Figure saved with a recommended cut-off.

## Phase 7: Explain

**Concept:** SHAP vs points  
**Files:** `reports/figures/`

- [x] SHAP summary for XGBoost.
- [x] Compare with scorecard contributions for the same applicants.

**Done when:** Written comparison in the README.

## Finish

- [ ] Dumb baseline reported, with lift over it
- [ ] Leakage check stated in the README
- [ ] Seeds fixed, requirements pinned, no data in git
- [ ] CI passes and no `skip` markers remain for finished work
- [ ] Colab badge or small Streamlit demo
- [ ] README polished (cap about 2 hours)
