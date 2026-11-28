# credit-scoring-scorecard-vs-gbm

> **Result:** Tuned XGBoost scores AUC 0.865 and KS 0.572 against 0.859 and 0.561 for the WoE scorecard (5-fold CV on the training rows; both models' settings were chosen on these folds, so both scores are slightly optimistic).

Status: XGBoost. Plan: [docs/PLAN.md](docs/PLAN.md). Docs: [docs/README.md](docs/README.md).

## Problem

A lender must decide whom to approve. The model predicts serious delinquency (90 days past due or worse) within two years, `SeriousDlqin2yrs` in [Give Me Some Credit](data/README.md). Scorecards are easy to explain and boosted trees can rank better. This project measures how much is gained and what explanation is lost.

## Evaluation

Stratified 5-fold CV plus a stratified hold-out. Metrics: AUC, KS, Gini (ranking), Brier score and a calibration plot (probability quality). Decision view: approval rate against bad rate by cut-off.

**Success:** the scorecard and XGBoost are compared on the same split with calibration, and this README states which one to ship and why.

## Results

| Model or method | AUC | KS | Gini | Brier |
|---|---|---|---|---|
| No-skill | 0.500 | 0.000 | 0.000 | 0.0625 |
| Logistic regression, cleaned columns (baseline) | 0.852 | 0.548 | 0.704 | 0.0511 |
| WoE scorecard | 0.859 | 0.561 | 0.717 | 0.0504 |
| XGBoost (unconstrained) | 0.865 | 0.572 | 0.731 | 0.0493 |

No-skill, baseline, scorecard and XGBoost figures are 5-fold CV means on the training rows ([notebooks/02_baseline.ipynb](notebooks/02_baseline.ipynb), [notebooks/03_modeling.ipynb](notebooks/03_modeling.ipynb)); the hold-out has not been used for fitting or scoring.

Figures go here from `reports/figures/`.

## How to reproduce

Get the data first ([data/README.md](data/README.md)), then:

```
pip install -r requirements.txt
python -m src.train
python -m src.evaluate
```

## Approach

Data, features, validation, models. TBD.

## Key findings and limitations

TBD. Include the leakage check from [docs/VALIDATION.md](docs/VALIDATION.md).

## Next steps

TBD.
