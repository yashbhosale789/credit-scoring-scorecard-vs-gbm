# credit-scoring-scorecard-vs-gbm

> **Result (placeholder, not measured yet):** Scorecard vs XGBoost: AUC, KS and the interpretability trade-off.

Status: setup. Plan: [docs/PLAN.md](docs/PLAN.md). Docs: [docs/README.md](docs/README.md).

## Problem

A lender must decide whom to approve. The model predicts serious delinquency (90 days past due or worse) within two years, `SeriousDlqin2yrs` in [Give Me Some Credit](data/README.md). Scorecards are easy to explain and boosted trees can rank better. This project measures how much is gained and what explanation is lost.

## Evaluation

Stratified 5-fold CV plus a stratified hold-out. Metrics: AUC, KS, Gini (ranking), Brier score and a calibration plot (probability quality). Decision view: approval rate against bad rate by cut-off.

**Success:** the scorecard and XGBoost are compared on the same split with calibration, and this README states which one to ship and why.

## Results

| Model or method | AUC | KS | Gini | Brier |
|---|---|---|---|---|
| No-skill | 0.5 | TBD | TBD | TBD |
| Logistic regression, raw features (baseline) | TBD | TBD | TBD | TBD |
| WoE scorecard | TBD | TBD | TBD | TBD |
| XGBoost | TBD | TBD | TBD | TBD |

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
