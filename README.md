# credit-scoring-scorecard-vs-gbm

> **Result:** Tuned XGBoost scores AUC 0.865 and KS 0.572 against 0.859 and 0.561 for the WoE scorecard (5-fold CV on the training rows; both models' settings were chosen on these folds, so both scores are slightly optimistic).

Status: comparison and calibration. Plan: [docs/PLAN.md](docs/PLAN.md). Docs: [docs/README.md](docs/README.md).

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

Calibration, raw and calibrated (5-fold CV means on the training rows, from `python -m src.evaluate`, saved in [reports/comparison.csv](reports/comparison.csv)). "Folds won" counts folds with a lower Brier score than the same model uncalibrated.

| Model | Calibration | AUC | KS | Gini | Brier | Folds won |
|---|---|---|---|---|---|---|
| WoE scorecard | none | 0.8586 | 0.5609 | 0.7172 | 0.050432 | - |
| WoE scorecard | sigmoid | 0.8586 | 0.5609 | 0.7172 | 0.050422 | 5/5 |
| WoE scorecard | isotonic | 0.8584 | 0.5591 | 0.7169 | 0.049975 | 5/5 |
| XGBoost | none | 0.8653 | 0.5720 | 0.7306 | 0.049270 | - |
| XGBoost | sigmoid | 0.8653 | 0.5720 | 0.7306 | 0.049276 | 0/5 |
| XGBoost | isotonic | 0.8650 | 0.5707 | 0.7299 | 0.049251 | 3/5 |

![Calibration plot: observed against predicted default rate for both models, raw and calibrated](reports/figures/calibration.png)

Only isotonic on the scorecard lowers Brier materially, and it costs a little ranking. Sigmoid on the scorecard wins all 5 folds by about 0.00001, and XGBoost gains essentially nothing. In the plot (log axes, out-of-fold predictions pooled), both uncalibrated models over-predict risk in the low-risk bins, the scorecard more than XGBoost. Calibrated probabilities are a separate variant: the points table stays tied to the uncalibrated scorecard.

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
