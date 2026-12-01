# Validation: credit-scoring-scorecard-vs-gbm

## Split

Stratified 5-fold CV plus a stratified hold-out. LendingClub stretch only: out-of-time split by issue date.

## Leakage check

Tick each once verified:

- [x] WoE bins and IV are fitted on training rows only.
- LendingClub: drop post-origination columns. Not applicable, the dataset was not used.
- [x] Imputation statistics come from training rows only.

## Metric

AUC, KS, Gini, Brier score and a calibration plot. Decision view: approval rate vs bad rate.

## Baseline

No-skill (AUC 0.5), then logistic regression on raw features.

## Success criteria

Both models are compared on the same split with calibration, and the README states which you would ship and why.

## Common mistakes

- Fitting WoE bins on all data before the split.
- Post-origination columns leaking the outcome.
- Reporting AUC without calibration.
