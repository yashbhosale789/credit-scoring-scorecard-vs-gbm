# Experiment log: credit-scoring-scorecard-vs-gbm

One row per run. Record failures too.

| Date | Phase | Model or method | Split | Seed | Main metric | Notes |
|---|---|---|---|---|---|---|
| 2026-12-24 | 2 | No-skill (predicts the training-fold default rate) | 5-fold CV, training rows | 42 | AUC 0.5000 +/- 0.0000 | KS 0.0000 +/- 0.0000, Brier 0.0625 +/- 0.0000. |
| 2026-12-24 | 2 | Logistic regression, raw features (baseline) | 5-fold CV, training rows | 42 | AUC 0.8521 +/- 0.0026 | KS 0.5479 +/- 0.0102, Brier 0.0511 +/- 0.0004. Official baseline. |
| 2026-12-24 | 2 | Logistic regression, log1p features (variant) | 5-fold CV, training rows | 42 | AUC 0.8550 +/- 0.0020 | KS 0.5509 +/- 0.0061, Brier 0.0504 +/- 0.0004. AUC and Brier better than baseline in all 5 folds, KS in 3 of 5. Comparison only. |
| 2026-12-25 | 3 | WoE scorecard, 2% pre-bins (auto trend) | 5-fold CV, training rows | 42 | AUC 0.8586 +/- 0.0017 | KS 0.5609 +/- 0.0069, Brier 0.0504 +/- 0.0003. All coefficients negative. Pre-bin size chosen from CV, so slightly optimistic. MonthlyIncome binned to a single split and dropped in 2 of 5 folds. |
| 2026-12-25 | 3 | WoE scorecard, 5% pre-bins (library default), failure | 5-fold CV, training rows | 42 | AUC 0.8506 +/- 0.0024 | KS 0.5481 +/- 0.0073, Brier 0.0513 +/- 0.0002. Wrong sign: 60-89 days late gets no split and a positive coefficient, on all rows and in every fold. Rejected. |
| 2026-12-25 | 3 | WoE scorecard, 2% pre-bins, monotonic (auto_asc_desc) | 5-fold CV, training rows | 42 | AUC 0.8563 +/- 0.0015 | KS 0.5589 +/- 0.0064, Brier 0.0505 +/- 0.0003. MonthlyIncome +0.004 (wrong sign) in one fold, dropped in another. NumberRealEstateLoansOrLines dropped everywhere (IV about 0.010). Comparison only. |
| 2026-12-25 | 4 | XGBoost, depth 3, min_child_weight 50, 300 trees, learning rate 0.05 | 5-fold CV, training rows | 42 | AUC 0.8653 +/- 0.0019 | KS 0.5720 +/- 0.0060, Brier 0.0493 +/- 0.0003. Better than the scorecard on AUC, KS and Brier in all 5 folds. Chosen from 6 settings (max_depth 2,3,4 x min_child_weight 1,50; mean AUC 0.8638 to 0.8657) on these folds, so slightly optimistic. |
| 2026-12-25 | 4 | XGBoost, library defaults, failure | 5-fold CV, training rows | 42 | AUC 0.8545 +/- 0.0019 | KS 0.5577 +/- 0.0093, Brier 0.0510 +/- 0.0003. Mean AUC, KS and Brier all worse than the scorecard. Rejected. |
| 2026-12-25 | 4 | XGBoost, late counts constrained | 5-fold CV, training rows | 42 | AUC 0.8646 +/- 0.0019 | KS 0.5707 +/- 0.0068, Brier 0.0494 +/- 0.0004. Against unconstrained: AUC and Brier worse in all 5 folds, KS in 4. Same hyperparameters. Comparison only. |
| 2026-12-25 | 4 | XGBoost, five columns constrained | 5-fold CV, training rows | 42 | AUC 0.8626 +/- 0.0022 | KS 0.5683 +/- 0.0071, Brier 0.0496 +/- 0.0003. Against unconstrained: all three worse in all 5 folds; against the scorecard: all three better in all 5. Same hyperparameters. Variant, not the model carried forward. |
