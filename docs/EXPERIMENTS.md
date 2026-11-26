# Experiment log: credit-scoring-scorecard-vs-gbm

One row per run. Record failures too.

| Date | Phase | Model or method | Split | Seed | Main metric | Notes |
|---|---|---|---|---|---|---|
| 2026-12-24 | 2 | No-skill (predicts the training-fold default rate) | 5-fold CV, training rows | 42 | AUC 0.5000 +/- 0.0000 | KS 0.0000 +/- 0.0000, Brier 0.0625 +/- 0.0000. |
| 2026-12-24 | 2 | Logistic regression, raw features (baseline) | 5-fold CV, training rows | 42 | AUC 0.8521 +/- 0.0026 | KS 0.5479 +/- 0.0102, Brier 0.0511 +/- 0.0004. Official baseline. |
| 2026-12-24 | 2 | Logistic regression, log1p features (variant) | 5-fold CV, training rows | 42 | AUC 0.8550 +/- 0.0020 | KS 0.5509 +/- 0.0061, Brier 0.0504 +/- 0.0004. AUC and Brier better than baseline in all 5 folds, KS in 3 of 5. Comparison only. |
