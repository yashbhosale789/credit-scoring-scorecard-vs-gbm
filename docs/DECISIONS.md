# Decisions: credit-scoring-scorecard-vs-gbm

| Topic | Decision or open question |
|---|---|
| Binning tool | optbinning, or manual if a custom rule is needed. |
| Points scale | 600 points base, 20 points to double the odds, as in the plan. |
| IV cut-off | Set in Phase 3 and record why. |
| Hold-out split | Drop the row ID and exact duplicate rows, then hold out 20% (the usual size, about 2,000 defaults), stratified because defaults are rare, seed 42. Leaves 119,512 training rows (default rate 6.70%). Dedup stops rows identical including the outcome landing on both sides; some may be distinct applicants. |
| Age < 18 | Set to missing. Not a valid applicant age; 1 training row (minimum 0). Ages over 90 (390 rows) are kept: unusual but possible. |
| Late-payment codes >= 96 | Set to missing in all three late-payment columns. 170 training rows (4 with 96, 166 with 98), always in all three at once; the next largest value is 17, so they look like codes. Their default rate is 62.9% against 6.6%: blanking loses this signal unless Phase 2 keeps a missing indicator. |
| Utilisation > 10 | Set to missing. 190 training rows, median 1997, max 50708; default rate 5.3%, against 39.6% for 1-2 and 25.0% for 2-10 (only 100 rows). Probably a different scale or an error (inference). Values from 1 to 10 are kept. |
| DebtRatio, income missing or <= 1 | Set to missing. Median is 1197 (income missing, 23,429 rows) and 781 (income <= 1, 1,765 rows), against 0.29 when income > 1. It looks like a debt amount rather than a ratio (inference). |
| Missing values | Keep the rows; impute inside the Pipeline, with missing indicators, in Phase 2. MonthlyIncome is missing in 19.6% of training rows (default rate 5.5% vs 7.0% when present), NumberOfDependents in 2.6% (4.6% vs 6.8%), so missingness carries some signal. |
| Baseline pipeline | StandardScaler, then median SimpleImputer with missing indicators, then LogisticRegression (default L2, max_iter 1000), all fitted inside each fold. Scaling comes before imputing so the indicators stay 0/1. The indicators keep the signal from the blanked late-payment codes. No class weights: they would distort the predicted probabilities, which must stay usable for calibration (checked in Phase 5). |
| Log transform | Not in the official baseline, because Phase 2 asks for raw features (the original columns after Phase 1 cleaning, not WoE). The log1p variant scores AUC 0.8550, KS 0.5509, Brier 0.0504 against 0.8521, 0.5479, 0.0511; AUC and Brier are better in all 5 folds, KS is mixed. |
| KS definition | Two-sided: the largest absolute gap between the two score CDFs. |
