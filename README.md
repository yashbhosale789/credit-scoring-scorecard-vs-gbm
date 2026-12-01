# credit-scoring-scorecard-vs-gbm

> **Result:** Tuned XGBoost scores AUC 0.865 and KS 0.572 against 0.859 and 0.561 for the WoE scorecard (5-fold CV on the training rows; both models' settings were chosen on these folds, so both scores are slightly optimistic).

**Ship:** the WoE scorecard, with blank or unusable inputs going to manual review ([why](#which-model-to-ship)).

Status: complete. Plan: [docs/PLAN.md](docs/PLAN.md). Docs: [docs/README.md](docs/README.md).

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

No-skill, baseline, scorecard and XGBoost figures are 5-fold CV means on the training rows ([notebooks/02_baseline.ipynb](notebooks/02_baseline.ipynb), [notebooks/03_modeling.ipynb](notebooks/03_modeling.ipynb)); none of them uses the hold-out.

Hold-out (29,879 rows, 2,002 defaults), scored once after the cut-off was fixed, with both models fitted on all training rows. Brackets are 95% bootstrap intervals. From `python -m src.holdout`, saved in [reports/holdout.csv](reports/holdout.csv).

| Model | AUC | KS | Brier | Approves at 554 | Bad rate at 554 |
|---|---|---|---|---|---|
| WoE scorecard | 0.858 (0.849 to 0.867) | 0.569 | 0.0503 | 82.12% | 2.53% |
| XGBoost | 0.865 (0.856 to 0.873) | 0.582 | 0.0487 | 80.88% | 2.31% |

XGBoost's AUC is 0.0067 higher (0.0048 to 0.0086). Both models score close to their CV figures.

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

## Decision view

Recommended cut-off: **554 points**, assuming one default costs as much as 10 good loans earn (an assumption, not a figure from the data). Approve at or above it. 5-fold mean +/- sample std, each row scored by a model fitted without it ([notebooks/03_modeling.ipynb](notebooks/03_modeling.ipynb), section 13):

| Model | Approval rate | Bad rate among approved |
|---|---|---|
| WoE scorecard | 82.76% +/- 0.50% | 2.63% +/- 0.06% |
| XGBoost | 81.61% +/- 0.28% | 2.43% +/- 0.03% |

![Bad rate against approval rate for both models, with the cut-off of 554 marked](reports/figures/cutoff.png)

Approving everyone gives a bad rate of 6.70%. The two models approve different shares at the same cut-off, so compare the curves at equal approval, not the two rows alone. These rates describe this dataset only and are slightly optimistic, since both models' settings were chosen on these folds. Leaving income blank can raise a scorecard score by about 25 points, enough to flip a decision near the cut-off.

## Explanation comparison

What each column adds to or takes from a score, in points relative to the average applicant (positive = safer): the scorecard's own integer points against XGBoost's SHAP values (`TreeExplainer`, tree-path) converted to the same scale. Both models are fitted on all training rows, and the rows explained are those same 119,512 rows (in-sample). SHAP describes what the model does with its inputs, not what causes default. The three late-payment columns overlap, so how points split between them should not be read as separate effects. All figures here are from `python -m src.explain`.

Mean absolute points per column, and the correlation between the two models' points across applicants ([reports/contributions.csv](reports/contributions.csv)). The scorecard dropped no column on this data.

| Column | WoE scorecard | XGBoost | Correlation |
|---|---|---|---|
| RevolvingUtilizationOfUnsecuredLines | 15.2 | 19.3 | 0.98 |
| NumberOfTime30-59DaysPastDueNotWorse | 6.9 | 8.0 | 0.97 |
| age | 5.8 | 6.7 | 0.95 |
| NumberOfTimes90DaysLate | 4.2 | 5.2 | 0.98 |
| NumberOfOpenCreditLinesAndLoans | 1.1 | 3.9 | 0.09 |
| DebtRatio | 5.1 | 3.3 | 0.88 |
| NumberOfTime60-89DaysPastDueNotWorse | 2.5 | 3.0 | 0.97 |
| NumberRealEstateLoansOrLines | 4.0 | 2.5 | 0.85 |
| MonthlyIncome | 0.7 | 2.1 | 0.63 |
| NumberOfDependents | 0.9 | 0.6 | 0.62 |

The correlation is 0.95 to 0.98 for utilisation, age and the three late-payment columns, 0.88 for DebtRatio, and lowest, 0.09, for the number of open credit lines. For the 90-days-late column, every applicant with exactly one such late payment gets -37.8 points on the scorecard (relative to the average applicant, not to having none); in XGBoost the figure varies between them, from -57.0 (1st percentile) to -30.7 (99th), median -42.2.

![SHAP summary for XGBoost: points per column for a sample of applicants, positive is safer](reports/figures/shap_summary.png)

**Top reason for a decline.** Take each model's costliest column for an applicant. At 554, in-sample, the scorecard declines 20,837 rows, XGBoost 22,109 and both 19,099. Among those declined by both, the two name the same column 89.9% of the time, against 35.5% expected by chance from how often each model names each column. As a check on the SHAP method, on a seeded sample of 2,000 training rows (323 declined by both) the match is 92.3% with tree-path SHAP and 88.9% with interventional SHAP (100 background rows), with chance levels of 34.5% and 31.8%.

![Points per column for one typical applicant declined by both models, by the scorecard only and by XGBoost only, positive is safer](reports/figures/applicants.png)

Each panel is one applicant, the one closest to the average contributions of the group, so it illustrates the group and does not summarise it.

## Which model to ship

**The WoE scorecard, with XGBoost kept as a challenger.** This is a judgement under the assumption that one default costs 10 good loans, not a result the data settles.

- **What XGBoost buys.** At 554, counting +1 for each good loan approved and -10 for each default, the 5-fold rates give about 0.588 per applicant for the scorecard and 0.598 for XGBoost; the hold-out rates give 0.593 and 0.603. That is about 10 good loans' earnings per 1,000 applicants, before the manual review below.
- **What it costs.** The scorecard is a table of integer points that can be read, audited and scored by hand. XGBoost needs SHAP to explain a decision, its penalty for the same late payment varies between applicants, and it is not constrained to move in the expected direction.
- **Condition.** A blank can earn more points than a stated value, so a passing application with any blank or unusable value goes to manual review. On the training rows, with the scorecard fitted on all of them, that is 22.85% of approvals, a large queue (their bad rate is 2.04%). The 0.588 above holds only if reviewers approve that whole queue, and it leaves out the cost of reviewing: about 0.146 of it (146 good loans per 1,000 applicants, in-sample) depends on what reviewers decide, far more than the gap between the models. Requiring income up front would shrink it; that was not measured. Whether XGBoost has the same weakness was not checked.

If the extra 10 good loans per 1,000 matter more than a readable table, ship XGBoost.

## Demo

```
pip install -r requirements.txt
streamlit run app.py
```

Scores one applicant from [reports/scorecard_points.csv](reports/scorecard_points.csv) and applies the rule above. It needs no data or model file.

## How to reproduce

Get the data first ([data/README.md](data/README.md)), then:

```
pip install -r requirements.txt
python -m src.train
python -m src.evaluate
python -m src.explain
python -m pytest
```

`python -m src.holdout` reproduces the hold-out table. It was scored once; do not tune anything against it.

## Approach

- **Data.** Give Me Some Credit. After dropping duplicate rows, 20% is held out (stratified, seed 42), leaving 119,512 training rows with a 6.70% default rate.
- **Cleaning.** Fixed rules that set implausible values to missing ([docs/DECISIONS.md](docs/DECISIONS.md)). No row is dropped from the training set by these rules.
- **Scorecard.** Weight-of-evidence bins, logistic regression, then points: 600 is 50:1 good to bad odds and 20 points double the odds.
- **XGBoost.** 300 trees of depth 3, settings picked from a 6-point grid.
- **Validation.** Stratified 5-fold CV for every choice; the hold-out was scored once at the end.

Lift over the dumb baselines, 5-fold CV:

| Model | AUC above no-skill | AUC above logistic regression | Brier below no-skill |
|---|---|---|---|
| WoE scorecard | +0.359 | +0.0065 | 19% |
| XGBoost | +0.365 | +0.0132 | 21% |

A logistic regression on log-transformed columns reached AUC 0.8550, so part of the scorecard's lift over the plain baseline comes from handling skew.

## Key findings and limitations

- XGBoost ranks slightly better: hold-out AUC 0.865 against 0.858.
- Both rely most on revolving utilisation, and usually give the same top reason for a decline.
- Blank income can raise a scorecard score enough to flip a decline, hence the manual review rule.

**Leakage check.** The hold-out was split off before any analysis. WoE bins, IV and imputation values are learned from the rows a model is fitted on, inside each fold, and tests in `tests/test_core.py` check this. The cleaning thresholds were set by looking at all training rows, and model settings were chosen on the same folds that report them, so CV figures are slightly optimistic. LendingClub was not used.

**Limitations**

- One dataset, with no dates, so there is no out-of-time test.
- The 10:1 cost is assumed.
- Only applicants who were given credit have outcomes; rejected applicants are not represented.
- No fairness review. Age is a model input, which many lenders may not use or may use only under rules.
- Probabilities are uncalibrated at the cut-off and over-predict risk in the low-risk bins.

## Next steps

- Re-estimate the cut-off from real loss and margin figures.
- Test on a later time period.
- Require stated income, then measure the manual review queue again.
- Review the model for fairness before any real use.
