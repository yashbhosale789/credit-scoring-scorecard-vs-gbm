# credit-scoring-scorecard-vs-gbm

> **Result (placeholder, not measured yet):** Scorecard vs XGBoost: AUC, KS and the interpretability trade-off.

Status: not started. Plan: [docs/PLAN.md](docs/PLAN.md). Docs: [docs/README.md](docs/README.md).

## Business framing

A lender must decide whom to approve. Scorecards are easy to explain and boosted trees can rank better. This project measures how much is gained and what explanation is lost.

## Results

| Model or method | Main metric | Lift over baseline |
|---|---|---|
| Baseline: No-skill (AUC 0.5), then logistic regression on raw features. | TBD | - |
| Final | TBD | TBD |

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
