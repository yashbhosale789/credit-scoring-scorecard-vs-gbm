"""Fit the scorecard and XGBoost."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 42


def folds() -> StratifiedKFold:
    """5-fold stratified CV, shuffled with SEED."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def baseline(log: bool = False) -> Pipeline:
    """Logistic-regression baseline on already-cleaned features."""
    prefix = (
        [FunctionTransformer(np.log1p, feature_names_out="one-to-one")] if log else []
    )
    return make_pipeline(
        *prefix,
        StandardScaler(),
        SimpleImputer(strategy="median", add_indicator=True),
        LogisticRegression(max_iter=1000),
    )


def main() -> None:
    """Entry point for `python -m ...`."""
    raise NotImplementedError("Write this in Phase 3 of docs/PLAN.md")


if __name__ == "__main__":
    main()
