"""Fit the scorecard and XGBoost."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from src.evaluate import ks_statistic
from src.features import WoeEncoder, bin_labels, clean, split

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "cs-training.csv"
POINTS_PATH = ROOT / "reports" / "scorecard_points.csv"
# 600 points = 50:1 good:bad odds, +20 doubles the odds
FACTOR = 20 / np.log(2)
OFFSET = 600 - FACTOR * np.log(50)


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


def scorecard(**encoder_params) -> Pipeline:
    """WoE encoding, then logistic regression."""
    return make_pipeline(
        WoeEncoder(**encoder_params), LogisticRegression(max_iter=1000)
    )


MONOTONE: dict[str, int] = {
    "NumberOfTime30-59DaysPastDueNotWorse": 1,
    "NumberOfTime60-89DaysPastDueNotWorse": 1,
    "NumberOfTimes90DaysLate": 1,
    "RevolvingUtilizationOfUnsecuredLines": 1,
    "age": -1,
}


def boosted(**params) -> XGBClassifier:
    """Lightly tuned XGBoost on already-cleaned features; pass monotone_constraints=MONOTONE to constrain."""
    defaults = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 3,
        "min_child_weight": 50,
        "random_state": SEED,
    }
    return XGBClassifier(**{**defaults, **params})


def to_score(p) -> np.ndarray:
    """Unrounded score of each probability of default `p`; higher is safer."""
    p = np.asarray(p, dtype=float)
    return OFFSET + FACTOR * np.log((1 - p) / p)


def cutoff_score(cost) -> int:
    """Lowest whole score to approve when one default costs as much as `cost` good loans earn."""
    if not cost > 0:
        raise ValueError(f"cost must be positive, got {cost}")
    # rounded first: an exact 600 must not become 601 through float noise
    return int(np.ceil(np.round(OFFSET + FACTOR * np.log(cost), 9)))


def _points(model: Pipeline, woe, coef):
    """Integer points on the 600 = 50:1, +20 doubles the odds scale; intercept and offset are shared out."""
    n = len(model[0].features_)
    return np.rint(
        -(woe * coef + model[-1].intercept_[0] / n) * FACTOR + OFFSET / n
    ).astype(int)


def points_table(model: Pipeline) -> pd.DataFrame:
    """Every bin of every kept feature with its WoE and points, plus a "Missing" row."""
    encoder, tables = model[0], []
    for name, coef in zip(encoder.features_, model[-1].coef_[0]):
        woe = encoder.woe_[name]
        bins = [*bin_labels(encoder.splits_[name]), "Missing"]
        values = np.array([woe.get(b, 0.0) for b in bins])
        points = _points(model, values, coef)
        tables.append(
            pd.DataFrame(
                {"feature": name, "bin": bins, "woe": values, "points": points}
            )
        )
    return pd.concat(tables, ignore_index=True)


def score_points(model: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Points per row and kept feature (a row's score is their sum); unseen bins get neutral points."""
    return _points(model, model[0].transform(X), model[-1].coef_[0])


def out_of_fold_points(model: Pipeline, X, y, cv) -> np.ndarray:
    """Each row's scorecard points from a clone of `model` fitted without that row, in row order."""
    points = np.empty(len(X), dtype=int)
    for fit_rows, test_rows in cv.split(X, y):
        fitted = clone(model).fit(X.iloc[fit_rows], y.iloc[fit_rows])
        points[test_rows] = score_points(fitted, X.iloc[test_rows]).sum(axis=1)
    return points


def main() -> None:
    """Write the scorecard points table and print 5-fold CV metrics for the scorecard and XGBoost; the hold-out is not used."""
    train, _ = split(pd.read_csv(DATA_PATH))
    train = clean(train)
    X, y = train.drop(columns="SeriousDlqin2yrs"), train["SeriousDlqin2yrs"]
    points_table(scorecard().fit(X, y)).to_csv(
        POINTS_PATH, index=False, lineterminator="\n"
    )
    scoring = {
        "auc": "roc_auc",
        "ks": make_scorer(ks_statistic, response_method="predict_proba"),
        "brier": "neg_brier_score",
    }
    for label, model in (("scorecard", scorecard()), ("xgboost", boosted())):
        cv = cross_validate(
            model, X, y, cv=folds(), scoring=scoring, error_score="raise"
        )
        auc, ks, brier = (
            cv["test_auc"].mean(),
            cv["test_ks"].mean(),
            -cv["test_brier"].mean(),
        )
        print(f"{label}, 5-fold CV: AUC {auc:.4f}, KS {ks:.4f}, Brier {brier:.4f}")


if __name__ == "__main__":
    main()
