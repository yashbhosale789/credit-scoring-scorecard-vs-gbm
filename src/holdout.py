"""Score the hold-out at the accepted cut-off. Run once; change no model or cut-off in response."""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from src import train as training
from src.evaluate import REPORTS, ks_statistic
from src.features import clean, split

TABLE_PATH = REPORTS / "holdout.csv"
TARGET = "SeriousDlqin2yrs"
CUTOFF = training.cutoff_score(10)
RESAMPLES = 1000


def score(fit: pd.DataFrame, held: pd.DataFrame) -> dict:
    """Per model, the probability of default and the score of each `held` row, fitted on `fit` only."""
    X, y = fit.drop(columns=TARGET), fit[TARGET]
    rows = held.drop(columns=TARGET)
    card = training.scorecard().fit(X, y)
    p_card = card.predict_proba(rows)[:, 1]
    p_tree = training.boosted().fit(X, y).predict_proba(rows)[:, 1]
    return {
        "scorecard": (p_card, training.score_points(card, rows).sum(axis=1).to_numpy()),
        "xgboost": (p_tree, training.to_score(p_tree)),
    }


def metrics(y: np.ndarray, p: np.ndarray, points: np.ndarray) -> dict:
    """Ranking and probability metrics, then approval and bad rate at CUTOFF."""
    approved = points >= CUTOFF
    auc = roc_auc_score(y, p)
    return {
        "auc": auc,
        "ks": ks_statistic(y, p),
        "gini": 2 * auc - 1,
        "brier": brier_score_loss(y, p),
        "approval_rate": approved.mean(),
        "bad_rate": y[approved].mean(),
    }


def bootstrap(y: np.ndarray, scored: dict) -> dict:
    """95% intervals per (model, metric), plus the paired XGBoost minus scorecard AUC gap."""
    random = np.random.default_rng(training.SEED)
    draws = {}
    for _ in range(RESAMPLES):
        i = random.integers(0, len(y), len(y))
        found = {m: metrics(y[i], p[i], points[i]) for m, (p, points) in scored.items()}
        for model, values in found.items():
            for name, value in values.items():
                draws.setdefault((model, name), []).append(value)
        draws.setdefault(("gap", "auc"), []).append(found["xgboost"]["auc"] - found["scorecard"]["auc"])
    return {key: np.percentile(values, [2.5, 97.5]) for key, values in draws.items()}


def main() -> None:
    """Fit on all training rows, score the hold-out and save aggregates only."""
    fit, held = split(pd.read_csv(training.DATA_PATH))
    fit, held = clean(fit), clean(held)
    y = held[TARGET].to_numpy()
    scored = score(fit, held)
    intervals = bootstrap(y, scored)
    table = []
    for model, (p, points) in scored.items():
        for name, value in metrics(y, p, points).items():
            table.append((model, name, value, *intervals[model, name]))
    gap = roc_auc_score(y, scored["xgboost"][0]) - roc_auc_score(y, scored["scorecard"][0])
    table.append(("xgboost - scorecard", "auc", gap, *intervals["gap", "auc"]))
    table = pd.DataFrame(table, columns=["model", "metric", "value", "low", "high"])
    print(f"hold-out rows {len(y)}, defaults {y.sum()} ({y.mean():.2%}), cut-off {CUTOFF}")
    print(table.to_string(index=False, float_format="{:.6f}".format))
    table.to_csv(TABLE_PATH, index=False, float_format="%.6f", lineterminator="\n")


if __name__ == "__main__":
    main()
