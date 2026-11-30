"""Credit metrics, calibration and the scorecard vs XGBoost comparison."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import cross_val_predict

from src.features import clean, split

REPORTS = Path(__file__).resolve().parents[1] / "reports"
TABLE_PATH = REPORTS / "comparison.csv"
FIGURE_PATH = REPORTS / "figures" / "calibration.png"


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Largest gap between the score CDFs of bads and goods."""
    if len(np.unique(y_true)) < 2:
        raise ValueError("ks_statistic needs both classes in y_true")
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(np.abs(tpr - fpr)))


def approval_curve(score, y) -> pd.DataFrame:
    """Approval and bad rate when approving `score >= cutoff`, one row per distinct score, cutoff descending."""
    score, y = np.asarray(score), np.asarray(y)
    if not len(score) or len(score) != len(y):
        raise ValueError("score and y must be non-empty and of equal length")
    if pd.isna(score).any() or not np.isin(y, (0, 1)).all():
        raise ValueError("score must have no missing values and y only 0 and 1")
    groups = pd.DataFrame({"cutoff": score, "bad": y}).groupby("cutoff")["bad"]
    totals = groups.agg(["size", "sum"]).sort_index(ascending=False).cumsum()
    return pd.DataFrame(
        {
            "cutoff": totals.index,
            "approval_rate": totals["size"].to_numpy() / len(y),
            "bad_rate": (totals["sum"] / totals["size"]).to_numpy(),
        }
    )


def plot_approval(curves: dict[str, pd.DataFrame], cutoff) -> Figure:
    """Bad rate against approval rate, one line per model, each marked where it approves `score >= cutoff`."""
    figure = Figure(figsize=(8, 6), layout="constrained")
    ax = figure.subplots()
    for name, curve in curves.items():
        (line,) = ax.plot(curve["approval_rate"], curve["bad_rate"], label=name)
        approved = curve[curve["cutoff"] >= cutoff]
        if len(approved):  # cutoffs descend, so the last row is the one in force
            point = approved.iloc[-1]
            ax.plot(point["approval_rate"], point["bad_rate"], "o", color=line.get_color())
    ax.set(xlabel="Approval rate", ylabel="Bad rate among approved", title=f"Circles: cut-off {cutoff}")
    ax.grid(alpha=0.3)
    ax.legend()
    return figure


def calibrated(model, method: str, cv):
    """`model` itself for "none", else calibrated on out-of-fold scores within the rows it is fitted on."""
    if method == "none":
        return model
    return CalibratedClassifierCV(model, method=method, cv=cv, ensemble=False)


def compare(models, X, y, cv) -> tuple[pd.DataFrame, dict]:
    """Fold-mean metrics for every model and method, plus the out-of-fold probabilities behind them."""
    tests = [test for _, test in cv.split(X, y)]
    truth = np.asarray(y)
    rows, probabilities = [], {}
    for name, model in models.items():
        for method in ("none", "sigmoid", "isotonic"):
            # Parallel over the outer folds only; joblib then limits each worker's threads.
            p = cross_val_predict(
                calibrated(model, method, cv),
                X,
                y,
                cv=cv,
                method="predict_proba",
                n_jobs=-1,
            )[:, 1]
            probabilities[name, method] = p
            auc = np.mean([roc_auc_score(truth[t], p[t]) for t in tests])
            ks = np.mean([ks_statistic(truth[t], p[t]) for t in tests])
            brier = np.array([brier_score_loss(truth[t], p[t]) for t in tests])
            if method == "none":
                uncalibrated = brier
            rows.append(
                {
                    "model": name,
                    "method": method,
                    "auc": auc,
                    "ks": ks,
                    "gini": 2 * auc - 1,
                    "brier": brier.mean(),
                    "brier_wins": int((brier < uncalibrated).sum()),
                }
            )
    return pd.DataFrame(rows), probabilities


def plot_calibration(probabilities: dict, y) -> None:
    """One panel per model: observed against predicted default rate in 10 quantile bins."""
    models = list(dict.fromkeys(model for model, _ in probabilities))
    figure = Figure(figsize=(12, 6), layout="constrained")
    axes = figure.subplots(1, len(models), sharex=True, sharey=True)
    for ax, name in zip(axes, models):
        for (model, method), p in probabilities.items():
            if model == name:
                observed, predicted = calibration_curve(y, p, n_bins=10, strategy="quantile")
                label = "uncalibrated" if method == "none" else method
                ax.plot(predicted, observed, marker="o", markersize=4, label=label)
        ax.set(title=name, xscale="log", yscale="log", xlabel="Mean predicted probability")
        ax.axline((0.01, 0.01), (0.1, 0.1), color="grey", linestyle="--", label="perfect")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("Observed default rate")
    figure.savefig(FIGURE_PATH, dpi=150)


def main() -> None:
    """Compare both models, raw and calibrated, by 5-fold CV; the hold-out is not used."""
    # src.train imports this module, so import it late
    from src import train as training

    train, _ = split(pd.read_csv(training.DATA_PATH))
    train = clean(train)
    X, y = train.drop(columns="SeriousDlqin2yrs"), train["SeriousDlqin2yrs"]
    models = {"scorecard": training.scorecard(), "xgboost": training.boosted()}
    table, probabilities = compare(models, X, y, training.folds())
    formats = {column: "{:.4f}".format for column in ("auc", "ks", "gini")}
    print(table.to_string(index=False, formatters={**formats, "brier": "{:.6f}".format}))
    table.to_csv(TABLE_PATH, index=False, float_format="%.6f", lineterminator="\n")
    plot_calibration(probabilities, y)


if __name__ == "__main__":
    main()
