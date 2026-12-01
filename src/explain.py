"""Compare what drives each applicant's score: scorecard points against XGBoost SHAP values."""

import numpy as np
import pandas as pd
import shap
from matplotlib.figure import Figure

from src import train as training
from src.evaluate import REPORTS
from src.features import clean, split

TABLE_PATH = REPORTS / "contributions.csv"
SUMMARY_PATH = REPORTS / "figures" / "shap_summary.png"
APPLICANTS_PATH = REPORTS / "figures" / "applicants.png"

SWARM_ROWS = 2000
# the interventional check is slow, so it runs on samples
CHECK_ROWS, BACKGROUND_ROWS = 2000, 100


def contributions(model, X: pd.DataFrame, background: pd.DataFrame | None = None) -> pd.DataFrame:
    """Points per row and column relative to the mean over X, positive = safer; unused columns are 0.

    XGBoost uses SHAP values in points; `background` switches SHAP from tree-path to interventional.
    """
    if hasattr(model, "get_booster"):
        # SHAP skips XGBoost's feature-name check, so put the columns in the model's order
        names = list(model.feature_names_in_)
        data = None if background is None else background[names]
        values = shap.TreeExplainer(model, data=data).shap_values(X[names])
        points = pd.DataFrame(-training.FACTOR * values.astype(float), index=X.index, columns=names)
    else:
        points = training.score_points(model, X)
    return (points - points.mean()).reindex(columns=X.columns, fill_value=0.0)


def compare(card: pd.DataFrame, boost: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute points per feature in both models and their correlation (NaN if a column is constant)."""
    return pd.DataFrame(
        {
            "feature": card.columns,
            "scorecard": card.abs().mean().to_numpy(),
            "xgboost": boost.abs().mean().to_numpy(),
            # a constant column has no correlation; corrwith gives NaN
            "correlation": card.corrwith(boost).to_numpy(),
        }
    )


def agreement(card: pd.DataFrame, boost: pd.DataFrame, declined: pd.Series) -> tuple[float, float]:
    """Share of `declined` rows whose costliest feature is the same in both models, and that share by chance."""
    if not declined.any():
        raise ValueError("no declined row to compare")
    a, b = card[declined].idxmin(axis=1), boost[declined].idxmin(axis=1)
    chance = a.value_counts(normalize=True).mul(b.value_counts(normalize=True), fill_value=0).sum()
    return float((a == b).mean()), float(chance)


def typical(card: pd.DataFrame, boost: pd.DataFrame, group: pd.Series):
    """Label of the `group` row whose points in both models are closest to the group's mean; ties: first."""
    both = pd.concat([card[group], boost[group]], axis=1)
    return ((both - both.mean()) ** 2).sum(axis=1).idxmin()


def plot_summary(boost: pd.DataFrame, X: pd.DataFrame) -> Figure:
    """Beeswarm of XGBoost points for a seeded sample of rows, coloured by the column's value."""
    rows = X.sample(min(SWARM_ROWS, len(X)), random_state=training.SEED)
    explanation = shap.Explanation(
        values=boost.loc[rows.index].to_numpy(), data=rows.to_numpy(dtype=float), feature_names=list(X.columns)
    )
    figure = Figure(figsize=(12, 7), layout="constrained")
    ax = figure.subplots()
    np.random.seed(training.SEED)  # beeswarm jitters with NumPy's global state
    shap.plots.beeswarm(explanation, max_display=len(X.columns), ax=ax, show=False, plot_size=None)
    ax.set_xlabel("XGBoost points relative to the average applicant (positive = safer)")
    return figure


def plot_applicants(card: pd.DataFrame, boost: pd.DataFrame, labels: dict) -> Figure:
    """One panel per {title: row label}: that row's points by column, both models side by side."""
    figure = Figure(figsize=(14, 6), layout="constrained")
    axes = figure.subplots(1, len(labels), sharex=True, sharey=True)
    y = np.arange(len(card.columns))
    for ax, (title, row) in zip(axes, labels.items()):
        ax.barh(y - 0.2, card.loc[row], 0.4, label="scorecard")
        ax.barh(y + 0.2, boost.loc[row], 0.4, label="XGBoost")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(y, card.columns)
    axes[0].invert_yaxis()
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, title="One typical applicant per group")
    figure.supxlabel("Points relative to the average applicant (positive = safer)")
    return figure


def main() -> None:
    """Fit both models on all training rows and compare their contributions; the hold-out is not used."""
    train, _ = split(pd.read_csv(training.DATA_PATH))
    train = clean(train)
    X, y = train.drop(columns="SeriousDlqin2yrs"), train["SeriousDlqin2yrs"]
    card_model, boost_model = training.scorecard().fit(X, y), training.boosted().fit(X, y)
    card, boost = contributions(card_model, X), contributions(boost_model, X)
    cutoff = training.cutoff_score(10)
    by_card = training.score_points(card_model, X).sum(axis=1) < cutoff
    by_boost = pd.Series(training.to_score(boost_model.predict_proba(X)[:, 1]) < cutoff, index=X.index)
    groups = {
        "Declined by both": by_card & by_boost,
        "Declined by the scorecard only": by_card & ~by_boost,
        "Declined by XGBoost only": by_boost & ~by_card,
    }
    both = groups["Declined by both"]

    table = compare(card, boost)
    table.to_csv(TABLE_PATH, index=False, float_format="%.6f", lineterminator="\n")
    dropped = [name for name in X.columns if name not in card_model[0].features_]
    print(f"training rows explained {len(X)} (in-sample), cut-off {cutoff}")
    print(f"columns dropped by the scorecard: {', '.join(dropped) or 'none'}")
    print(
        f"declined by the scorecard {by_card.sum()}, by XGBoost {by_boost.sum()}, "
        + ", ".join(f"{title[0].lower()}{title[1:]} {group.sum()}" for title, group in groups.items())
    )
    print("mean absolute points per column, and correlation between the models")
    print(table.to_string(index=False, float_format="{:.3f}".format))

    observed, chance = agreement(card, boost, both)
    print(f"declined by both: same top reason {observed:.1%}, by chance {chance:.1%}")

    rows = X.sample(min(CHECK_ROWS, len(X)), random_state=training.SEED)
    background = X.sample(min(BACKGROUND_ROWS, len(X)), random_state=training.SEED + 1)
    check_card = contributions(card_model, rows)
    for label, values in (
        ("tree-path", contributions(boost_model, rows)),
        (f"interventional SHAP ({len(background)} background rows)", contributions(boost_model, rows, background)),
    ):
        observed, chance = agreement(check_card, values, both[rows.index])
        print(
            f"sample of {len(rows)} rows ({both[rows.index].sum()} declined by both), {label}: "
            f"same top reason {observed:.1%}, by chance {chance:.1%}"
        )

    late = "NumberOfTimes90DaysLate"
    once = X[late] == 1
    low, middle, high = np.percentile(boost.loc[once, late], [1, 50, 99])
    print(
        f"{late} = 1 ({once.sum()} rows): scorecard points {card.loc[once, late].min():.1f} "
        f"to {card.loc[once, late].max():.1f}; XGBoost points 1st percentile {low:.1f}, "
        f"median {middle:.1f}, 99th percentile {high:.1f}"
    )

    plot_summary(boost, X).savefig(SUMMARY_PATH, dpi=150)
    labels = {title: typical(card, boost, group) for title, group in groups.items()}
    plot_applicants(card, boost, labels).savefig(APPLICANTS_PATH, dpi=150)


if __name__ == "__main__":
    main()
