"""Feature code: WoE encoding fitted on training data only, the train/holdout split, and fixed cleaning rules."""

from itertools import pairwise

import numpy as np
import pandas as pd
from optbinning import OptimalBinning
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split


def fit_woe(x: pd.Series, y: pd.Series) -> dict:
    """Return {category: ln(share of goods / share of bads)} for an already-binned x; y = 1 is bad."""
    if set(y.unique()) != {0, 1}:
        raise ValueError("fit_woe needs y with both 0 and 1 and nothing else")
    counts = pd.crosstab(x.to_numpy(), y.to_numpy())
    good, bad = counts[0] / counts[0].sum(), counts[1] / counts[1].sum()
    # A category with no goods or no bads gets ratio 1, so WoE 0.
    ratio = (good / bad).where((good > 0) & (bad > 0), 1.0)
    return np.log(ratio).to_dict()


def apply_woe(x: pd.Series, woe: dict) -> pd.Series:
    """Map categories to WoE; unseen categories become 0."""
    return x.map(woe).astype(float).fillna(0.0)


def bin_labels(splits) -> list[str]:
    """Names of the left-closed bins [low, high) that the splits cut the number line into."""
    edges = [-np.inf, *splits, np.inf]
    return [f"[{low}, {high})" for low, high in pairwise(edges)]


def _bin(x: pd.Series, splits) -> pd.Series:
    """Label each value with its bin or "Missing"; a value on a split goes to the upper bin."""
    labels = np.array(bin_labels(splits), dtype=object)
    index = np.searchsorted(splits, x.to_numpy(dtype=float), side="right")
    return pd.Series(labels[index], index=x.index).where(x.notna(), "Missing")


class WoeEncoder(TransformerMixin, BaseEstimator):
    """WoE-encode each column on bins learned at fit."""

    def __init__(self, min_prebin_size=0.02, monotonic_trend="auto", min_iv=0.02):
        self.min_prebin_size = min_prebin_size
        self.monotonic_trend = monotonic_trend
        self.min_iv = min_iv

    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.splits_, self.woe_, self.iv_ = {}, {}, {}
        for name in X.columns:
            seen = X[name].notna()
            binning = OptimalBinning(
                dtype="numerical",
                min_prebin_size=self.min_prebin_size,
                monotonic_trend=self.monotonic_trend,
            ).fit(X.loc[seen, name].to_numpy(dtype=float), y[seen].to_numpy())
            if binning.status != "OPTIMAL":
                raise ValueError(f"binning {name!r} ended with status {binning.status}")
            self.splits_[name] = binning.splits
            binned = _bin(X[name], binning.splits)
            woe = fit_woe(binned, y)
            good = binned[y == 0].value_counts(normalize=True)
            bad = binned[y == 1].value_counts(normalize=True)
            self.woe_[name] = woe
            self.iv_[name] = float(
                sum((good.get(b, 0) - bad.get(b, 0)) * w for b, w in woe.items())
            )
        self.features_ = [n for n in X.columns if self.iv_[n] >= self.min_iv]
        return self

    def transform(self, X):
        woe = {
            n: apply_woe(_bin(X[n], self.splits_[n]), self.woe_[n])
            for n in self.features_
        }
        return pd.DataFrame(woe, index=X.index)


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop the row ID and duplicates, then return (train, holdout). Every phase uses this one split."""
    df = df.drop(columns="Unnamed: 0").drop_duplicates()
    return train_test_split(
        df, test_size=0.2, stratify=df["SeriousDlqin2yrs"], random_state=42
    )


LATE_COUNTS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply fixed cleaning rules (nothing learned from data); keeps every row, does not mutate df."""
    df = df.copy()
    df["age"] = df["age"].mask(df["age"] < 18)
    for col in LATE_COUNTS:
        df[col] = df[col].mask(df[col] >= 96)
    util = "RevolvingUtilizationOfUnsecuredLines"
    df[util] = df[util].mask(df[util] > 10)
    income = df["MonthlyIncome"]
    df["DebtRatio"] = df["DebtRatio"].mask(income.isna() | (income <= 1))
    return df
