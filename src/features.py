"""Feature code: WoE encoding fitted on training data only, the train/holdout split, and fixed cleaning rules."""

import pandas as pd
from sklearn.model_selection import train_test_split


def fit_woe(x: pd.Series, y: pd.Series) -> dict:
    """Return {category: ln(share of goods / share of bads)} for an already-binned x; y = 1 is bad."""
    raise NotImplementedError


def apply_woe(x: pd.Series, woe: dict) -> pd.Series:
    """Map categories to WoE; unseen categories become 0."""
    raise NotImplementedError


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
