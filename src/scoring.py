"""Score one applicant from the saved points table; needs no data or model file."""

import pandas as pd

from src.features import clean
from src.train import cutoff_score

# one default costs as much as 10 good loans earn (assumption, see DECISIONS)
CUTOFF = cutoff_score(10)


def _cleaned(applicant: dict) -> pd.Series:
    """The applicant after the same cleaning rules as the training rows."""
    return clean(pd.DataFrame([applicant], dtype=float)).iloc[0]


def applicant_points(table: pd.DataFrame, applicant: dict) -> pd.Series:
    """Points per column of the table for one applicant given as raw values (None = blank)."""
    row, points = _cleaned(applicant), {}
    for name, bins in table.groupby("feature", sort=False):
        missing = bins["bin"] == "Missing"
        if pd.isna(row[name]):
            found = bins[missing]
        else:
            numbered = bins[~missing]
            # bins are [low, high) in ascending order: take the last one starting at or below the value
            low = numbered["bin"].str[1:].str.split(",").str[0].astype(float)
            found = numbered[low <= row[name]].tail(1)
        points[name] = int(found["points"].iloc[0])
    return pd.Series(points)


def decide(score: int, applicant: dict) -> str:
    """"decline", "approve", or "manual review" for a passing score with a blank or unusable value."""
    if score < CUTOFF:
        return "decline"
    # a blank can earn more points than a stated value, so it is never approved automatically
    return "manual review" if _cleaned(applicant).isna().any() else "approve"
