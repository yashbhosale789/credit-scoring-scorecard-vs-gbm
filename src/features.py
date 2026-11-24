"""WoE encoding, fitted on training data only."""

import pandas as pd


def fit_woe(x: pd.Series, y: pd.Series) -> dict:
    """Return {category: ln(share of goods / share of bads)} for an already-binned x; y = 1 is bad."""
    raise NotImplementedError


def apply_woe(x: pd.Series, woe: dict) -> pd.Series:
    """Map categories to WoE; unseen categories become 0."""
    raise NotImplementedError
