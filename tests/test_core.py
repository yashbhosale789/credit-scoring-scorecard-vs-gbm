import numpy as np
import pandas as pd
import pytest

from src.evaluate import ks_statistic
from src.features import LATE_COUNTS, apply_woe, clean, fit_woe, split


@pytest.mark.skip(reason="Enable in Phase 3: WoE functions")
def test_woe_is_learned_from_training_rows_only():
    x = pd.Series(["a"] * 4 + ["b"] * 4)
    y = pd.Series([0, 0, 0, 1, 0, 1, 1, 1])
    woe = fit_woe(x, y)
    assert woe["a"] == pytest.approx(np.log(3))
    assert woe["b"] == pytest.approx(-np.log(3))
    assert apply_woe(pd.Series(["a", "new"]), woe).tolist() == pytest.approx([np.log(3), 0.0])


@pytest.mark.skip(reason="Enable in Phase 5: evaluate.ks_statistic")
def test_ks_is_one_for_full_separation():
    assert ks_statistic(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)


def _toy_frame(n=50):
    return pd.DataFrame(
        {
            "Unnamed: 0": range(n),
            "SeriousDlqin2yrs": [1] * 10 + [0] * (n - 10),
            "age": range(20, 20 + n),  # unique, so no rows are duplicates by accident
        }
    )


def test_split_is_stratified_80_20_disjoint_and_repeatable():
    df = _toy_frame()
    train, holdout = split(df)
    assert len(train) == 40 and len(holdout) == 10
    assert sorted(holdout.index) == [6, 8, 17, 20, 24, 28, 30, 32, 38, 48]
    assert holdout["SeriousDlqin2yrs"].sum() == 2
    assert train["SeriousDlqin2yrs"].sum() == 8
    assert set(train.index).isdisjoint(holdout.index)
    train_again, holdout_again = split(df)
    pd.testing.assert_frame_equal(train, train_again)
    pd.testing.assert_frame_equal(holdout, holdout_again)


def test_split_drops_row_id_and_duplicates_that_differ_only_by_id():
    df = _toy_frame()
    copies = df.iloc[:5].assign(**{"Unnamed: 0": range(100, 105)})
    train, holdout = split(pd.concat([df, copies]))
    assert "Unnamed: 0" not in train.columns and "Unnamed: 0" not in holdout.columns
    assert len(train) + len(holdout) == 50


def test_split_raises_key_error_without_target_or_id():
    df = _toy_frame()
    with pytest.raises(KeyError):
        split(df.drop(columns="SeriousDlqin2yrs"))
    with pytest.raises(KeyError):
        split(df.drop(columns="Unnamed: 0"))


def _clean_frame(**cols):
    """Neutral valid rows for every column clean() reads; override the ones a test checks."""
    n = len(next(iter(cols.values())))
    base = {
        "age": [30] * n,
        **{col: [0] * n for col in LATE_COUNTS},
        "RevolvingUtilizationOfUnsecuredLines": [0.5] * n,
        "DebtRatio": [0.5] * n,
        "MonthlyIncome": [5000.0] * n,
    }
    return pd.DataFrame({**base, **cols})


def test_clean_nulls_age_under_18_and_keeps_18():
    out = clean(_clean_frame(age=[17, 18]))
    assert out["age"].isna().tolist() == [True, False]
    assert out["age"].iloc[1] == 18


def test_clean_nulls_late_payment_counts_from_96_up():
    out = clean(_clean_frame(**{col: [95, 96, 98] for col in LATE_COUNTS}))
    for col in LATE_COUNTS:
        assert out[col].tolist()[0] == 95
        assert out[col].isna().tolist() == [False, True, True]


@pytest.mark.parametrize("hot", LATE_COUNTS)
def test_one_late_code_blanks_only_its_own_cell(hot):
    out = clean(_clean_frame(**{hot: [96, 0]}))
    assert out[hot].isna().tolist() == [True, False]
    for col in LATE_COUNTS:
        if col != hot:
            assert out[col].isna().tolist() == [False, False]


def test_clean_nulls_revolving_utilization_above_10_and_keeps_10():
    out = clean(_clean_frame(RevolvingUtilizationOfUnsecuredLines=[10.0, 10.1]))
    assert out["RevolvingUtilizationOfUnsecuredLines"].isna().tolist() == [False, True]


def test_clean_nulls_debt_ratio_when_income_missing_or_at_most_1():
    out = clean(_clean_frame(MonthlyIncome=[np.nan, 0.0, 1.0, 2.0]))
    assert out["DebtRatio"].isna().tolist() == [True, True, True, False]


def test_clean_does_not_touch_monthly_income():
    income = [0.0, 1.0, 2.0]
    out = clean(_clean_frame(MonthlyIncome=income))
    assert out["MonthlyIncome"].tolist() == income


def test_clean_keeps_rows_leaves_input_unchanged_and_keeps_existing_missing():
    df = _clean_frame(age=[np.nan, 17, 18], MonthlyIncome=[np.nan, 2.0, 5000.0])
    before = df.copy()
    out = clean(df)
    assert len(out) == len(df) == 3
    pd.testing.assert_frame_equal(df, before)
    assert out["age"].isna().tolist() == [True, True, False]
    assert pd.isna(out["DebtRatio"].iloc[0])
