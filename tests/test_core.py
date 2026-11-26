import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression

from src.evaluate import ks_statistic
from src.features import LATE_COUNTS, apply_woe, clean, fit_woe, split
from src.train import baseline, folds


@pytest.mark.skip(reason="Enable in Phase 3: WoE functions")
def test_woe_is_learned_from_training_rows_only():
    x = pd.Series(["a"] * 4 + ["b"] * 4)
    y = pd.Series([0, 0, 0, 1, 0, 1, 1, 1])
    woe = fit_woe(x, y)
    assert woe["a"] == pytest.approx(np.log(3))
    assert woe["b"] == pytest.approx(-np.log(3))
    assert apply_woe(pd.Series(["a", "new"]), woe).tolist() == pytest.approx([np.log(3), 0.0])


def test_ks_is_one_for_full_separation():
    assert ks_statistic(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)


def test_ks_is_one_when_scores_are_reversed():
    assert ks_statistic(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(1.0)


def test_ks_is_zero_for_constant_score():
    assert ks_statistic(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.0)


def test_ks_handles_tied_scores_by_grouping_them():
    # Tied scores enter the curve together: after 0.7 the CDFs are tpr=1, fpr=0.5, gap 0.5.
    # Splitting the tie (bads first) would wrongly give 1.0.
    assert ks_statistic(np.array([1, 0, 1, 0]), np.array([0.7, 0.7, 0.7, 0.2])) == pytest.approx(0.5)


def test_ks_raises_for_single_class():
    with pytest.raises(ValueError):
        ks_statistic(np.array([1, 1, 1]), np.array([0.1, 0.5, 0.9]))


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


def _small_frame():
    return pd.DataFrame({"a": [0.0, 1.0, np.nan, 9.0], "b": [1.0, np.nan, 3.0, 4.0]})


def test_baseline_fits_and_predicts_with_nans():
    x = _small_frame()
    proba = baseline().fit(x, [0, 1, 0, 1]).predict_proba(x)
    assert np.isfinite(proba).all()


def test_baseline_learns_median_and_scaling_from_fit_rows_only():
    x = pd.DataFrame({"a": [0.0, 1.0, 2.0, 9.0, np.nan], "b": [1.0, np.nan, 3.0, 4.0, 5.0]})
    pipe = baseline().fit(x, [0, 1, 0, 1, 0])
    out = pipe[:-1].transform(pd.DataFrame({"a": [np.nan, 100.0], "b": [2.0, 2.0]}))
    fit_a = np.array([0.0, 1.0, 2.0, 9.0])  # the non-NaN fit rows for "a"
    mean, std = fit_a.mean(), fit_a.std()
    assert out[0, 0] == pytest.approx((np.median(fit_a) - mean) / std)
    assert out[1, 0] == pytest.approx((100.0 - mean) / std)


def test_baseline_missing_indicators_are_exactly_zero_or_one():
    x = pd.DataFrame({"a": [0.0, 1.0, np.nan, 9.0], "b": [1.0, np.nan, 3.0, 4.0]})
    pipe = baseline().fit(x, [0, 1, 0, 1])
    new = pd.DataFrame({"a": [np.nan, 1.0, 2.0], "b": [2.0, np.nan, 3.0]})
    indicators = pipe[:-1].transform(new)[:, 2:]
    assert indicators.shape == (3, 2)
    assert np.isin(indicators, [0.0, 1.0]).all()
    assert indicators.tolist() == np.isnan(new.to_numpy()).astype(float).tolist()


def test_baseline_log_applies_log1p_before_scaling():
    x = pd.DataFrame({"a": [0.0, 1.0, 2.0, 9.0]})
    pipe = baseline(log=True).fit(x, [0, 1, 0, 1])
    logged = np.log1p(x["a"].to_numpy())
    out = pipe[:-1].transform(x)
    assert out[:, 0] == pytest.approx((logged - logged.mean()) / logged.std())


def test_baseline_final_estimator_is_plain_logistic_regression():
    assert baseline()[-1].get_params() == LogisticRegression(max_iter=1000).get_params()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ks_matches_scipy_on_unrounded_close_scores(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=200)
    score = rng.normal(size=200) + 0.3 * y
    assert ks_statistic(y, score) == pytest.approx(ks_2samp(score[y == 1], score[y == 0]).statistic)


def test_folds_are_five_stratified_splits():
    y = np.array([1] * 10 + [0] * 40)
    splits = list(folds().split(np.zeros((50, 1)), y))
    assert len(splits) == 5
    for train_idx, test_idx in splits:
        assert len(test_idx) == 10
        assert y[test_idx].sum() == 2
        assert y[train_idx].sum() == 8


def test_folds_are_identical_across_calls():
    y = np.array([1] * 10 + [0] * 40)
    first = [test.tolist() for _, test in folds().split(np.zeros((50, 1)), y)]
    second = [test.tolist() for _, test in folds().split(np.zeros((50, 1)), y)]
    assert first == second


def test_folds_first_test_fold_is_pinned_to_seed_42():
    y = np.array([1] * 10 + [0] * 40)
    _, test_idx = next(iter(folds().split(np.zeros((50, 1)), y)))
    assert sorted(test_idx.tolist()) == [1, 3, 13, 18, 21, 22, 34, 37, 40, 43]
