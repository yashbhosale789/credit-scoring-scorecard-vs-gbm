from functools import partial

import numpy as np
import pandas as pd
import pytest
from optbinning import OptimalBinning
from scipy.stats import ks_2samp
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from src import explain
from src.evaluate import (
    approval_curve,
    calibrated,
    compare,
    ks_statistic,
    plot_approval,
)
from src.evaluate import main as evaluate_main
from src.features import LATE_COUNTS, WoeEncoder, apply_woe, clean, fit_woe, split
from src.train import (
    MONOTONE,
    baseline,
    boosted,
    cutoff_score,
    folds,
    main,
    out_of_fold_points,
    points_table,
    score_points,
    scorecard,
    to_score,
)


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


def test_woe_of_a_category_without_goods_or_without_bads_is_zero():
    x = pd.Series(["goods", "goods", "bads", "bads", "mixed", "mixed"])
    woe = fit_woe(x, pd.Series([0, 0, 1, 1, 0, 1]))
    assert woe == {"goods": 0.0, "bads": 0.0, "mixed": pytest.approx(0.0)}


@pytest.mark.parametrize("y", [[0, 0, 0], [1, 1, 1], [0, 1, 2]])
def test_woe_raises_unless_y_has_both_classes_only(y):
    with pytest.raises(ValueError):
        fit_woe(pd.Series(["a", "b", "c"]), pd.Series(y))


def test_apply_woe_maps_unseen_to_zero_and_keeps_the_index():
    x = pd.Series(["a", "new", "a"], index=[7, 3, 5])
    out = apply_woe(x, {"a": 0.5})
    pd.testing.assert_series_equal(out, pd.Series([0.5, 0.0, 0.5], index=[7, 3, 5]))


def _steps():
    """x = 0, 1, 2, 3 on 100 rows each with 5, 20, 45 and 70 bads (140 bads, 260 goods)."""
    X = pd.DataFrame({"x": np.repeat([0.0, 1.0, 2.0, 3.0], 100)}, index=range(1000, 1400))
    y = np.concatenate([[1] * bads + [0] * (100 - bads) for bads in (5, 20, 45, 70)])
    return X, y


def _woe(goods, bads, all_goods=260, all_bads=140):
    return np.log((goods / all_goods) / (bads / all_bads))


STEP_WOE = [_woe(95, 5), _woe(80, 20), _woe(55, 45), _woe(30, 70)]


def test_encoder_bins_come_from_fit_and_do_not_change_at_transform():
    X, y = _steps()
    encoder = WoeEncoder().fit(X, y)  # y is a plain array, X has its own index
    assert encoder.splits_["x"].tolist() == [0.5, 1.5, 2.5]
    woe = dict(encoder.woe_["x"])
    out = encoder.transform(pd.DataFrame({"x": [100.0, -100.0, 1.2, np.inf]}, index=[9, 4, 6, 2]))
    assert out.index.tolist() == [9, 4, 6, 2]
    assert out["x"].tolist() == pytest.approx([STEP_WOE[i] for i in (3, 0, 1, 3)])
    assert encoder.splits_["x"].tolist() == [0.5, 1.5, 2.5]
    assert encoder.woe_["x"] == woe


def _steps_with_missing():
    """_steps() plus 100 missing rows with 10 bads (150 bads, 350 goods)."""
    X, y = _steps()
    X = pd.concat([X, pd.DataFrame({"x": [np.nan] * 100}, index=range(100))])
    return X, np.concatenate([y, [1] * 10 + [0] * 90])


def test_encoder_gives_missing_values_their_own_bin():
    X, y = _steps_with_missing()
    encoder = WoeEncoder().fit(X, y)
    assert encoder.splits_["x"].tolist() == [0.5, 1.5, 2.5]
    assert encoder.woe_["x"]["Missing"] == pytest.approx(_woe(90, 10, 350, 150))
    out = encoder.transform(pd.DataFrame({"x": [np.nan, 3.0]}))
    assert out["x"].tolist() == pytest.approx([_woe(90, 10, 350, 150), _woe(30, 70, 350, 150)])


def test_encoder_gives_missing_woe_zero_when_none_was_seen_at_fit():
    X, y = _steps()
    out = WoeEncoder().fit(X, y).transform(pd.DataFrame({"x": [np.nan]}))
    assert out["x"].tolist() == [0.0]


def test_encoder_puts_a_value_on_a_split_in_the_upper_bin():
    X, y = _steps()
    encoder = WoeEncoder().fit(X, y)
    on_and_below = pd.DataFrame({"x": [0.5, np.nextafter(0.5, 0), 2.5, np.nextafter(2.5, 0)]})
    out = encoder.transform(on_and_below)
    assert out["x"].tolist() == pytest.approx([STEP_WOE[i] for i in (1, 0, 3, 2)])


def _steps_with_noise():
    """_steps() plus "noise", spread the same way over goods and bads, so its IV is about 0."""
    X, y = _steps()
    noise = np.empty(len(y))
    noise[y == 1] = np.arange(140) % 4
    noise[y == 0] = np.arange(260) % 4
    return X.assign(noise=noise), y


def test_encoder_drops_a_column_below_min_iv():
    X, y = _steps_with_noise()
    encoder = WoeEncoder().fit(X, y)
    assert encoder.iv_["noise"] < 0.02
    assert encoder.features_ == ["x"]
    assert list(encoder.transform(X).columns) == ["x"]
    shares = [(95, 5), (80, 20), (55, 45), (30, 70)]
    iv = sum((good / 260 - bad / 140) * _woe(good, bad) for good, bad in shares)
    assert encoder.iv_["x"] == pytest.approx(iv)


def test_encoder_keeps_a_column_whose_iv_equals_min_iv():
    X, y = _steps()
    iv = WoeEncoder().fit(X, y).iv_["x"]
    assert WoeEncoder(min_iv=iv).fit(X, y).features_ == ["x"]
    assert WoeEncoder(min_iv=np.nextafter(iv, np.inf)).fit(X, y).features_ == []


def test_encoder_raises_naming_the_column_when_the_solver_is_not_optimal(monkeypatch):
    X, y = _steps()
    monkeypatch.setattr(OptimalBinning, "status", property(lambda self: "FEASIBLE"))
    with pytest.raises(ValueError, match="'x'.*FEASIBLE"):
        WoeEncoder().fit(X, y)


def test_encoder_works_with_sklearn_clone_and_pipeline():
    X, y = _steps()
    encoder = WoeEncoder(min_prebin_size=0.1, monotonic_trend="descending", min_iv=0.5)
    assert clone(encoder).get_params() == encoder.get_params()
    pipe = make_pipeline(WoeEncoder(), LogisticRegression()).fit(X, y)
    proba = clone(pipe).fit(X, y).predict_proba(X)[:, 1]
    assert proba[-1] > proba[0]


@pytest.mark.parametrize(
    "params, size, trend",
    [({}, 0.02, "auto"), ({"min_prebin_size": 0.3, "monotonic_trend": "ascending"}, 0.3, "ascending")],
)
def test_encoder_passes_its_parameters_to_optimal_binning(monkeypatch, params, size, trend):
    calls = []

    def spy(**kwargs):
        calls.append(kwargs)
        return OptimalBinning(**kwargs)

    monkeypatch.setattr("src.features.OptimalBinning", spy)
    X, y = _steps()
    WoeEncoder(**params).fit(X, y)
    assert calls == [{"dtype": "numerical", "min_prebin_size": size, "monotonic_trend": trend}]


def test_encoder_default_iv_cut_off_is_two_percent():
    assert WoeEncoder().get_params() == {"min_prebin_size": 0.02, "monotonic_trend": "auto", "min_iv": 0.02}


def test_scorecard_is_woe_encoder_then_plain_logistic_regression():
    model = scorecard(min_iv=0.5)
    assert [type(step) for _, step in model.steps] == [WoeEncoder, LogisticRegression]
    assert model[0].min_iv == 0.5
    assert model[-1].get_params() == LogisticRegression(max_iter=1000).get_params()


def _fitted(X, y):
    model = scorecard().fit(X, y)
    return model, points_table(model)


def test_points_are_600_at_50_to_1_and_20_more_per_doubling_of_the_odds():
    X, y = _steps_with_noise()
    X = X.assign(z=np.arange(len(X)) % 100 // 50 + X["x"])  # a second kept feature
    model = scorecard().fit(X, y)
    assert model[0].features_ == ["x", "z"]
    score = score_points(model, X).sum(axis=1)
    odds_good = np.exp(-model.decision_function(X))
    expected = 600 + 20 * np.log2(odds_good / 50)
    assert np.ptp(expected) > 50  # wide enough that a flipped sign cannot hide in the rounding
    assert np.abs(score - expected).max() <= 0.5 * 2


def test_points_table_has_every_fitted_bin_and_a_neutral_missing_row():
    X, y = _steps_with_noise()
    model, table = _fitted(X, y)
    assert list(table.columns) == ["feature", "bin", "woe", "points"]
    assert table["feature"].tolist() == ["x"] * 5  # "noise" was dropped
    assert table["bin"].tolist() == ["[-inf, 0.5)", "[0.5, 1.5)", "[1.5, 2.5)", "[2.5, inf)", "Missing"]
    assert table["woe"].tolist() == pytest.approx([*STEP_WOE, 0.0])
    assert table["points"].dtype.kind == "i"
    assert table["points"].iloc[:4].is_monotonic_decreasing  # more bads, fewer points
    coef, intercept = model[-1].coef_[0, 0], model[-1].intercept_[0]
    neutral = round(600 - 20 / np.log(2) * (np.log(50) + intercept))
    assert table["points"].iloc[-1] == neutral
    assert table["points"].iloc[0] == round(600 - 20 / np.log(2) * (np.log(50) + intercept + coef * STEP_WOE[0]))


def test_points_table_uses_the_fitted_missing_bin():
    X, y = _steps_with_missing()
    _, table = _fitted(X, y)
    assert table["bin"].tolist()[-1] == "Missing" and len(table) == 5
    assert table["woe"].iloc[-1] == pytest.approx(_woe(90, 10, 350, 150))


def test_score_points_gives_each_row_the_table_points_of_its_bins():
    X, y = _steps_with_noise()
    model, table = _fitted(X, y)
    new = pd.DataFrame({"x": [0.0, 0.5, 9.0, np.nan], "noise": [1.0] * 4}, index=[8, 2, 5, 1])
    out = score_points(model, new)
    points = dict(zip(table["bin"], table["points"]))
    assert list(out.columns) == ["x"]
    assert out.index.tolist() == [8, 2, 5, 1]
    assert out["x"].dtype.kind == "i"
    # the last row is missing although fit saw no missing value: neutral points
    assert out["x"].tolist() == [points[b] for b in ["[-inf, 0.5)", "[0.5, 1.5)", "[2.5, inf)", "Missing"]]


def _credit_frame(n=1500):
    """Synthetic rows with the Give Me Some Credit columns: 20% bads, some missing values and 96+ codes.

    Large enough for boosted() to split: min_child_weight 50 needs a hessian sum of 50 on each side."""
    rng = np.random.default_rng(0)
    y = (np.arange(n) % 5 == 0).astype(int)
    late = {col: rng.integers(0, 3, n) + y * rng.integers(0, 2, n) for col in LATE_COUNTS}
    df = pd.DataFrame(
        {
            "Unnamed: 0": np.arange(1, n + 1),
            "SeriousDlqin2yrs": y,
            "RevolvingUtilizationOfUnsecuredLines": rng.random(n) + 0.5 * y,
            "age": rng.integers(21, 80, n) - 8 * y,
            "DebtRatio": rng.random(n),
            "MonthlyIncome": rng.integers(1000, 9000, n).astype(float),
            "NumberOfOpenCreditLinesAndLoans": rng.integers(0, 15, n),
            "NumberRealEstateLoansOrLines": rng.integers(0, 4, n),
            "NumberOfDependents": rng.integers(0, 4, n).astype(float),
            **late,
        }
    )
    df.loc[::7, "MonthlyIncome"] = np.nan
    df.loc[::11, LATE_COUNTS] = 98
    return df


def test_main_writes_an_lf_points_file_and_learns_from_training_rows_only(tmp_path, monkeypatch, capsys):
    def run(df, name):
        data, points = tmp_path / f"{name}.csv", tmp_path / f"{name}_points.csv"
        df.set_index("Unnamed: 0").rename_axis(None).to_csv(data)  # blank ID header, as in the real file
        monkeypatch.setattr("src.train.DATA_PATH", data)
        monkeypatch.setattr("src.train.POINTS_PATH", points)
        main()
        return points.read_bytes(), capsys.readouterr().out

    # One thread: on a frame this small, XGBoost's threads cost far more than they save.
    single = partial(boosted, n_jobs=1)
    monkeypatch.setattr("src.train.boosted", single)
    df = _credit_frame()
    train, holdout = split(df)
    # Change only the hold-out rows' features: nothing main() reports may move.
    changed = df.copy()
    features = [c for c in df.columns if c not in ("Unnamed: 0", "SeriousDlqin2yrs")]
    changed.loc[holdout.index, features] = 7
    changed.loc[holdout.index, "MonthlyIncome"] = 1e6 + np.arange(len(holdout))
    assert split(changed)[1].index.equals(holdout.index)

    written, printed = run(df, "a")
    assert run(changed, "b") == (written, printed)
    assert b"\r" not in written and written.startswith(b"feature,bin,woe,points\n")

    train = clean(train)
    X, y = train.drop(columns="SeriousDlqin2yrs"), train["SeriousDlqin2yrs"]
    expected = points_table(scorecard().fit(X, y))
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "a_points.csv"), expected, check_dtype=False)
    lines, aucs = [], []
    for label, model in (("scorecard", scorecard()), ("xgboost", single())):
        metrics = []
        for fit_rows, test_rows in folds().split(X, y):
            p = model.fit(X.iloc[fit_rows], y.iloc[fit_rows]).predict_proba(X.iloc[test_rows])[:, 1].astype(float)
            actual = y.iloc[test_rows].to_numpy()
            ks = ks_2samp(p[actual == 1], p[actual == 0]).statistic
            metrics.append((roc_auc_score(actual, p), ks, np.mean((p - actual) ** 2)))
        auc, ks, brier = np.mean(metrics, axis=0)
        aucs.append(auc)
        lines.append(f"{label}, 5-fold CV: AUC {auc:.4f}, KS {ks:.4f}, Brier {brier:.4f}\n")
    assert printed == "".join(lines)
    assert aucs[1] > 0.7  # XGBoost really splits on this frame


def test_summed_points_are_the_table_points_of_each_kept_feature():
    X, y = _steps_with_noise()
    X = X.assign(z=np.arange(len(X)) % 100 // 50 + X["x"])[["noise", "x", "z"]]  # dropped column first
    model, table = _fitted(X, y)
    assert model[0].features_ == ["x", "z"]
    new = pd.DataFrame({"noise": [0.0] * 3, "x": [3.0, 0.0, np.nan], "z": [0.0, 4.0, 2.0]})
    out = score_points(model, new)
    total = 0
    for name in ["x", "z"]:
        rows = table.loc[table["feature"] == name, "points"].to_numpy()  # bins in order, Missing last
        position = np.digitize(new[name], model[0].splits_[name])
        picked = rows[np.where(new[name].isna(), len(rows) - 1, position)]
        assert out[name].tolist() == picked.tolist()
        total = total + picked
    assert out.sum(axis=1).tolist() == total.tolist()


def test_boosted_settings_and_overrides():
    defaults = {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3, "min_child_weight": 50}
    params = boosted().get_params()
    assert {k: params[k] for k in defaults} == defaults
    assert params["random_state"] == 42
    assert params["subsample"] is None and params["colsample_bytree"] is None
    changed = boosted(max_depth=2, reg_lambda=7).get_params()  # one default, one not in them
    assert changed["max_depth"] == 2 and changed["reg_lambda"] == 7
    assert changed["n_estimators"] == 300 and changed["min_child_weight"] == 50


def test_boosted_takes_missing_values_and_learns_from_them():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.2).astype(int)
    X = pd.DataFrame({"a": rng.random(2000), "b": rng.random(2000)})
    X.loc[(y == 1) & (rng.random(2000) < 0.7), "a"] = np.nan  # here only missingness carries signal
    model = boosted().fit(X, y)
    risk = model.predict_proba(pd.DataFrame({"a": [np.nan, 0.5], "b": [0.5, 0.5]}))[:, 1]
    assert np.isfinite(risk).all()
    assert risk[0] > risk[1] + 0.3


# +1: risk may only rise with the column, -1: only fall. Written out here, not read from MONOTONE.
DIRECTIONS = {
    "NumberOfTime30-59DaysPastDueNotWorse": 1,
    "NumberOfTime60-89DaysPastDueNotWorse": 1,
    "NumberOfTimes90DaysLate": 1,
    "RevolvingUtilizationOfUnsecuredLines": 1,
    "age": -1,
}


@pytest.fixture(scope="module")
def constraint_sweeps():
    """Fit both models on data whose every column mostly follows its direction but reverses in the middle,
    then sweep one column at a time: {(constrained, column): risk, one row per base row}."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((8000, len(DIRECTIONS))), columns=list(DIRECTIONS))
    effect = 4 * X - 2.5 * ((X > 0.4) & (X < 0.6))
    logit = effect @ pd.Series(DIRECTIONS)
    y = (rng.random(len(X)) < 1 / (1 + np.exp(logit.mean() - logit))).astype(int)
    grid = np.linspace(0, 1, 101)
    base = X.iloc[:50]
    sweeps = {}
    for constrained, model in ((True, boosted(monotone_constraints=MONOTONE)), (False, boosted())):
        model.fit(X, y)
        for column in DIRECTIONS:
            rows = base.loc[base.index.repeat(len(grid))].assign(**{column: np.tile(grid, len(base))})
            sweeps[constrained, column] = model.predict_proba(rows)[:, 1].reshape(len(base), -1)
    return sweeps


@pytest.mark.parametrize("column", DIRECTIONS)
def test_constraint_holds_only_in_the_constrained_model(constraint_sweeps, column):
    wrong_way = {c: (-DIRECTIONS[column] * np.diff(constraint_sweeps[c, column])).max() for c in (True, False)}
    assert wrong_way[False] > 0.01  # the data really does pull the wrong way
    assert wrong_way[True] <= 1e-6
    assert np.ptp(constraint_sweeps[True, column], axis=1).mean() > 0.05  # not flattened away


def _noisy(n=600):
    """Two informative columns, about 25% bads."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(n, 2)), columns=["a", "b"])
    y = pd.Series((X["a"] + X["b"] + rng.logistic(size=n) > 2).astype(int))
    return X, y


def _small_xgb():
    return XGBClassifier(n_estimators=20, max_depth=2, n_jobs=1, random_state=0)


def test_calibrated_none_returns_the_model_itself():
    model = LogisticRegression()
    assert calibrated(model, "none", KFold(3)) is model


def test_calibrated_isotonic_is_learned_out_of_fold_and_the_model_refit_on_all_rows():
    X, y = _noisy()
    fit, new, inner = X.iloc[:400], X.iloc[400:], KFold(3, shuffle=True, random_state=0)
    got = calibrated(_small_xgb(), "isotonic", inner).fit(fit, y.iloc[:400]).predict_proba(new)[:, 1]
    out_of_fold = cross_val_predict(_small_xgb(), fit, y.iloc[:400], cv=inner, method="predict_proba")[:, 1]
    curve = IsotonicRegression(out_of_bounds="clip").fit(out_of_fold, y.iloc[:400])
    raw = _small_xgb().fit(fit, y.iloc[:400]).predict_proba(new)[:, 1]
    assert got == pytest.approx(curve.predict(raw), abs=1e-6)


def _stand_ins():
    return {"scorecard": make_pipeline(SimpleImputer(), LogisticRegression()), "xgboost": _small_xgb()}


def test_compare_calibrators_never_see_the_labels_of_the_fold_they_score():
    X, y = _noisy()
    cv = KFold(3, shuffle=True, random_state=0)  # splits do not depend on the labels
    scored = next(iter(cv.split(X)))[1]
    flipped = y.copy()
    flipped.iloc[scored] = 1 - flipped.iloc[scored]
    _, before = compare(_stand_ins(), X, y, cv)
    _, after = compare(_stand_ins(), X, flipped, cv)
    others = np.setdiff1d(np.arange(len(y)), scored)
    assert list(before) == [(m, c) for m in ("scorecard", "xgboost") for c in ("none", "sigmoid", "isotonic")]
    for key in before:
        assert before[key][scored] == pytest.approx(after[key][scored], abs=1e-12), key
        assert not np.allclose(before[key][others], after[key][others]), key  # the flip does matter


def test_compare_table_holds_fold_mean_metrics_and_folds_won_on_brier():
    X, y = _noisy()
    cv = KFold(3, shuffle=True, random_state=0)
    table, probabilities = compare(_stand_ins(), X, y, cv)
    assert list(table.columns) == ["model", "method", "auc", "ks", "gini", "brier", "brier_wins"]
    assert list(zip(table["model"], table["method"])) == list(probabilities)
    tests = [test for _, test in cv.split(X)]
    truth = y.to_numpy()
    for row in table.itertuples():
        p = probabilities[row.model, row.method]
        raw = probabilities[row.model, "none"]
        auc = np.mean([roc_auc_score(truth[t], p[t]) for t in tests])
        ks = np.mean([ks_2samp(p[t][truth[t] == 1], p[t][truth[t] == 0]).statistic for t in tests])
        brier = [np.mean((p[t] - truth[t]) ** 2) for t in tests]
        wins = sum(b < np.mean((raw[t] - truth[t]) ** 2) for b, t in zip(brier, tests))
        assert [row.auc, row.ks, row.gini, row.brier] == pytest.approx([auc, ks, 2 * auc - 1, np.mean(brier)])
        assert row.brier_wins == wins
    for name in ("scorecard", "xgboost"):
        rows = table[table["model"] == name].set_index("method")
        assert rows.loc["none", "brier_wins"] == 0
        # Platt is monotone within a fold: same ranking, different probabilities.
        assert rows.loc["sigmoid", ["auc", "ks"]].tolist() == pytest.approx(rows.loc["none", ["auc", "ks"]].tolist())
        assert not np.allclose(probabilities[name, "sigmoid"], probabilities[name, "none"])


def test_evaluate_main_saves_the_table_and_figure_from_training_rows_only(tmp_path, monkeypatch, capsys):
    stand_ins = {"scorecard": baseline, "xgboost": _small_xgb}
    monkeypatch.setattr("src.train.scorecard", stand_ins["scorecard"])
    monkeypatch.setattr("src.train.boosted", stand_ins["xgboost"])

    def run(df, name):
        data, table, figure = (tmp_path / f"{name}{end}" for end in (".csv", "_table.csv", ".png"))
        df.set_index("Unnamed: 0").rename_axis(None).to_csv(data)  # blank ID header, as in the real file
        monkeypatch.setattr("src.train.DATA_PATH", data)
        monkeypatch.setattr("src.evaluate.TABLE_PATH", table)
        monkeypatch.setattr("src.evaluate.FIGURE_PATH", figure)
        evaluate_main()
        return table.read_bytes(), figure.read_bytes(), capsys.readouterr().out

    df = _credit_frame()
    train, holdout = split(df)
    changed = df.copy()
    features = [c for c in df.columns if c not in ("Unnamed: 0", "SeriousDlqin2yrs")]
    changed.loc[holdout.index, features] = 7
    changed.loc[holdout.index, "MonthlyIncome"] = 1e6 + np.arange(len(holdout))
    assert split(changed)[1].index.equals(holdout.index)

    written, figure, printed = run(df, "a")
    assert run(changed, "b") == (written, figure, printed)
    assert b"\r" not in written
    assert figure.startswith(b"\x89PNG")

    train = clean(train)
    X, y = train.drop(columns="SeriousDlqin2yrs"), train["SeriousDlqin2yrs"]
    expected, _ = compare({name: make() for name, make in stand_ins.items()}, X, y, folds())
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "a_table.csv"), expected, check_dtype=False, atol=1e-6)
    assert expected["auc"].iloc[0] != expected["auc"].iloc[3]  # swapped model labels would show
    lines = printed.splitlines()
    assert len(lines) == 7  # header and six rows
    for line, row in zip(lines[1:], expected.itertuples()):
        assert line.split() == [
            row.model, row.method, f"{row.auc:.4f}", f"{row.ks:.4f}", f"{row.gini:.4f}",
            f"{row.brier:.6f}", str(row.brier_wins),
        ]


def test_to_score_is_600_at_50_to_1_and_620_at_100_to_1():
    # float32 as XGBoost returns it; 50 goods to 1 bad is p = 1/51
    p = np.array([1 / 51, 1 / 101, 1 / 201], dtype=np.float32)
    assert to_score(p) == pytest.approx([600.0, 620.0, 640.0], abs=1e-4)


@pytest.mark.parametrize("cost, score", [(5, 534), (10, 554), (20, 574), (50, 600), (100, 620)])
def test_cutoff_score_is_the_score_at_odds_of_cost_to_1(cost, score):
    # 50 and 100 land on whole scores: float noise must not push them up a point
    assert cutoff_score(cost) == score
    assert isinstance(cutoff_score(cost), int)


@pytest.mark.parametrize("cost", [0, -1, float("nan")])
def test_cutoff_score_raises_unless_cost_is_positive(cost):
    with pytest.raises(ValueError):
        cutoff_score(cost)


def test_out_of_fold_points_come_from_a_model_fitted_without_the_row():
    X, y = _noisy()
    X.index = X.index[::-1] + 1000  # rows are matched by position, not by label
    cv = KFold(3, shuffle=True, random_state=0)  # splits do not depend on the labels
    model = scorecard()
    got = out_of_fold_points(model, X, y, cv)
    assert got.dtype.kind == "i" and got.shape == (len(X),)
    expected = np.empty(len(X), dtype=int)
    for fit_rows, test_rows in cv.split(X):
        fitted = scorecard().fit(X.iloc[fit_rows], y.iloc[fit_rows])
        expected[test_rows] = score_points(fitted, X.iloc[test_rows]).sum(axis=1)
    assert got.tolist() == expected.tolist()
    assert not hasattr(model[-1], "coef_")  # the caller's model is left unfitted

    scored = next(iter(cv.split(X)))[1]
    flipped = y.copy()
    flipped.iloc[scored] = 1 - flipped.iloc[scored]
    after = out_of_fold_points(scorecard(), X, flipped, cv)
    others = np.setdiff1d(np.arange(len(X)), scored)
    assert after[scored].tolist() == got[scored].tolist()
    assert after[others].tolist() != got[others].tolist()  # the flip does matter


def test_approval_curve_approves_scores_at_or_above_each_cutoff_and_moves_ties_together():
    y = pd.Series([0, 1, 1, 0, 0], index=[4, 3, 2, 1, 0])  # matched to the scores by position
    curve = approval_curve([600, 500, 600, 700, 500], y)
    assert list(curve.columns) == ["cutoff", "approval_rate", "bad_rate"]
    assert curve["cutoff"].tolist() == [700, 600, 500]
    assert curve["approval_rate"].tolist() == pytest.approx([1 / 5, 3 / 5, 1.0])
    assert curve["bad_rate"].tolist() == pytest.approx([0.0, 1 / 3, 2 / 5])  # last row: overall bad rate


@pytest.mark.parametrize(
    "score, y",
    [([], []), ([1, 2], [0]), ([1, np.nan], [0, 1]), ([1, 2], [0, 2]), ([1, 2], [0, np.nan])],
    ids=["empty", "lengths", "missing score", "label 2", "missing label"],
)
def test_approval_curve_raises_on_bad_input(score, y):
    with pytest.raises(ValueError):
        approval_curve(score, y)


def test_plot_approval_draws_bad_rate_against_approval_and_marks_the_cutoff():
    curves = {
        "a": approval_curve([700, 600, 600, 500, 500], [0, 0, 1, 1, 0]),
        "b": approval_curve([650, 540, 530, 520], [0, 1, 0, 1]),
    }
    ax = plot_approval(curves, 550).axes[0]  # 550 is no model's score
    lines = {line.get_label(): line for line in ax.get_lines()}
    assert lines["a"].get_xdata() == pytest.approx([0.2, 0.6, 1.0])
    assert lines["a"].get_ydata() == pytest.approx([0.0, 1 / 3, 0.4])
    assert lines["b"].get_xdata() == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert lines["b"].get_ydata() == pytest.approx([0.0, 0.5, 1 / 3, 0.5])
    marks = [line.get_xydata().tolist() for line in ax.get_lines() if line.get_label() not in curves]
    assert marks == [[pytest.approx([0.6, 1 / 3])], [pytest.approx([0.25, 0.0])]]
    assert "approval" in ax.get_xlabel().lower() and "bad" in ax.get_ylabel().lower()
    nobody = plot_approval(curves, 800).axes[0]  # nothing approved: curves only
    assert [line.get_label() for line in nobody.get_lines()] == ["a", "b"]


def test_cutoff_score_rounds_up_not_to_the_nearest_point():
    assert cutoff_score(1) == 488  # even odds score 487.12


def test_plot_approval_marker_includes_the_score_exactly_at_the_cutoff():
    figure = plot_approval({"a": approval_curve([700, 600, 500], [0, 0, 1])}, 600)
    assert figure.axes[0].get_lines()[1].get_xdata() == pytest.approx([2 / 3])


def test_holdout_score_ignores_the_labels_of_the_rows_it_scores():
    from src import holdout

    train = clean(split(_credit_frame())[0])
    fit, held = train.iloc[:900], train.iloc[900:]
    flipped = held.assign(SeriousDlqin2yrs=1 - held["SeriousDlqin2yrs"])
    before, after = holdout.score(fit, held), holdout.score(fit, flipped)
    for model, (p, points) in before.items():
        assert np.array_equal(p, after[model][0]) and np.array_equal(points, after[model][1])
        y = held["SeriousDlqin2yrs"].to_numpy()
        found = holdout.metrics(y, p, points)
        assert found["approval_rate"] == np.mean(points >= 554)
        assert found["bad_rate"] == y[points >= 554].mean()


def _explain_data(n=600):
    """Columns a (higher is riskier), noise (the scorecard drops it) and b, with missing values and a shuffled index."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "noise", "b"], index=rng.permutation(n) + 1000)
    y = pd.Series((X["a"] + X["b"] + rng.logistic(size=n) > 2).astype(int), index=X.index)
    X["noise"] = rng.integers(0, 2, n)
    X.iloc[::13, 0] = np.nan
    return X, y


def test_contributions_add_up_to_score_minus_mean_score_in_row_and_column_order():
    X, y = _explain_data()
    card, boost = scorecard().fit(X, y), _small_xgb().fit(X, y)
    assert "noise" not in card[0].features_
    scores = {
        "card": score_points(card, X).sum(axis=1).to_numpy(),
        "boost": to_score(boost.predict_proba(X)[:, 1]),
    }
    for name, model in (("card", card), ("boost", boost)):
        got = explain.contributions(model, X)
        assert got.index.equals(X.index) and list(got.columns) == list(X.columns)
        assert got.sum(axis=1).to_numpy() == pytest.approx(scores[name] - scores[name].mean(), abs=1e-2)
        # higher a is riskier, so it costs points
        assert got.loc[X["a"] > 1, "a"].mean() < 0 < got.loc[X["a"] < -1, "a"].mean()
        assert not got.isna().any().any()
    assert (explain.contributions(card, X)["noise"] == 0).all()


def test_explain_compare_gives_mean_absolute_points_and_correlation_per_column():
    card = pd.DataFrame({"a": [-3.0, 0.0, 3.0], "b": [0.0, 0.0, 0.0]})
    boost = pd.DataFrame({"a": [2.0, 0.0, -2.0], "b": [-1.0, 0.0, 1.0]})
    got = explain.compare(card, boost)
    assert list(got.columns) == ["feature", "scorecard", "xgboost", "correlation"]
    assert got["feature"].tolist() == ["a", "b"]
    assert got["scorecard"].tolist() == pytest.approx([2.0, 0.0])
    assert got["xgboost"].tolist() == pytest.approx([4 / 3, 2 / 3])
    assert got["correlation"].iloc[0] == pytest.approx(-1.0) and np.isnan(got["correlation"].iloc[1])


def test_agreement_is_the_share_of_declined_rows_with_the_same_top_reason_and_its_chance_level():
    # top reasons (most negative) of the first four rows: card a a b b, boost a b b b; the last row is approved
    card = pd.DataFrame({"a": [-9, -9, 1, 1, -9], "b": [1, 1, -9, -9, 1]})
    boost = pd.DataFrame({"a": [-9, 1, 1, 1, 1], "b": [1, -9, -9, -9, -9]})
    declined = pd.Series([True, True, True, True, False])
    observed, chance = explain.agreement(card, boost, declined)
    assert observed == pytest.approx(3 / 4)
    assert chance == pytest.approx(0.5 * 0.25 + 0.5 * 0.75)
    with pytest.raises(ValueError):
        explain.agreement(card, boost, pd.Series(False, index=card.index))


def test_typical_picks_the_group_row_closest_to_the_group_mean_over_both_models():
    index = [10, 11, 12, 13, 14]
    # group is rows 11-14: card mean 3, boost mean 5. Card alone would pick 13; both models pick 12.
    card = pd.DataFrame({"a": [3, 0, 2, 3, 7]}, index=index)
    boost = pd.DataFrame({"a": [5, 0, 6, 11, 3]}, index=index)
    group = pd.Series([False, True, True, True, True], index=index)
    assert explain.typical(card, boost, group) == 12
    same = pd.DataFrame({"a": [1, 1, 1, 1, 1]}, index=index)
    assert explain.typical(same, same, group) == 11  # ties: first


def _swarm(figure):
    """{feature: sorted x of its dots} read back from the beeswarm."""
    ax = figure.axes[0]
    names = [t.get_text() for t in ax.get_yticklabels()]
    dots = np.vstack([np.asarray(c.get_offsets()) for c in ax.collections])
    return {name: np.sort(dots[np.rint(dots[:, 1]) == row, 0]) for row, name in enumerate(names)}


def test_plot_summary_draws_each_columns_points_and_a_seeded_sample_repeats(monkeypatch):
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.random((300, 11)), columns=[f"f{i}" for i in range(11)])
    boost = (X - 0.5) * np.arange(1, 12)  # each column has its own spread
    figure = explain.plot_summary(boost, X)
    got = _swarm(figure)
    assert sorted(got) == sorted(X.columns)  # all of them, no "sum of other features" row
    for name in X.columns:
        assert got[name] == pytest.approx(np.sort(boost[name]))
    assert "positive = safer" in figure.axes[0].get_xlabel()

    monkeypatch.setattr("src.explain.SWARM_ROWS", 100)
    offsets = []
    for seed in (1, 2):  # whatever the global random state was
        np.random.seed(seed)
        axes = explain.plot_summary(boost, X).axes[0]
        offsets.append(np.vstack([c.get_offsets() for c in axes.collections]))
    assert len(offsets[0]) == 100 * 11
    assert np.array_equal(offsets[0], offsets[1])


def test_plot_applicants_shows_each_models_points_for_the_right_row_in_the_right_panel():
    card = pd.DataFrame({"a": [1, 2, 3], "b": [-4, -5, -6]}, index=[7, 8, 9])
    boost = card * 10
    figure = explain.plot_applicants(card, boost, {"both": 9, "card only": 7, "xgb only": 8})
    assert [ax.get_title() for ax in figure.axes] == ["both", "card only", "xgb only"]
    for ax, row in zip(figure.axes, (9, 7, 8)):
        bars = {b.get_label(): [patch.get_width() for patch in b] for b in ax.containers}
        assert bars == {"scorecard": card.loc[row].tolist(), "XGBoost": boost.loc[row].tolist()}
    assert [t.get_text() for t in figure.axes[0].get_yticklabels()] == ["a", "b"]
    assert "positive = safer" in figure.get_supxlabel()


def test_explain_main_saves_the_table_and_figures_from_training_rows_only(tmp_path, monkeypatch, capsys):
    single = partial(boosted, n_jobs=1)
    monkeypatch.setattr("src.train.boosted", single)

    def run(df, name):
        data = tmp_path / f"{name}.csv"
        df.set_index("Unnamed: 0").rename_axis(None).to_csv(data)  # blank ID header, as in the real file
        monkeypatch.setattr("src.train.DATA_PATH", data)
        paths = [tmp_path / f"{name}{end}" for end in ("_table.csv", "_summary.png", "_applicants.png")]
        for constant, path in zip(("TABLE_PATH", "SUMMARY_PATH", "APPLICANTS_PATH"), paths):
            monkeypatch.setattr(f"src.explain.{constant}", path)
        explain.main()
        return [path.read_bytes() for path in paths], capsys.readouterr().out

    df = _credit_frame()
    train, holdout = split(df)
    changed = df.copy()
    features = [c for c in df.columns if c not in ("Unnamed: 0", "SeriousDlqin2yrs")]
    changed.loc[holdout.index, features] = 7
    changed.loc[holdout.index, "MonthlyIncome"] = 1e6 + np.arange(len(holdout))
    assert split(changed)[1].index.equals(holdout.index)

    written, printed = run(df, "a")
    assert run(changed, "b") == (written, printed)
    assert b"\r" not in written[0]
    assert written[1].startswith(b"\x89PNG") and written[2].startswith(b"\x89PNG")

    train = clean(train)
    X, y = train.drop(columns="SeriousDlqin2yrs"), train["SeriousDlqin2yrs"]
    card, boost = scorecard().fit(X, y), single().fit(X, y)
    a, b = explain.contributions(card, X), explain.contributions(boost, X)
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "a_table.csv"), explain.compare(a, b), check_dtype=False, atol=1e-6
    )
    declined = (score_points(card, X).sum(axis=1) < 554) & (to_score(boost.predict_proba(X)[:, 1]) < 554)
    observed, chance = explain.agreement(a, b, declined)
    assert f"declined by both {declined.sum()}" in printed
    assert f"same top reason {observed:.1%}, by chance {chance:.1%}" in printed
    assert "interventional SHAP" in printed


def test_agreement_takes_the_costliest_column_not_the_kindest_one():
    # costliest per row: card a a b c, boost a a b a (3 of 4 match); kindest would match only 2 of 4
    card = pd.DataFrame({"a": [-9, -9, 0, 5], "b": [0, 0, -9, 0], "c": [5, 5, 5, -9]})
    boost = pd.DataFrame({"a": [-9, -9, 0, -9], "b": [5, 0, -9, 0], "c": [0, 5, 5, 5]})
    observed, chance = explain.agreement(card, boost, pd.Series(True, index=card.index))
    assert observed == pytest.approx(3 / 4)
    assert chance == pytest.approx(0.5 * 0.75 + 0.25 * 0.25)


def test_contributions_do_not_depend_on_the_column_order_of_x():
    X, y = _explain_data()
    order = ["b", "noise", "a"]
    for model in (scorecard().fit(X, y), _small_xgb().fit(X, y)):
        for background in (None, X.iloc[:50]) if hasattr(model, "get_booster") else (None,):
            expected = explain.contributions(model, X, background)
            swapped = None if background is None else background[order]
            got = explain.contributions(model, X[order], swapped)
            assert list(got.columns) == order
            pd.testing.assert_frame_equal(got, expected[order])


def test_explain_main_draws_each_groups_typical_applicant_with_the_models_in_order(tmp_path, monkeypatch):
    single = partial(boosted, n_jobs=1)
    monkeypatch.setattr("src.train.boosted", single)
    df = _credit_frame()
    data = tmp_path / "data.csv"
    df.set_index("Unnamed: 0").rename_axis(None).to_csv(data)
    monkeypatch.setattr("src.train.DATA_PATH", data)
    for constant in ("TABLE_PATH", "SUMMARY_PATH", "APPLICANTS_PATH"):
        monkeypatch.setattr(f"src.explain.{constant}", tmp_path / f"{constant}.png")
    drawn, real = [], explain.plot_applicants
    monkeypatch.setattr("src.explain.plot_applicants", lambda *args: drawn.extend(args) or real(*args))
    explain.main()

    train = clean(split(df)[0])
    X, y = train.drop(columns="SeriousDlqin2yrs"), train["SeriousDlqin2yrs"]
    card_model, boost_model = scorecard().fit(X, y), single().fit(X, y)
    card, boost = explain.contributions(card_model, X), explain.contributions(boost_model, X)
    by_card = score_points(card_model, X).sum(axis=1) < 554
    by_boost = pd.Series(to_score(boost_model.predict_proba(X)[:, 1]) < 554, index=X.index)
    pd.testing.assert_frame_equal(drawn[0], card)
    pd.testing.assert_frame_equal(drawn[1], boost)
    assert drawn[2] == {
        "Declined by both": explain.typical(card, boost, by_card & by_boost),
        "Declined by the scorecard only": explain.typical(card, boost, by_card & ~by_boost),
        "Declined by XGBoost only": explain.typical(card, boost, by_boost & ~by_card),
    }
