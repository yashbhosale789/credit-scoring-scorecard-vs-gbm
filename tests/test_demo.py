import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.features import LATE_COUNTS, clean
from src.scoring import applicant_points, decide
from src.train import POINTS_PATH, ROOT, points_table, score_points, scorecard

LATE_30, LATE_60, LATE_90 = LATE_COUNTS
APPLICANT = {
    "RevolvingUtilizationOfUnsecuredLines": 0.5,
    "age": 40,
    LATE_30: 0,
    "DebtRatio": 0.3,
    "MonthlyIncome": 5000,
    "NumberOfOpenCreditLinesAndLoans": 8,
    LATE_90: 0,
    "NumberRealEstateLoansOrLines": 1,
    LATE_60: 0,
    "NumberOfDependents": 1,
}


def test_lookup_matches_the_fitted_scorecard_including_edges_and_cleaned_values():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({name: rng.uniform(0, 3, 600) for name in APPLICANT})
    X["age"] = rng.uniform(20, 80, 600)
    X["MonthlyIncome"] = rng.uniform(2, 9000, 600)
    y = pd.Series((rng.random(600) < 1 / (1 + np.exp(-(X.drop(columns=["age", "MonthlyIncome"]).sum(axis=1) - 12)))).astype(int))
    model = scorecard(min_iv=0).fit(X, y)
    table = points_table(model)
    edge = model[0].splits_["age"][0]
    rows = X.head(20).to_dict("records") + [
        {**APPLICANT, "age": edge},
        {**APPLICANT, "age": np.nextafter(edge, 0)},
        {**APPLICANT, "MonthlyIncome": None},
        {**APPLICANT, "MonthlyIncome": 0},
        {**APPLICANT, "RevolvingUtilizationOfUnsecuredLines": 11, LATE_90: 98},
    ]
    for row in rows:
        expected = score_points(model, clean(pd.DataFrame([row], dtype=float))).iloc[0]
        pd.testing.assert_series_equal(
            applicant_points(table, row)[expected.index], expected, check_names=False, check_dtype=False
        )


def test_saved_table_gives_known_points():
    points = applicant_points(pd.read_csv(POINTS_PATH), APPLICANT)
    assert points["RevolvingUtilizationOfUnsecuredLines"] == 51
    assert points["age"] == 52
    assert points[LATE_30] == 64


def test_decision_declines_below_cutoff_and_reviews_incomplete_approvals():
    blank = {**APPLICANT, "MonthlyIncome": None}
    assert decide(553, APPLICANT) == "decline"
    assert decide(553, blank) == "decline"
    assert decide(554, APPLICANT) == "approve"
    assert decide(554, blank) == "manual review"
    assert decide(554, {**APPLICANT, "MonthlyIncome": 1}) == "manual review"


def test_app_scores_the_default_applicant_and_reviews_blank_income():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.metric[1].value == "approve"
    app.checkbox(key="no_income").check().run()
    assert app.metric[1].value == "manual review"
