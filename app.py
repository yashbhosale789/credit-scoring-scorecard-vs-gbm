"""Demo: score one applicant with the WoE scorecard. Run with `streamlit run app.py`."""

import pandas as pd
import streamlit as st

from src.features import LATE_COUNTS
from src.scoring import CUTOFF, applicant_points, decide
from src.train import POINTS_PATH

LATE_30, LATE_60, LATE_90 = LATE_COUNTS
# column -> (label, starting value)
FIELDS = {
    "RevolvingUtilizationOfUnsecuredLines": ("Credit used / credit limit (0.5 = 50%)", 0.3),
    "age": ("Age", 45.0),
    "MonthlyIncome": ("Monthly income", 5000.0),
    "DebtRatio": ("Monthly debt payments / monthly income", 0.3),
    "NumberOfOpenCreditLinesAndLoans": ("Open credit lines and loans", 8.0),
    "NumberRealEstateLoansOrLines": ("Real estate loans or lines", 1.0),
    LATE_30: ("Times 30-59 days late, last 2 years", 0.0),
    LATE_60: ("Times 60-89 days late, last 2 years", 0.0),
    LATE_90: ("Times 90+ days late", 0.0),
    "NumberOfDependents": ("Dependents", 0.0),
}

st.title("Credit scorecard demo")
st.caption(
    "A portfolio demo on a public dataset, not a lending tool."
)
applicant = {
    name: st.number_input(label, min_value=0.0, value=value, key=name)
    for name, (label, value) in FIELDS.items()
}
# a number box with a starting value cannot be left empty, so blank income is a checkbox
if st.checkbox("Income not stated", key="no_income"):
    applicant["MonthlyIncome"] = None
points = applicant_points(pd.read_csv(POINTS_PATH), applicant)
score = int(points.sum())
left, right = st.columns(2)
left.metric(f"Score (cut-off {CUTOFF})", score)
right.metric("Decision", decide(score, applicant))
st.bar_chart(points, horizontal=True, x_label="points", y_label="")
