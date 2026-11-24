import numpy as np
import pandas as pd
import pytest

from src.evaluate import ks_statistic
from src.features import apply_woe, fit_woe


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
