import importlib

import pytest

MODULES = [
    "numpy",
    "pandas",
    "matplotlib",
    "sklearn",
    "xgboost",
    "optbinning",
    "shap",
    "src.features",
    "src.train",
    "src.evaluate",
    "src.explain",
]


@pytest.mark.parametrize("name", MODULES)
def test_imports(name):
    importlib.import_module(name)
