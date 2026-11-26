"""Credit metrics."""

import numpy as np
from sklearn.metrics import roc_curve


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Largest gap between the score CDFs of bads and goods."""
    if len(np.unique(y_true)) < 2:
        raise ValueError("ks_statistic needs both classes in y_true")
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(np.abs(tpr - fpr)))


def main() -> None:
    """Entry point for `python -m ...`."""
    raise NotImplementedError("Write this in Phase 5 of docs/PLAN.md")


if __name__ == "__main__":
    main()
