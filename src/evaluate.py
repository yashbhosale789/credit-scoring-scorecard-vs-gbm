"""Credit metrics."""

import numpy as np


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Largest gap between the score CDFs of bads and goods."""
    raise NotImplementedError


def main() -> None:
    """Entry point for `python -m ...`."""
    raise NotImplementedError("Write this in Phase 5 of docs/PLAN.md")


if __name__ == "__main__":
    main()
