"""Small analytic checks on the full-distribution scoring code."""

import math
import tempfile

import numpy as np
from quality import COUNT, LENGTH, window_scores


def check():
    a = np.tile(np.array([1.0, 0.0], dtype="<f4"), (COUNT, 1))
    b = a[:, ::-1].copy()
    ids = np.zeros(LENGTH, dtype="<i4")
    with tempfile.TemporaryFile() as x, tempfile.TemporaryFile() as y:
        for alt in (a, b):
            x.seek(0)
            y.seek(0)
            a.tofile(x)
            alt.tofile(y)
            x.seek(0)
            y.seek(0)
            metrics = window_scores(x, y, ids, vocab=2)
            assert not x.read(1) and not y.read(1)
            assert metrics["predictions"] == COUNT
            flip = alt is b
            assert metrics["top1_correct"] == (0 if flip else COUNT)
            assert metrics["top1_changes"] == (COUNT if flip else 0)
            assert math.isclose(
                metrics["sum_kl_nats"] / COUNT,
                math.tanh(0.5) if flip else 0,
                abs_tol=1e-14,
            )
            assert math.isclose(
                metrics["sum_nll_nats"] / COUNT,
                math.log1p(math.exp(1 if flip else -1)),
                abs_tol=1e-14,
            )
    print("Paired scores agree with closed-form probabilities at all positions")


if __name__ == "__main__":
    check()
