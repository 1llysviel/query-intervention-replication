"""One Q/K-selected Axis and D+, each using its own fifth reading."""

import numpy as np
from direct_moves import STEPS
import pooled

AXIS, D = 0, 1
EXTRA = METHODS = 2
assert len(STEPS) == 13


def fit(base, history, extras, targets):
    """Nominal rows only: ordered axis13, D+. Controls ordered 01,10."""
    assert base.ndim == 2 and history.shape == (3, *base.shape)
    assert extras.shape == (14, *base.shape) and targets.shape == (2, *base.shape)
    for rows in (base, history, extras, targets):
        assert rows.dtype == np.float64 and (rows > 0).all() and np.isfinite(rows).all()
        assert abs(rows.sum(-1) - 1).max() < 1e-12

    def white(rows):
        return ((rows - base) / np.sqrt(base)).reshape(len(rows), -1).T

    x, y = white(history), white(targets)
    _, reference = pooled.fit(x, y)
    rows = [pooled.fit(np.column_stack((x, column)), y) for column in white(extras).T]
    coef, residual = map(np.stack, zip(*rows, strict=True))
    assert (residual <= reference + 1e-10 * (1 + reference)).all() and (
        abs(coef).sum(-1) <= 2 + 1e-13
    ).all()
    step = int(residual[:13].max(-1).argmin())
    return coef[[step, 13]], residual[[step, 13]], step, residual[:13]


def compress(history, coef):
    """Preserve the FP64 history increment before adding the candidate's own increment."""
    assert history.shape == (2, 4) and coef.shape == (2, METHODS, 2, 4)
    assert all(x.dtype == np.float64 and np.isfinite(x).all() for x in (history, coef))
    assert (abs(coef).sum(-1) <= 2 + 1e-13).all()
    shift = np.empty((2, METHODS, 2))
    for u, m in np.ndindex(2, METHODS):
        shift[u, m] = coef[u, m, :, :3] @ (history[u, 1:] - history[u, 0])
    return np.stack((shift, coef[..., 3]), axis=-1)


def decode(history, extras, compact):
    assert (
        history.shape == (2, 4) and extras.shape == (2, EXTRA) and compact.shape == (2, METHODS, 2, 2)
    )
    assert all(x.dtype == np.float64 and np.isfinite(x).all() for x in (history, extras, compact))
    pred = np.empty((2, METHODS, 2))
    for u, m in np.ndindex(2, METHODS):
        shift = compact[u, m, :, 0].copy()
        shift += compact[u, m, :, 1] * (extras[u, m] - history[u, 0])
        pred[u, m] = history[u, 0] + shift
    assert np.isfinite(pred).all()
    return pred


def evaluate(history, estimates, truth, axis):
    """Scoring only. Direct paired difference; endpoint ties contribute no errors."""
    n = len(history)
    assert (
        history.shape == (n, 2, 4)
        and estimates.shape == (n, 2, METHODS, 2)
        and truth.shape == (n, 2, 2)
    )
    assert all(x.dtype == np.float64 and np.isfinite(x).all() for x in (history, estimates, truth))
    valid = np.empty((n, 2), bool)
    actual = valid.copy()
    labels = np.empty((n, 2, METHODS), bool)
    for i, u in np.ndindex(n, 2):
        ratios = [
            float(v).as_integer_ratio()
            for v in (*history[i, u, [0, 3]], *truth[i, u], *estimates[i, u].flat)
        ]
        den = max(q for p, q in ratios)
        a, b, y, x, *v = (p * (den // q) for p, q in ratios)
        s = (b > a) - (b < a)
        c = a + b
        valid[i, u] = bool(s)
        actual[i, u] = s * (2 * x - c) > 0 and s * (c - 2 * y) > 0
        assert actual[i, u] == (s * (x - y) > abs(c - x - y))
        labels[i, u] = [
            s * (2 * v[2 * j + 1] - c) > 0 and s * (c - 2 * v[2 * j]) > 0 for j in range(METHODS)
        ]
        for j in range(METHODS):
            a01, a10 = v[2 * j : 2 * j + 2]
            assert labels[i, u, j] == (s * (a10 - a01) > abs(c - a01 - a10))
    errors = ((labels != actual[..., None]) & valid[..., None]).astype(np.int64)
    assert axis.shape == (n, 2) and axis.dtype.kind in "iu" and ((axis >= 0) & (axis < 13)).all()
    net = errors[:, :, AXIS] - errors[:, :, D]
    assert not errors[~valid].any()
    return dict(valid=valid, error=errors, net=net)
