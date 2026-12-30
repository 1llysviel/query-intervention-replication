"""Fixed finite-menu lower bound. Predictions never see the labels or other fifth readings."""

import numpy as np
from menu_moves import STEPS
import pooled

G, H, R, D, HISTORY = 13, 14, 15, 16, 17
EXTRA = D + 1
METHODS = EXTRA + 1
AXIAL = (*range(D), HISTORY)
assert len(STEPS) == 13 and len(AXIAL) == 17 and D not in AXIAL


def fit(base, history, extras, targets):
    """One question, ordered axis13, G, H, R, D+, history. Controls ordered 01,10."""
    assert base.ndim == 2 and history.shape == (3, *base.shape)
    assert extras.shape == (EXTRA, *base.shape) and targets.shape == (2, *base.shape)
    for rows in (base, history, extras, targets):
        assert rows.dtype == np.float64 and (rows > 0).all() and np.isfinite(rows).all()
        assert abs(rows.sum(-1) - 1).max() < 1e-12

    def white(rows):
        return ((rows - base) / np.sqrt(base)).reshape(len(rows), -1).T

    x, y = white(history), white(targets)
    old, reference = pooled.fit(x, y)
    rows = [pooled.fit(np.column_stack((x, column)), y) for column in white(extras).T]
    rows.append((np.pad(old, ((0, 0), (0, 1))), reference))
    coef, residual = map(np.stack, zip(*rows, strict=True))
    assert (residual <= reference + 1e-10 * (1 + reference)).all() and (
        abs(coef).sum(-1) <= 2 + 1e-13
    ).all()
    return coef, residual, int(residual[:13].max(-1).argmin()), residual[:13]


def compress(history, coef):
    """Preserve the FP64 history increment before adding the candidate's own increment."""
    assert history.shape == (2, 4) and coef.shape == (2, METHODS, 2, 4)
    assert all(x.dtype == np.float64 and np.isfinite(x).all() for x in (history, coef))
    assert not coef[:, HISTORY, :, 3].any() and (abs(coef).sum(-1) <= 2 + 1e-13).all()
    shift = np.empty((2, METHODS, 2))
    for u, m in np.ndindex(2, METHODS):
        shift[u, m] = coef[u, m, :, :3] @ (history[u, 1:] - history[u, 0])
    return np.stack((shift, coef[..., 3]), axis=-1)


def decode(history, extras, compact):
    assert (
        history.shape == (2, 4) and extras.shape == (2, EXTRA) and compact.shape == (2, METHODS, 2, 2)
    )
    assert all(x.dtype == np.float64 and np.isfinite(x).all() for x in (history, extras, compact))
    assert not compact[:, HISTORY, :, 1].any()
    pred = np.empty((2, METHODS, 2))
    for u, m in np.ndindex(2, METHODS):
        shift = compact[u, m, :, 0].copy()
        if m != HISTORY:
            shift += compact[u, m, :, 1] * (extras[u, m] - history[u, 0])
        pred[u, m] = history[u, 0] + shift
    assert np.isfinite(pred).all()
    return pred


def evaluate(history, estimates, truth, axis):
    """Scoring only. Minimize over whole binary verdicts per input, never per arm or per table."""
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
        labels[i, u] = [
            s * (2 * v[2 * j + 1] - c) > 0 and s * (c - 2 * v[2 * j]) > 0 for j in range(METHODS)
        ]
    errors = ((labels != actual[..., None]) & valid[..., None]).astype(np.int64)
    bound = errors[:, :, AXIAL].min(-1)
    assert np.array_equal(
        bound.astype(bool), valid & (labels[:, :, AXIAL] != actual[..., None]).all(-1)
    )
    net = bound - errors[:, :, D]
    assert (net[..., None] <= errors[:, :, AXIAL] - errors[:, :, D, None]).all()
    assert axis.shape == (n, 2) and axis.dtype.kind in "iu" and ((axis >= 0) & (axis < 13)).all()
    selected = np.take_along_axis(errors, axis[..., None], axis=2)[..., 0]
    grid = errors[:, :, (*range(13), HISTORY)].min(-1)
    assert (bound <= grid).all() and (grid <= selected).all()
    opposed = labels[:, :, AXIAL].any(-1) & ~labels[:, :, AXIAL].all(-1)
    assert not bound[opposed].any()
    plus = (bound == 1) & (errors[:, :, D] == 0)
    minus = (bound == 0) & (errors[:, :, D] == 1)
    assert np.array_equal(net, plus.astype(int) - minus.astype(int))
    assert np.array_equal(net.sum(1), plus.sum(1) - minus.sum(1))
    return dict(
        valid=valid,
        actual=actual,
        labels=labels,
        error=errors,
        bound=bound,
        grid=grid,
        axis=selected,
        net=net,
    )
