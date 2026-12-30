"""Whitened row projections onto the image of a radius-two l1 ball. No measurements or values."""

from functools import lru_cache
from itertools import product
import numpy as np

EPS = np.finfo(np.float64).eps
LIMIT = 2.0


@lru_cache(maxsize=2)
def faces(m):
    # On a signed face write a = c + B z, B.T c=0, B.T B=I. Helmert contrasts span its tangent.
    if m not in (3, 4):
        raise ValueError("history or history plus one")
    choices = []
    for support in product((-1, 0, 1), repeat=m):
        signs = np.array(support, dtype=float)
        ids = np.flatnonzero(signs)
        k = len(ids)
        if not k:
            continue
        c = signs * (LIMIT / k)
        basis = np.zeros((m, k - 1))
        for j in range(1, k):
            basis[ids[:j], j - 1] = 1.0
            basis[ids[j], j - 1] = -j
            basis[:, j - 1] *= signs / np.sqrt(j * (j + 1))
        for v in (signs, c, basis):
            v.flags.writeable = False
        choices.append((signs, c, basis))
    return tuple(choices)


def solve(matrix, targets, cutoff):
    if not matrix.shape[1]:
        return np.zeros((0, targets.shape[1]))
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    keep = s > cutoff
    return vh[keep].T @ ((u[:, keep].T @ targets) / s[keep, None])


def certificate(X, y, a):
    """Dual gap for 0.5||y-Xa||^2, and active/inactive KKT residuals in original coordinates."""
    residual = y - X @ a
    z = X.T @ residual
    lam = abs(z).max()
    one = abs(a).sum()
    gap = LIMIT * lam - a @ z
    active = abs(a) > 1e-10
    if one < LIMIT - 1e-10:
        stationarity = lam
    else:
        stationarity = abs(z[active] - lam * np.sign(a[active])).max(initial=0.0)
    return float(one), float(gap), float(stationarity), float(np.linalg.norm(residual))


def fit(X, Y):
    """X [coordinate,reading]; Y [coordinate,01/10]. Return [target,reading] and both residual norms."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    assert X.ndim == 2 and X.shape[1] in (3, 4) and X.shape[0] > 0 and Y.shape == (len(X), 2)
    assert np.isfinite(X).all() and np.isfinite(Y).all()
    # Compress both targets together, preserving the complete objective, including its constant part.
    _, R = np.linalg.qr(np.column_stack((X, Y)), mode="reduced")
    m = X.shape[1]
    A, T = R[:, :m], R[:, m:]
    scale = np.linalg.norm(A, 2)
    cutoff = max(X.shape) * EPS * scale
    free = solve(A, T, cutoff)
    candidates = [[] for _ in range(2)]
    interior = abs(free).sum(0) <= LIMIT
    for j in range(2):
        if interior[j]:
            candidates[j].append(free[:, j])
    if not interior.all():
        for signs, c, B in faces(m):
            a = c[:, None] + B @ solve(A @ B, T - (A @ c)[:, None], cutoff)
            for j in range(2):
                if interior[j] or np.min(signs * a[:, j]) < -128 * EPS:
                    continue
                v = a[:, j].copy()
                if abs(v).sum() > LIMIT:
                    v *= LIMIT / abs(v).sum()
                candidates[j].append(v)
    coefficients = []
    losses = []
    for j, options in enumerate(candidates):
        options = np.stack(options)
        predicted = options @ A.T
        residual = np.linalg.norm(predicted - T[:, j], axis=1)
        # The fitted image is unique even if its coefficients are not. Do not group by objective alone.
        first = int(residual.argmin())
        image_tol = 512 * EPS * max(scale, np.linalg.norm(T[:, j]), np.finfo(float).tiny)
        equivalent = np.flatnonzero(np.linalg.norm(predicted - predicted[first], axis=1) <= image_tol)
        i = min(equivalent, key=lambda k: (float(options[k] @ options[k]), int(k)))
        v = options[i]
        one, gap, stationarity, loss = certificate(X, Y[:, j], v)
        tolerance = 1e-10 * max(1.0, scale * (np.linalg.norm(Y[:, j]) + 2 * scale))
        assert np.isfinite([one, gap, stationarity, loss]).all()
        assert one <= LIMIT + 1e-13 and abs(gap) <= tolerance and stationarity <= tolerance
        coefficients.append(v)
        losses.append(loss)
    return np.stack(coefficients), np.asarray(losses)
