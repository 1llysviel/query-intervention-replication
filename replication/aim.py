"""Finite-query controls. CPU FP64, one head at a time. No value, readout or task fields."""

import numpy as np


def center(base, columns):
    # Translation invariance is exact in real arithmetic; subtract a row first so a constant key is exactly zero.
    relative = columns - columns[:1]
    return relative - base @ relative


def operator(base, scaled_keys, targets):
    """base [n], scaled_keys [n,d], targets [2,n], all on the same visible support."""
    assert base.ndim == 1 and scaled_keys.ndim == 2 and scaled_keys.shape[0] == len(base)
    assert targets.shape == (2, len(base))
    assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in (base, scaled_keys, targets))
    assert (base > 0).all() and (targets > 0).all() and abs(base.sum() - 1) < 1e-12
    assert np.max(np.abs(targets.sum(1) - 1)) < 1e-12
    root = np.sqrt(base)[:, None]
    logratio = (np.log(targets) - np.log(base)[None, :]).T
    return root * center(base, scaled_keys), root * center(base, logratio)


def kernel_axis(v):
    """Project the coordinate with largest remaining squared length into ker(M)."""
    assert v.ndim == 2 and v.shape[0] < v.shape[1]
    index = int(np.argmax(1 - (v * v).sum(0)))
    e = np.zeros(v.shape[1])
    e[index] = 1
    for _ in range(2):
        e -= v.T @ (v @ e)
    length = np.linalg.norm(e)
    assert length > 1e-10
    return e / length


def on_ball(s, uy, radius):
    assert radius > 0 and len(s) > 0 and (s > 0).all()
    rhs = s * uy

    def coeff(lam):
        return rhs / (s * s + lam)

    lo = 0.0
    hi = float(np.linalg.norm(rhs) / radius)
    assert np.isfinite(hi) and hi > 0
    for _ in range(100):
        mid = (lo + hi) / 2
        if np.linalg.norm(coeff(mid)) > radius:
            lo = mid
        else:
            hi = mid
    z = coeff(hi)
    assert abs(np.linalg.norm(z) - radius) <= 1e-10 * radius
    return z, hi


def solve(M, Y, radius, *, base=None, centered=None, log_target=None):
    assert M.ndim == Y.ndim == 2 and M.shape[0] == Y.shape[0] and Y.shape[1] == 2
    assert M.dtype == Y.dtype == np.float64 and np.isfinite(M).all() and np.isfinite(Y).all()
    assert np.isfinite(radius) and radius >= 0
    u, s, vh = np.linalg.svd(M, full_matrices=False)
    cutoff = np.finfo(np.float64).eps * max(M.shape) * s[0]
    secondary = 1e-10 * s[0]
    looser = int((s > secondary).sum())
    if base is None:  # test-only abstract linear systems
        centered, log_target = M, Y
    else:
        assert centered.shape == M.shape and log_target.shape == Y.shape
    rank = int((s > cutoff).sum())
    v = vh[:rank]
    s = s[:rank]
    uy = u[:, :rank].T @ Y
    nullity = M.shape[1] - rank
    axis = kernel_axis(v) if nullity else None
    results = []
    moves = []
    for j, y in enumerate(Y.T):
        x0 = v.T @ (uy[:, j] / s)
        length = float(np.linalg.norm(x0))
        mismatch = float(np.linalg.norm(M @ x0 - y))
        ynorm = float(np.linalg.norm(y))
        target_norm = float(np.max(np.abs(log_target[:, j])))

        def assess(vector, j=j, target_norm=target_norm):
            inf_error = float(np.max(np.abs(centered @ vector - log_target[:, j])))
            norm = float(np.linalg.norm(vector))
            compatible = inf_error <= 1e-8 * max(1.0, target_norm)
            within = norm <= radius * (1.0 + 1e-8) if radius else target_norm == 0.0
            reachable = (
                compatible
                and within
                and (radius == 0 or abs(norm - radius) <= radius * 1e-8 or nullity > 0)
            )
            return inf_error, bool(compatible), bool(within), bool(reachable)

        err, compatible, within, reachable = assess(x0)
        alt = v[:looser].T @ (uy[:looser, j] / s[:looser])
        alt_err, alt_ok, alt_within, alt_reach = assess(alt)
        pad_error = 0.0
        branch = "zero"
        lam = 0.0
        moved = np.zeros_like(x0)
        if radius > 0:
            if length > radius:
                z, lam = on_ball(s, uy[:, j], radius)
                moved = v.T @ z
                branch = "boundary"
            elif length == radius:
                moved = x0
                branch = "equal"
            else:
                if axis is None:
                    raise ValueError("short solution with no null direction")
                moved = x0 + np.sqrt((radius - length) * (radius + length)) * axis
                branch = "pad"
                assert np.linalg.norm(M @ (moved - x0)) <= 1e-10 * (1 + radius * np.linalg.norm(M))
        assert np.isfinite(moved).all() and abs(np.linalg.norm(moved) - radius) <= 1e-10 * max(
            radius, 1e-15
        )
        if branch == "pad":
            pad_error = float(np.linalg.norm(centered @ (moved - x0), ord=np.inf))
            assert pad_error <= 1e-8 * max(1.0, target_norm)
        assert np.isfinite([length, err, alt_err, ynorm, mismatch, pad_error]).all()
        results.append(
            dict(
                rank=rank,
                nullity=nullity,
                compatible=bool(compatible),
                within=bool(within),
                reachable=reachable,
                log_error=err,
                log_norm=target_norm,
                pad_error=pad_error,
                cutoff=float(cutoff),
                sensitivity_cutoff=float(secondary),
                alt_rank=looser,
                alt_error=alt_err,
                alt_compatible=alt_ok,
                alt_within=alt_within,
                alt_reachable=alt_reach,
                minimum=length,
                radius=float(radius),
                ratio=length / radius if radius > 0 else None,
                residual=mismatch,
                target=ynorm,
                achieved=float(np.linalg.norm(M @ moved - y)),
                branch=branch,
                ridge=float(lam),
            )
        )
        moves.append(moved)
    return np.stack(moves), results
