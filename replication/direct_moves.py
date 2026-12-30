"""Only D+ and the fixed signed grid; no alternative probes or scores."""

from dataclasses import dataclass
import numpy as np
import aim
from settings import current

STEPS = tuple(j / 4 for j in range(-8, 9) if j not in (0, 1, 2, 4))


@dataclass(frozen=True)
class Moves:
    query: np.ndarray
    lengths: np.ndarray
    halvings: np.ndarray
    target: np.ndarray


def solve(q0, q1, key, base, controls):
    cfg = current()
    dim = q0.shape[-1]
    n = base.shape[-1]
    assert q0.shape == q1.shape == (2, cfg.heads, dim) and key.shape == (2, cfg.kv, n, dim)
    assert base.shape == (2, cfg.heads, n) and controls.shape == (2, 2, cfg.heads, n)
    for v in (q0, q1, key, base, controls):
        assert v.dtype == np.float64 and np.isfinite(v).all()
    assert np.array_equal(q0, q0.astype("f")) and np.array_equal(q1, q1.astype("f"))
    # Only D+ needs positivity repair. Each head uses the first feasible dyadic step.
    half = (controls[:, 1] - controls[:, 0]) * 0.5
    repairs = np.zeros(base.shape[:2], int)
    while (bad := ((base + half) <= 0).any(-1)).any():
        assert repairs.max() < 1076
        repairs += bad
        half[bad] *= 0.5
    plus = base + half
    assert ((base + 2 * half)[repairs > 0] <= 0).any(-1).all()
    delta = q1 - q0
    cap = 2 * np.linalg.norm(delta, axis=-1)
    raw = np.empty_like(q0, dtype=np.float32)
    for b in range(2):
        for h in range(cfg.heads):
            p = base[b, h]
            K = key[b, h // cfg.groups] * dim**-0.5
            goal = np.stack([plus[b, h], plus[b, h]])
            M, Y = aim.operator(p, K, goal)
            move, _ = aim.solve(
                M,
                Y,
                cap[b, h],
                base=p,
                centered=aim.center(p, K),
                log_target=aim.center(p, (np.log(goal) - np.log(p)).T),
            )
            raw[b, h] = q0[b, h] + move[0]
    sent = np.linalg.norm(raw.astype(float) - q0, axis=-1)
    tol = 3e-7 * (np.linalg.norm(q0, axis=-1) + cap) + 1e-12
    assert np.all(abs(sent - cap) <= tol) and np.array_equal(raw[cap == 0], q0[cap == 0])
    return Moves(raw, sent, repairs, plus)
