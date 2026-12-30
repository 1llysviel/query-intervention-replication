"""Menu candidates on a single common, repaired positive half-contrast target."""

from dataclasses import dataclass
import numpy as np
import aim
from settings import current

R, D, H, G = 0, 1, 2, 3
STEPS = tuple(j / 4 for j in range(-8, 9) if j not in (0, 1, 2, 4))


def clipped(num, den):
    assert np.isfinite([num, den]).all() and den >= 0
    if den == 0:
        return 0.0
    if abs(num) >= 2 * den:
        return float(np.copysign(2, num))
    return float(num / den)


@dataclass(frozen=True)
class Moves:
    # No Axis here: it is selected from its own signed grid by row-space fit.
    queries: np.ndarray  # R,D+,H,G then N/W, head, dimension
    scales: np.ndarray  # R,H,G
    losses: np.ndarray  # R,D+,H,G, before casting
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
    num = np.empty_like(cap)
    den = np.empty_like(cap)
    steps = np.empty((3, *cap.shape))
    loss = np.empty((4, *cap.shape))
    raw = np.empty((4, *q0.shape), dtype=np.float32)
    for b in range(2):
        systems = []
        for h in range(cfg.heads):
            p = base[b, h]
            K = key[b, h // cfg.groups] * dim**-0.5
            goal = np.stack([plus[b, h], plus[b, h]])
            M, Y = aim.operator(p, K, goal)
            u = M @ delta[b, h]
            v = Y[:, 0]
            num[b, h] = u @ v
            den[b, h] = u @ u
            steps[0, b, h] = 2.0 if num[b, h] >= 0 else -2.0
            steps[1, b, h] = clipped(num[b, h], den[b, h])
            move, _ = aim.solve(
                M,
                Y,
                cap[b, h],
                base=p,
                centered=aim.center(p, K),
                log_target=aim.center(p, (np.log(goal) - np.log(p)).T),
            )
            raw[D, b, h] = q0[b, h] + move[0]
            loss[D, b, h] = np.linalg.norm(M @ move[0] - v)
            systems.append((u, v))
        steps[2, b] = clipped(num[b].sum(), den[b].sum())
        for h, (u, v) in enumerate(systems):
            for j, k in enumerate((0, 2, 3)):
                z = steps[j, b, h]
                raw[k, b, h] = q0[b, h] + z * delta[b, h]
                loss[k, b, h] = np.linalg.norm(z * u - v)
            tol = 1e-10 * max(1.0, np.linalg.norm(v))
            assert loss[R, b, h] <= min(np.linalg.norm(2 * u - v), np.linalg.norm(-2 * u - v)) + tol
            assert (
                loss[D, b, h] <= loss[H, b, h] + tol
                and loss[H, b, h] <= min(loss[R, b, h], loss[3, b, h]) + tol
            )
        common = sum(loss[3, b] ** 2)
        for z in (-2.0, 0.0, 2.0):
            trial = sum(float((z * u - v) @ (z * u - v)) for u, v in systems)
            assert common <= trial + 1e-10 * max(1.0, trial)
    sent = np.linalg.norm(raw.astype(float) - q0, axis=-1)
    radius = np.stack([cap, cap, abs(steps[1]) * cap * 0.5, abs(steps[2]) * cap * 0.5])
    tol = 3e-7 * (np.linalg.norm(q0, axis=-1) + radius) + 1e-12
    assert np.all(abs(sent - radius) <= tol) and np.all(abs(sent[R] - sent[D]) <= tol[R] + tol[D])
    assert np.array_equal(raw[:, cap == 0], np.broadcast_to(q0[cap == 0], raw[:, cap == 0].shape))
    return Moves(raw, steps, loss, sent, repairs, plus)
