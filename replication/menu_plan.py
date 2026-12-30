import numpy as np
import torch as t
from settings import current
import geometry as g
import menu_moves as five, menu_fit as choice
from experiment import Plan


@t.no_grad()
def design(q0, q1, key, mask, items):
    cfg = current()
    assert (cfg.model_type, cfg.write, cfg.query, cfg.heads, cfg.kv) in (
        ("qwen2", 22, 23, 28, 4),
        ("llama", 26, 27, 32, 8),
    )
    assert 0 <= cfg.head < cfg.heads and (cfg.model_type != "qwen2" or cfg.head == 1)
    assert q0.shape == q1.shape and q0.shape[:3] == (2, cfg.heads, 2)
    assert key.shape[:2] == (2, cfg.kv) and q0.dtype == q1.dtype == key.dtype == t.float32
    assert t.equal(q0[:, :, 0], q1[:, :, 0]) and (mask[..., 1, :] == 0).all()

    def cpu(v):
        return v.detach().double().contiguous().cpu().numpy()

    def nominal(query):
        return g.finite64(query, key, mask)[:, :, 1]

    p, l = nominal(q0), nominal(q1)
    targets = t.stack((g.target(l, p, items), g.target(p, l, items)), dim=1)
    moves = five.solve(*(cpu(v) for v in (q0[:, :, 1], q1[:, :, 1], key, p, targets)))
    z = q0[:, :, 1].double()
    delta = q1[:, :, 1].double() - z

    def line(factor):
        q = q0.clone()
        q[:, :, 1] = (z + factor * delta).float()
        radius = abs(factor) * delta.norm(dim=-1)
        assert (
            abs((q[:, :, 1].double() - z).norm(dim=-1) - radius)
            <= 3e-7 * (z.norm(dim=-1) + radius) + 1e-12
        ).all()
        return q

    history = (q0, line(0.25), line(0.5), q1)
    lines = tuple(line(v) for v in five.STEPS)
    probes = []
    for raw in moves.queries:
        q = q0.clone()
        q[:, :, 1] = t.from_numpy(raw).to(q0.device)
        probes.append(q)

    def rows(qs):
        return cpu(t.stack([nominal(v) for v in qs], dim=1))

    # five.solve returns R,D+,H,G; expose all 13 grid points, then G,H,R,D+.
    probes = (*lines, probes[3], probes[2], probes[0], probes[1])
    bank = (cpu(p), rows(history[1:]), rows(probes), cpu(targets))
    fitted = [choice.fit(*args) for args in zip(*bank, strict=True)]
    a, r, step, line_residual = [np.stack(x) for x in zip(*fitted, strict=True)]
    assert len(probes) == choice.EXTRA and all(t.equal(q[:, :, 0], q0[:, :, 0]) for q in probes)
    tag = g.pin(
        *lines,
        *(
            t.from_numpy(v)
            for v in (*bank, moves.target, moves.halvings, moves.scales, moves.losses, moves.lengths)
        ),
    )
    return Plan(history, tuple(probes), a, r, step, tag, line_residual)
