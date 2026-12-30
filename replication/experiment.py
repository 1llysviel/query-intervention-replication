"""Commit Q/K geometry before extra readings, then use a separate observer."""

from dataclasses import dataclass
import numpy as np
import torch as t
from settings import current
import geometry as g
import context as ctx, same_write as sw
from oarms import b


@dataclass(frozen=True)
class Plan:
    history: tuple
    probes: tuple
    coef: np.ndarray
    residual: np.ndarray
    step: np.ndarray
    geometry: str
    line_residual: np.ndarray

    def pin(self):
        assert (
            self.step.shape == (2,)
            and self.coef.shape[1] in (2, 18)
            and self.coef.shape == (2, self.coef.shape[1], 2, 4)
            and self.residual.shape == (2, self.coef.shape[1], 2)
        )
        return g.pin(
            *self.history,
            *self.probes,
            t.from_numpy(self.coef),
            t.from_numpy(self.residual),
            t.from_numpy(self.step),
            t.from_numpy(self.line_residual),
            t.from_numpy(np.frombuffer(bytes.fromhex(self.geometry), np.uint8).copy()),
        )


@t.no_grad()
def forecast(net, job, palette, identity, commit, design, choice):
    s = ctx.context(net, job, palette, identity)
    native = sw.run(s, "native")
    z = sw.run(s, "zero")
    fill = sw.run(s, "self", zero=z)
    live = sw.run(s, "send_N", zero=z)
    for k in ("raw", "delivered", "residual", "entering", "scores", "row", "heads"):
        assert t.equal(getattr(native, k), getattr(fill, k)) and t.equal(
            getattr(native, k)[0], getattr(live, k)[0]
        )
    assert live.write is z.write
    mask = b.mask_for(s.bank.shape[-2], 2, net.device)
    items = b.indices(s.w, net.device, 7)[1].reshape(7, s.w)
    m = design(z.q[current().query], live.q[current().query], live.key, mask, items)
    base = ctx.origin(s, z, live)
    plan = m.pin()
    seen = []

    def read(q, code="probe"):
        tr = (
            live
            if code == "11"
            else sw.run(
                s, "send_N", zero=z, schedule="single", code=code, probe=q if code == "probe" else None
            )
        )
        sw.check_entry(live, tr)
        assert t.equal(tr.row, g.probabilities(q, live.key, mask))
        value = ctx.array(ctx.effect(s, tr, z)[:, 0]).copy()
        assert value.shape == (2,) and np.isfinite(value).all()
        for old, score in seen:
            for i in (0, 1):
                if t.equal(old[i], q[i]):
                    assert score[i] == value[i]
        seen.append((q, value))
        return value

    h = np.stack(
        [read(q, k) for q, k in zip(m.history, ("00", "probe", "probe", "11"), strict=True)], axis=1
    )
    assert m.pin() == plan and ctx.origin(s, z, live) == base
    compact = choice.compress(h, m.coef)
    token = commit(job["i"], base, plan, m.geometry, h, m.step, compact, m.line_residual, m.coef)
    assert token and m.pin() == plan
    extra = np.stack([read(q) for q in m.probes], axis=1)
    assert m.pin() == plan and ctx.origin(s, z, live) == base
    return token, base, h, extra, choice.decode(h, extra, compact)


@t.no_grad()
def observe(net, job, palette, identity, base):
    s = ctx.context(net, job, palette, identity)
    z = sw.run(s, "zero")
    live = sw.run(s, "send_N", zero=z)
    assert ctx.origin(s, z, live) == base
    result = []
    for code in ("01", "10"):
        tr = sw.run(s, "send_N", zero=z, schedule="single", code=code)
        sw.check_entry(live, tr)
        result.append(ctx.array(ctx.effect(s, tr, z)[:, 0]))
    for code in ("00", "11", "01", "10"):
        tr = sw.run(s, "zero", zero=z, schedule="single", code=code)
        sw.check_entry(z, tr)
        assert (
            t.equal(tr.row, z.row)
            and t.equal(tr.scores, z.scores)
            and all(t.equal(tr.q[k], z.q[k]) for k in tr.q)
        )
    return np.stack(result, axis=1)
