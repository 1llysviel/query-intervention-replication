from settings import current

"""Frozen session and baseline helpers; no loader."""

import geometry as g
import same_write as sw
import oarms


def context(net, job, palette, identity):
    oarms.b.configure()
    return oarms.Session(net, job, palette, identity)


def origin(s, z, live):
    values = []
    for tr in (z, live):
        assert tr.context == s.context and tr.owner == s.owner
        values.extend(
            [
                tr.raw,
                tr.write,
                tr.delivered,
                tr.residual,
                tr.entering,
                tr.q[current().query],
                tr.key,
                tr.value,
                tr.row,
                tr.heads,
                tr.scores,
            ]
        )
    return oarms.digest([s.owner, s.context, g.pin(*values)])


def array(x):
    return x.detach().cpu().contiguous().numpy()


def effect(s, tr, z):
    return sw.effects(tr, z, s.eight, s.first, s.target)[:, 0:1]
