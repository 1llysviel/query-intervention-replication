"""Synthetic CPU check only. Never imported by the model path."""

import numpy as np, hashlib
from types import SimpleNamespace as NS

cfg = None


class T(np.ndarray):
    @property
    def device(self):
        return "cpu"

    def to(self, _):
        return self

    def clone(self):
        return self.copy()

    def detach(self):
        return self

    def cpu(self):
        return self

    def double(self):
        return self.astype(float)

    def float(self):
        return self.astype("f")

    def contiguous(self):
        return tensor(np.ascontiguousarray(self))

    def numpy(self):
        return np.asarray(self)

    def long(self):
        return self.astype(np.int64)

    def norm(self, dim):
        return tensor(np.linalg.norm(np.asarray(self), axis=dim))

    def abs(self):
        return abs(self)


def tensor(a):
    return np.asarray(a).view(T)


def row(q, key, mask):
    k = key.repeat(cfg.groups, axis=1).double()
    logit = (q.double() @ k.swapaxes(-1, -2)) / np.sqrt(q.shape[-1]) + mask
    v = np.exp(logit - logit.max(-1, keepdims=True))
    return tensor(v / v.sum(-1, keepdims=True))


def mix(r, s, items):
    z = r.copy()
    total = r[..., items.ravel()].sum(-1)
    other = s[..., items.ravel()].sum(-1)
    for ix in items:
        z[..., ix] = r[..., ix] * (total * s[..., ix].sum(-1) / (other * r[..., ix].sum(-1)))[..., None]
    return tensor(np.where((r == s).all(-1, keepdims=True), r, z))


def pin(*args):
    return hashlib.sha256(b"".join(a.tobytes() for a in args)).hexdigest()


shim = NS(
    Tensor=T,
    no_grad=lambda: lambda f: f,
    float32=np.float32,
    float64=np.float64,
    int64=np.int64,
    equal=np.array_equal,
    isfinite=np.isfinite,
    stack=lambda e, dim=0: tensor(np.stack(e, dim)),
    cat=lambda e, dim: tensor(np.concatenate(e, dim)),
    where=lambda *args: tensor(np.where(*args)),
    from_numpy=tensor,
    zeros=lambda shape, dtype, device: tensor(np.zeros(shape, dtype=dtype)),
)
