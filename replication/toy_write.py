"""Fake tensors check group lookup and single head write for either layout."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np

import settings


class Row(np.ndarray):
    @property
    def device(self):
        return "cpu"

    def repeat_interleave(self, repeats, dim):
        return self.repeat(repeats, axis=dim)

    def numel(self):
        return self.size

    def unflatten(self, axis, shape):
        assert axis == -1
        return self.reshape(*self.shape[:-1], *shape)

    def flatten(self, start=0):
        return self.reshape(*self.shape[:start], -1)

    def sum(self, *args, **kw):
        if "keepdim" in kw:
            kw["keepdims"] = kw.pop("keepdim")
        return super().sum(*args, **kw)

    def count_nonzero(self):
        return np.count_nonzero(self)

    def double(self):
        return self.astype(np.float64)

    def float(self):
        return self.astype(np.float32)

    def unsqueeze(self, k):
        return np.expand_dims(self, k)

    def clone(self):
        return self.copy()

    def expand_as(self, other):
        return np.broadcast_to(self, other.shape).view(Row)


def main(label, head):
    write = 22 if label == "qwen2" else 26
    c = settings.bind(label, write=write, query=write + 1, head=head, pattern="placeholder")
    fake = NS(
        no_grad=lambda: lambda f: f,
        float64=np.float64,
        float32=np.float32,
        isfinite=np.isfinite,
        equal=np.array_equal,
        zeros_like=np.zeros_like,
        stack=lambda parts, dim: np.stack(parts, axis=dim),
    )
    fake.bool = bool
    fake.ones = lambda n, dtype, device: np.ones(n, dtype=dtype).view(Row)
    with patch.dict(sys.modules, {"torch": fake, "torch.autograd": NS(forward_ad=None)}):
        import obridge

        obridge.GROUPS = c.groups
        import same_write as sw

        rng = np.random.default_rng(66)
        n = c.start + 8 * 6 + 11
        d = 8
        values = rng.normal(size=(2, c.kv, n, d)).astype("f").view(Row)
        weight = rng.normal(size=(c.heads * d, c.heads * d)).astype("f").view(Row)
        attention = rng.random((2, c.heads, 2, n))
        attention = (attention / attention.sum(-1, keepdims=True)).astype("f").view(Row)
        from positions import SITES
        from selector import contrast_indices

        order = [4, 9, 7, 1, 8, 2, 0, 15]
        score = rng.normal(size=(2, 17))
        for first, target in SITES:
            chosen, others = contrast_indices(order, first, target)
            assert set(others) == set(range(17)) - {order[first - 1], order[target - 1]}
            np.testing.assert_array_equal(
                sw.gaps(score, order, first, target)[:, 0],
                score[:, chosen] - score[:, order[first - 1]],
            )
        idx = np.arange(c.start + 24, c.start + 30)
        out = sw.contribution(attention, values, weight, idx)
        expected = np.zeros_like(out)
        for q in (0, 1):
            for k in idx:
                vec = values[q, head // c.groups, k].astype(float)
                expected[q] += float(attention[q, head, 1, k]) * (
                    weight[:, d * head : d * (head + 1)].astype(float) @ vec
                )
        np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-13)
        baseline = rng.normal(size=(2, 2, c.heads * d)).astype("f").view(Row)
        zero = sw.intervene(baseline, out, "zero")
        send = sw.intervene(baseline, out, "send_N")
        np.testing.assert_array_equal(zero[:, 1], (baseline[:, 1].astype(float) - out).astype("f"))
        np.testing.assert_array_equal(
            send[:, 1], (baseline[:, 1].astype(float) + (out[0] - out)).astype("f")
        )
        np.testing.assert_array_equal(send[:, 0], baseline[:, 0])
        np.testing.assert_array_equal(send[0], baseline[0])
        np.testing.assert_array_equal(sw.intervene(baseline, out, "self"), baseline)
        for width in (6, 7):
            length = c.start + 8 * width + 11
            u = (
                np.delete(np.arange(c.start, c.start + 8 * width).reshape(8, width), 6, 0)
                .reshape(-1)
                .view(Row)
            )
            raw = rng.uniform(0.1, 1, (2, c.heads, 2, length))
            raw[:, :, 0, -1] = 0
            raw = (raw / raw.sum(-1, keepdims=True)).astype("f").view(Row)
            other = raw.clone()
            other[:, :, 1] = np.roll(raw[:, :, 1], 4, axis=-1)
            for arm, detail, share in [("01", other, raw), ("10", raw, other)]:
                result = sw.mix_pair(raw, other, u, width, arm)
                ref = detail.copy()
                total = np.asarray(detail[..., u], dtype="d").sum(-1)
                divisor = np.asarray(share[..., u], dtype="d").sum(-1)
                for indices in u.reshape(7, width):
                    original = np.asarray(detail[..., indices], dtype="d")
                    proportion = np.asarray(share[..., indices], dtype="d").sum(-1) / divisor
                    ref[..., indices] = (total * proportion)[..., None] * (
                        original / original.sum(-1, keepdims=True)
                    )
                np.testing.assert_array_equal(result, ref)
        print(
            "PASS synthetic",
            label,
            "01/10 composition, mass, shares, excluded seventh block, both widths",
        )
    with np.testing.assert_raises(RuntimeError):
        settings.bind(label, write=write, head=head, query=write + 1, pattern="x")
    print(
        "PASS synthetic",
        label,
        "head",
        head,
        "GQA block",
        head // c.groups,
        "W_O slice, N/W same write, zero, identity and immutable binding",
    )
