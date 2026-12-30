"""Post-rotation query selector. Pure query/key geometry: no model, V, answer or outcome channel."""

import hashlib
import torch as t


def pin(*values):
    h = hashlib.sha256()
    for value in values:
        h.update(str((value.dtype, tuple(value.shape))).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def probabilities(query, key, mask):
    # Same FP32 input shape and operation order as the eager attention row.
    assert query.ndim == 4 and key.ndim == 4 and query.dtype == key.dtype == t.float32
    assert query.shape[0] == key.shape[0] and query.shape[-1] == key.shape[-1]
    assert query.shape[1] % key.shape[1] == 0
    k = key.repeat_interleave(query.shape[1] // key.shape[1], dim=1)
    row = t.softmax(
        (query @ k.transpose(2, 3)) * (query.shape[-1] ** -0.5) + mask, dim=-1, dtype=t.float32
    )
    assert t.isfinite(row).all() and not row.masked_select(mask.isneginf()).count_nonzero()
    return row


def target(base, donor, groups):
    # Each group is a contiguous item, excluding item seven. Only inter-item shares are donated.
    assert groups.ndim == 2 and groups.shape[0] == 7 and groups.unique().numel() == groups.numel()
    assert groups.min() >= 0 and groups.max() < base.shape[-1]
    u = groups.flatten()
    a = base[..., u].double().unflatten(-1, groups.shape)
    b = donor[..., u].double().unflatten(-1, groups.shape)
    mass = a.sum(-1)
    total = a.flatten(-2).sum(-1, keepdim=True)
    donor_mass = b.sum(-1)
    assert (mass > 0).all() and (donor_mass > 0).all()
    desired = (total * (donor_mass / b.flatten(-2).sum(-1, keepdim=True)))[..., None] * (
        a / mass[..., None]
    )
    out = base.clone()
    out[..., u] = desired.flatten(-2).to(base.dtype)
    assert not ((desired > 0) & (desired.to(base.dtype) == 0)).any()
    out = t.where((base == donor).all(-1, keepdim=True), base, out)
    return out


def finite64(query, key, mask):
    assert query.dtype == key.dtype == t.float32
    k = key.double().repeat_interleave(query.shape[1] // key.shape[1], dim=1)
    row = t.softmax(
        (query.double() @ k.transpose(-1, -2)) * query.shape[-1] ** -0.5 + mask.double(), dim=-1
    )
    assert t.equal(row > 0, mask.isfinite().expand_as(row)) and t.isfinite(row).all()
    return row
