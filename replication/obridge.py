from settings import current
import hashlib
from unittest.mock import patch
import numpy as np
import torch as t
from torch.autograd import forward_ad as ad

qq = None
LAYERS, GROUPS, START = None, None, None


def configure():
    global qq, LAYERS, GROUPS, START
    cfg = current()
    LAYERS, GROUPS, START = cfg.layers, cfg.groups, cfg.start
    if cfg.model_type == "qwen2":
        from transformers.models.qwen2 import modeling_qwen2 as selected
    elif cfg.model_type == "llama":
        from transformers.models.llama import modeling_llama as selected
    else:
        raise ValueError("unsupported model")
    qq = selected


def arr(x):
    return ad.unpack_dual(x).primal.detach().cpu().contiguous().numpy()


def sha(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def sig(x):
    return [x.dtype.str, list(x.shape), sha(x)]


value = lambda x: ad.unpack_dual(x).primal
rep = lambda x: x.repeat_interleave(GROUPS, 1)
rot = lambda x, c, s: x * c + qq.rotate_half(x) * s


def mask_for(n, d, dev):
    m = t.zeros(1, 1, d, n + d, device=dev, dtype=t.float32)
    return m.masked_fill(t.ones_like(m, dtype=t.bool).triu(n + 1), -t.inf)


def capture(net, ids, w, g):
    assert g in ("A", "B") and w in (6, 7)
    n = START + 8 * w
    assert ids.shape == (2, n) and g == "B"
    L = slice(START, n)
    native = qq.eager_attention_forward
    rope = qq.apply_rotary_pos_emb
    pre = []
    bank = []
    cs = []

    def rotate(q, k, cos, sin, *args, **kw):
        co = cos[:, None].expand(2, 1, n, k.shape[-1])
        si = sin[:, None].expand_as(co)
        query, key = rope(q, k, cos, sin, *args, **kw)
        assert t.equal(key, rot(k, co, si)) and t.equal(co[0], co[1]) and t.equal(si[0], si[1])
        pre.append(arr(k[..., L, :]))
        cs.append(arr(t.stack([co[..., L, :], si[..., L, :]])))
        return (query, key)

    def site(mod, q, k, v, m, *args, **kw):
        assert mod.layer_idx == len(bank) == len(cs) - 1 and q.shape[-2] == k.shape[-2] == n
        assert ((m == 0) == ~t.ones(n, n, dtype=t.bool, device=ids.device).triu(1)).all()
        bank.append(arr(t.stack([k, v])))
        return native(mod, q, k, v, m, *args, **kw)

    with (
        patch.object(qq, "apply_rotary_pos_emb", rotate),
        patch.object(qq, "eager_attention_forward", site),
    ):
        net.model(input_ids=ids, use_cache=False)
    assert len(bank) == LAYERS
    return (np.stack(bank), np.stack(pre), np.stack(cs))


def question(net, bank, ids):
    assert ids.shape == (2, 9)
    n = bank[0].shape[-2]
    dev = ids.device
    pos = t.arange(n, n + 9, device=dev)[None]
    mask = mask_for(n, 9, dev)
    native = qq.eager_attention_forward
    states = []
    records = []

    def site(mod, q, k, v, _, *args, **kw):
        l = mod.layer_idx
        assert l == len(states) and q.shape[-2] == 9 and (mod.num_key_value_groups == GROUPS)
        original = t.from_numpy(bank[l]).to(dev)
        block = original
        key = t.cat([block[0], k], -2)
        val = t.cat([block[1], v], -2)
        out, row = native(mod, q, key, val, mask, *args, **kw)
        assert not value(row).triu(n + 1).count_nonzero()
        states.append(arr(t.stack([value(k), value(v)])))
        rec = dict(
            used=np.array(
                [sha(arr(x)) for x in (key, val, k, v, q, row, out)]
                + [
                    sha(arr(r))
                    for x in block
                    for sl in (slice(0, START - 4), slice(START - 4, START), slice(START, None))
                    for r in x[..., sl, :]
                ],
                "S64",
            )
        )
        records.append(rec)
        return (out, row)

    with patch.object(qq, "eager_attention_forward", site):
        net.model(input_ids=ids, position_ids=pos, use_cache=False)
    assert len(states) == LAYERS
    return (np.stack(states), np.stack([x["used"] for x in records]))


def H(x):
    return np.frombuffer(hashlib.sha256(arr(x).tobytes()).digest(), "u1")


def join(*xs):
    return np.frombuffer(hashlib.sha256(b"".join((H(x).tobytes() for x in xs))).digest(), "u1")


def indices(w, dev, g):
    assert 1 <= g <= 8
    table = t.arange(START, START + 8 * w, device=dev).view(8, w)
    return (table, table[[k for k in range(8) if k != g - 1]].flatten())


def split(row, U, w, source):
    assert row.dtype == t.float32 and U.numel() == 7 * w
    v = row[..., U].double().unflatten(-1, (7, w))
    assert (v >= 0).all() and t.isfinite(v).all()
    block = v.sum(-1)
    total = v.flatten(-2).sum(-1, keepdim=True)
    if not (block > 0).all():
        raise ValueError(
            f"{source} empty item: [row,head,D,item_index] {t.nonzero(block == 0).tolist()}"
        )
    assert (total > 0).all()
    share = block / total
    cond = v / block[..., None]
    assert abs(share.sum(-1) - 1).max() < 1e-12 and abs(cond.sum(-1) - 1).max() < 1e-12
    assert t.equal(((total * share)[..., None] * cond).float(), v.float())
    return (total, share, cond, block)


def compose(lo, di, U, w, code, where):
    assert code == "100"
    x, y, z = map(int, code)
    l = split(lo, U, w, where + " live")
    d = split(di, U, w, where + " donor")
    v = (l, d)
    a = v[z][0]
    b = v[x][1]
    c = v[y][2]
    chosen = (lo, di)[z]
    p = chosen.clone()
    request = (a * b)[..., None] * c
    p[..., U] = request.flatten(-2).float()
    keep = t.ones(p.shape[-1], dtype=t.bool, device=p.device)
    keep[U] = False
    assert (
        t.equal(p[..., keep], chosen[..., keep])
        and (not p[..., 0, -1].count_nonzero())
        and (abs(p.double().sum(-1) - 1).max() < 1e-05)
    )
    m, s, written, block = split(p, U, w, where + " post")
    ms = abs(m - a)
    ds = abs(s - b)
    dc = abs(written - c)
    assert ms.max() < 1e-06 and ds.max() < 1e-06 and (dc.max() < 1e-06)

    return p, None
