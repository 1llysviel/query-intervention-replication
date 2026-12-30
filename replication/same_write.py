from settings import current

"""Intervention interface: one fifth-item write, two recipients, all effects versus each own zero.
Zero-based layers, heads and answer positions.
"""

from contextlib import ExitStack
from unittest.mock import patch
from dataclasses import dataclass
import itertools
import torch as t
from oarms import b


@dataclass
class Trace:
    owner: str
    context: str
    raw: object
    write: object
    delivered: object
    residual: object
    projected23: object
    entering: object
    q: dict
    key: object
    value: object
    row: object
    heads: object
    scores: object
    mode: str
    schedule: str
    code: str


def contribution(row, value, weight, block):
    """Current item's summand, including its original attention mass. Never re-softmax."""
    assert row.dtype == value.dtype == weight.dtype == t.float32 and row.shape[1:3] == (
        current().heads,
        2,
    )
    d = value.shape[-1]
    assert weight.shape[1] == current().heads * d and len(block) in (6, 7)
    grouped = b.rep(value)[:, current().head, block].double()
    piece = row[:, current().head, 1, block].double().unsqueeze(1) @ grouped
    w = piece[:, 0] @ weight[:, current().head * d : (current().head + 1) * d].double().T
    assert w.shape == (2, weight.shape[0]) and t.isfinite(w).all()
    return w


def intervene(z, local, mode):
    """Subtract and add in FP64, round the post-W_O vector once before the residual addition."""
    assert z.dtype == t.float32 and z.shape[:2] == (2, 2) and local.dtype == t.float64
    assert local.shape == z[:, 1].shape and t.isfinite(local).all()
    if mode == "native":
        return z.clone()
    assert mode in ("zero", "self", "send_N")
    target = {"zero": t.zeros_like(local), "self": local, "send_N": local[:1].expand_as(local)}[mode]
    ret = z.clone()
    ret[:, 1] = (z[:, 1].double() + (target - local)).float()
    assert t.equal(ret[:, 0], z[:, 0]) and t.isfinite(ret).all()
    if mode == "self":
        assert t.equal(ret, z)
    if mode == "send_N":
        assert t.equal(ret[0], z[0])
    return ret


def mix_pair(held, live, U, width, code):
    assert code in ("01", "10")
    T, R = map(int, code)
    rows = (held, live)
    # Rebuild each fixed-width block in FP64, then round once to FP32.
    out, _ = b.compose(rows[R], rows[T], U, width, "100", code)
    assert t.equal(out[:, :, 0], live[:, :, 0])
    return out


def gaps(scores, eight, first, target):
    assert scores.shape == (2, 17) and scores.dtype == t.float64 and len(set(eight)) == 8
    assert 1 <= first <= 8 and 1 <= target <= 8 and first != target
    other = [j for j in range(8) if j + 1 not in (first, target)]
    pairs = [(target - 1, first - 1), *itertools.combinations(other, 2)]
    return t.stack([scores[:, eight[i]] - scores[:, eight[j]] for i, j in pairs], dim=-1)


def effects(current, zero, eight, first, target):
    assert zero.mode == "zero" and zero.schedule == "natural"
    assert current.owner == zero.owner and current.context == zero.context
    return gaps(current.scores, eight, first, target) - gaps(zero.scores, eight, first, target)


@t.no_grad()
def run(session, mode, *, zero=None, schedule="natural", code="11", probe=None):
    """Single intervenes only at the predeclared query layer."""
    net = session.net
    dev = net.device
    assert net.dtype == t.float32 and not net.training and len(net.model.layers) == current().layers
    assert mode in ("native", "zero", "self", "send_N") and schedule in ("natural", "single")
    if schedule == "natural":
        assert code == "11" and probe is None
    else:
        assert zero is not None and code in ("00", "11", "01", "10", "probe")
        assert (code == "probe") == (probe is not None) and (probe is None or schedule == "single")
    if zero is not None:
        assert (
            zero.mode == "zero"
            and zero.schedule == "natural"
            and zero.context == session.context
            and zero.owner == session.owner
        )
    assert (mode != "send_N" or zero is not None) and (mode != "native" or zero is None)
    table, U = b.indices(session.w, dev, session.first)
    n = session.bank.shape[-2]
    mask = b.mask_for(n, 2, dev)
    native = b.qq.eager_attention_forward
    state = {}
    qs = {}
    seen = []

    def pre22(_, inputs, kwargs):
        x = inputs[0] if inputs else kwargs["hidden_states"]
        state["skip"] = x.clone()

    def after_wo(_, inputs, y):
        # Fixed decision: edit only the W_O output, never a rounded zero or the later residual.
        assert "raw" not in state and y.dtype == t.float32
        state["raw"] = y.clone()
        if zero is not None:
            assert t.equal(y, zero.raw) and t.equal(state["w"], zero.write)
            state["w"] = zero.write
        state["delivered"] = intervene(y, state["w"], mode)
        return state["delivered"]

    def residual(_, inputs):
        assert "z" not in state and len(inputs) == 1
        state["z"] = inputs[0].clone()
        assert t.equal(state["z"], state["skip"] + state["delivered"])

    def measure23(_, inputs, output):
        state["projected23"] = output.clone()

    def pre23(_, inputs, kwargs):
        assert "entering" not in state
        x = inputs[0] if inputs else kwargs["hidden_states"]
        state["entering"] = x.clone()

    def post_mlp(_, inputs, output):
        state["mlp"] = output.clone()

    def attention(mod, q, k, v, _, *args, **kw):
        l = mod.layer_idx
        assert (
            l == len(seen) and mod.num_key_value_groups == current().groups and mod.o_proj.bias is None
        )
        seen.append(l)
        bank = t.from_numpy(session.bank[l]).to(dev)
        K = t.cat([bank[0], k], dim=-2)
        V = t.cat([bank[1], v], dim=-2)
        if l >= current().query:
            qs[l] = q.clone()
        active = schedule == "single" and l == current().query
        if not active or code == "11":
            out, row = native(mod, q, K, V, mask, *args, **kw)
        else:
            q0 = zero.q[l]
            assert t.equal(q0[:, :, 0], q[:, :, 0])
            if code in ("00", "probe"):
                used = q0 if code == "00" else probe
                assert used.shape == q.shape and used.dtype == q.dtype and used.device == q.device
                assert t.equal(used[:, :, 0], q[:, :, 0]) and t.isfinite(used).all()
                out, row = native(mod, used, K, V, mask, *args, **kw)
            else:
                held = native(mod, q0, K, V, mask, *args, **kw)[1]
                live = native(mod, q, K, V, mask, *args, **kw)[1]
                row = mix_pair(held, live, U, session.w, code)
                out = (row @ b.rep(V)).transpose(1, 2).contiguous()
        assert t.isfinite(row).all() and t.isfinite(out).all() and not row[..., 0, -1].count_nonzero()
        if l == current().write:
            state["w"] = contribution(row, V, mod.o_proj.weight, table[session.target - 1])
        if l == current().query:
            state.update(key=K.clone(), value=V.clone(), row=row.clone(), heads=out.clone())
            if zero is not None:
                assert t.equal(q[:, :, 0], zero.q[l][:, :, 0]) and t.equal(
                    row[:, :, 0], zero.row[:, :, 0]
                )
                assert t.equal(out[:, 0], zero.heads[:, 0])
        return out, row

    block = net.model.layers[current().write]
    with ExitStack() as stack:
        stack.enter_context(block.register_forward_pre_hook(pre22, with_kwargs=True))
        stack.enter_context(block.self_attn.o_proj.register_forward_hook(after_wo))
        stack.enter_context(
            net.model.layers[current().query].self_attn.o_proj.register_forward_hook(measure23)
        )
        stack.enter_context(block.post_attention_layernorm.register_forward_pre_hook(residual))
        stack.enter_context(block.mlp.register_forward_hook(post_mlp))
        stack.enter_context(
            net.model.layers[current().query].register_forward_pre_hook(pre23, with_kwargs=True)
        )
        stack.enter_context(patch.object(b.qq, "eager_attention_forward", attention))
        logits = net(
            input_ids=session.tail,
            position_ids=t.tensor([[n, n + 1]], device=dev),
            use_cache=False,
            logits_to_keep=1,
        ).logits[:, -1]
    assert seen == list(range(current().layers)) and t.equal(
        state["z"] + state["mlp"], state["entering"]
    )
    if zero is not None:
        assert t.equal(state["raw"], zero.raw) and t.equal(state["w"], zero.write)
        assert t.equal(state["entering"][:, 0], zero.entering[:, 0])
        assert all(t.equal(qs[l][:, :, 0], zero.q[l][:, :, 0]) for l in qs)
    scores = logits[:, session.palette].logsumexp(-1).double()
    assert t.isfinite(scores).all()
    return Trace(
        session.owner,
        session.context,
        state["raw"],
        state["w"],
        state["delivered"],
        state["z"],
        state["projected23"],
        state["entering"],
        qs,
        state["key"],
        state["value"],
        state["row"],
        state["heads"],
        scores,
        mode,
        schedule,
        code,
    )


def check_entry(live, other):
    assert live.owner == other.owner and live.context == other.context
    assert all(
        t.equal(x, y)
        for x, y in [
            (live.delivered, other.delivered),
            (live.residual, other.residual),
            (live.entering, other.entering),
            (live.q[current().query], other.q[current().query]),
            (live.key, other.key),
            (live.value, other.value),
        ]
    )
