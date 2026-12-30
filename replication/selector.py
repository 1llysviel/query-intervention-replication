"""Native N only, one 32-head score vector per development list. No W/control input."""

import numpy as np


def pick(scores):
    assert scores.shape == (64, 32) and scores.dtype == np.float64 and np.isfinite(scores).all()
    means = scores.mean(0)
    assert np.isfinite(means).all()
    return int(means.argmax())


def contrast_indices(eight, first, target):
    assert len(eight) == len(set(eight)) == 8 and set(eight) <= set(range(17))
    assert 1 <= first <= 8 and 1 <= target <= 8 and first != target
    chosen = eight[target - 1]
    excluded = eight[first - 1]
    others = [k for k in range(17) if k not in (chosen, excluded)]
    assert len(others) == 15
    return chosen, others


def readout_gradient(residual, norm, head, palette, target, others):
    # No gradients through model layers or across development positions.
    import torch as t

    with t.enable_grad():
        r = residual.detach().clone().requires_grad_(True)
        logits = head(norm(r))
        colors = logits[palette].logsumexp(-1)
        objective = colors[target] - colors[others].mean()
        (grad,) = t.autograd.grad(objective, r)
    assert t.isfinite(grad).all()
    return grad.detach()


def score_native(model, job, palette):
    import torch as t
    from transformers.models.llama import modeling_llama as ll
    from unittest.mock import patch
    from contextlib import ExitStack

    cfg = model.config
    assert cfg.model_type == "llama" and cfg._attn_implementation == "eager" and not model.training
    assert (cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads) == (32, 32, 8)
    assert all(
        a.self_attn.q_proj.bias is None and a.self_attn.k_proj.bias is None for a in model.model.layers
    )
    assert model.dtype == t.float32 and not any(p.requires_grad for p in model.parameters())
    assert "W" not in job and job["start"] == 15 and job["up"][0] == 128000 and job["w"] in (6, 7)
    assert job["first"] != job["target"] and len(set(job["eight"])) == 8
    ids = job["up"] + job["N"] + job["tail"]
    assert len(ids) == 26 + 8 * job["w"]
    start = job["start"] + (job["target"] - 1) * job["w"]
    span = slice(start, start + job["w"])
    native = ll.eager_attention_forward
    state = {}

    def attention(mod, q, k, v, *args, **kwargs):
        out, row = native(mod, q, k, v, *args, **kwargs)
        if mod.layer_idx == 26:
            assert "part" not in state and q.shape[1] == 32 and v.shape[1] == 8
            # Preserve the original normalization domain, not a span-renormalized row.
            full = row[0, :, -1]
            assert full.shape == (32, len(ids)) and full.dtype == t.float32
            assert (full >= 0).all() and (full.double().sum(-1) - 1).abs().max() < 1e-5
            state["native"] = full.detach().contiguous().cpu().numpy().tobytes()
            weight = full[:, span].double()
            values = v[0, :, span, :].repeat_interleave(4, dim=0).double()
            assert weight.shape == (32, job["w"]) and values.shape == (32, job["w"], 128)
            state["part"] = (weight[:, None, :] @ values)[:, 0]
        return out, row

    def residual(_, args):
        assert "r" not in state
        state["r"] = args[0][0, -1].detach().clone()

    with t.no_grad(), ExitStack() as stack:
        stack.enter_context(patch.object(ll, "eager_attention_forward", attention))
        stack.enter_context(model.model.norm.register_forward_pre_hook(residual))
        model.model(input_ids=t.tensor([ids], device=model.device), use_cache=False)
    target, other = contrast_indices(job["eight"], job["first"], job["target"])
    grad = readout_gradient(
        state["r"],
        model.model.norm,
        model.lm_head,
        t.tensor(palette, device=model.device),
        target,
        other,
    )
    # <W_O,h v_h, grad> = <v_h, W_O,h^T grad>; one contraction for all heads.
    weight = model.model.layers[26].self_attn.o_proj.weight
    score = (state["part"] * (weight.double().T @ grad.double()).reshape(32, 128)).sum(1)
    assert score.shape == (32,) and t.isfinite(score).all()
    return score.cpu().numpy(), state["native"]
