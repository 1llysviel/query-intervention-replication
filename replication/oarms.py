from settings import current

"""One-context dual-row session. No persistent bank or selection stage."""
import hashlib, itertools, json
import numpy as np
import torch as t
import obridge as b
from positions import SITES


def canon(x):
    return json.dumps(x, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def sha(x):
    return hashlib.sha256(x).hexdigest()


def digest(x):
    return sha(canon(x))


class Session:
    def __init__(self, net, job, palette, model_id):
        self.net = net
        self.job = job
        self.w = job["w"]
        self.eight = job["eight"]
        self.first, self.target = job["first"], job["target"]
        assert (self.first, self.target) in SITES and job["start"] == current().start
        assert (
            tuple(job["up"][: len(current().bos)]) == current().bos
            and len(job["up"]) == current().start + 8 * self.w
        )
        self.calls = []
        assert (
            self.w in (6, 7)
            and len(set(self.eight)) == len(self.eight) == 8
            and set(self.eight) <= set(range(17))
        )
        assert (
            len(palette) == 17
            and all(len(a) == 2 for a in palette)
            and len(set(itertools.chain.from_iterable(palette))) == 34
        )
        assert (
            net.config.model_type == current().model_type
            and net.config._attn_implementation == "eager"
            and net.dtype == t.float32
            and not net.training
        )
        assert (
            len(net.model.layers) == current().layers
            and net.config.num_attention_heads == current().heads
            and net.config.num_key_value_heads == current().kv
        )
        self.owner = digest(
            [
                model_id,
                job,
                palette,
                [current().write, current().head, current().query],
                [self.target, self.first],
                ["N", "W"],
            ]
        )
        tensor = lambda rows: t.tensor(rows, device=net.device, dtype=t.long)
        self.palette = tensor(palette)
        self.tail = tensor([job["tail"]] * 2)
        prefix = b.capture(net, tensor([job["alternate"], job["up"]]), self.w, "B")[0][:, :, 1:2]
        prefix = np.repeat(prefix, 2, axis=2)
        q, proof = b.question(net, prefix, tensor([job["N"], job["W"]]))
        self.bank = np.concatenate([prefix, q], axis=-2)
        self.context = digest([self.owner, b.sig(self.bank), b.sig(proof)])
        self.calls += ["capture", "question"]
