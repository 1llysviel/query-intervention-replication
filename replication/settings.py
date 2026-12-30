"""One explicitly selected site per process. No default research head for the second model."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Layout:
    model_type: str
    layers: int
    heads: int
    kv: int
    start: int
    bos: tuple
    vocabulary: int
    write: int
    head: int
    query: int
    pattern: str

    @property
    def groups(self):
        return self.heads // self.kv


def layout(model, *, write, head, query, pattern):
    shapes = {"qwen2": (28, 28, 4, 14, (), 152064), "llama": (32, 32, 8, 15, (128000,), 128256)}
    cfg = Layout(model, *shapes[model], write, head, query, pattern)
    assert all(type(k) is int for k in (write, head, query))
    assert 0 <= head < cfg.heads and 0 <= write < query < cfg.layers and query == write + 1
    assert (
        cfg.heads % cfg.kv == 0 and cfg.start == 14 + len(cfg.bos) and type(pattern) is str and pattern
    )
    return cfg


_config = None


def bind(*args, **kwargs):
    global _config
    if not __debug__ or _config is not None:
        raise RuntimeError("one predeclared layout per interpreter")
    _config = layout(*args, **kwargs)
    return _config


def current():
    if _config is None:
        raise RuntimeError("bind a predeclared layout first")
    return _config
