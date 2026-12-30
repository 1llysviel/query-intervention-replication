import numpy as np
import selector
from positions import SITES

N, HEADS = 64, 32


def validate(batch):
    jobs = batch["jobs"]
    palette = batch["palette"]
    assert (
        len(jobs) == N
        and len(palette) == 17
        and all(len(x) == 2 for x in palette)
        and len(set(sum(palette, []))) == 34
    )
    strata = []
    for i, j in enumerate(jobs):
        assert set(j) == set("i w first target start up alternate eight N tail".split())
        w = j["w"]
        assert j["i"] == i and w in (6, 7) and j["start"] == 15
        assert (
            j["up"][0] == 128000
            and len(j["up"]) == 15 + 8 * w
            and len(j["N"]) == 9
            and len(j["tail"]) == 2
        )
        assert len(set(j["eight"])) == len(j["eight"]) == 8 and set(j["eight"]) <= set(range(17))
        strata.append((j["first"], j["target"], w))
    assert all(strata.count((*pair, w)) == 8 for pair in SITES for w in (6, 7))


def measure(model, batch, score):
    validate(batch)
    calls = 0

    def tick(*_):
        nonlocal calls
        calls += 1
        assert calls <= N

    matrix = []
    rows = []
    with model.model.register_forward_pre_hook(tick):
        for i, j in enumerate(batch["jobs"]):
            assert calls == i
            value, full = score(model, j, batch["palette"])
            assert (
                calls == i + 1
                and value.shape == (HEADS,)
                and value.dtype == np.float64
                and np.isfinite(value).all()
            )
            assert type(full) is bytes and len(full) == HEADS * 4 * (26 + 8 * j["w"])
            matrix.append(value)
            rows.append(full)
    scores = np.stack(matrix)
    return calls, selector.pick(scores), scores, b"".join(rows)
