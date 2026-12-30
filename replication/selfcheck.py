"""Synthetic, CPU-only integration checks. No checkpoint, real tokenizer, CUDA or network."""

import argparse
import csv
from contextlib import contextmanager
from pathlib import Path
import sys
import os
from types import SimpleNamespace as NS
from unittest.mock import patch

if not __debug__:
    raise RuntimeError("Do not disable checks")
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import protocol as p
import settings
import run
import recompute
import toy_shim as fake
from toy_fake_vocab import Fake


class Counter:
    @contextmanager
    def register_forward_pre_hook(self, hook):
        self.tick = hook
        try:
            yield
        finally:
            self.tick = None


def artificial_head(family, model):
    if family == "qwen2":
        return dict(layer=22, head=1, calls=0)
    import dev_sampling, dev_generation, localize

    cfg = settings.bind("llama", write=26, head=0, query=27, pattern=r"[a-z]{3}[A-Z]{3}")
    tok = Fake(cfg)
    with patch.object(
        dev_generation,
        "templates",
        lambda a, b: ("#" * 10 + str(a) + "###", "#" * 10 + str(b) + "###", "?" * 9, "!" * 9),
    ):
        batch = dev_sampling.prepare(
            tok, "llama", "development", dict(order=1, color=2, names6=3, names7=4), 4096
        )

    def mock(net, job, palette):
        assert "W" not in job
        net.model.tick()
        vec = np.zeros(32)
        vec[30:] = 1
        return vec, bytes(32 * 4 * (26 + 8 * job["w"]))

    calls, head, matrix, _ = localize.measure(model, batch, mock)
    assert head == 30 and calls == 64
    return dict(
        layer=26,
        head=head,
        calls=calls,
        scores=matrix.tolist(),
        means=matrix.mean(0).tolist(),
        inputs=batch,
    )


def exercise(name, out):
    import generation, proposals

    spec = p.preset(name, True)
    model = NS(model=Counter(), device="cpu")
    with patch.object(settings, "_config", None):
        head = artificial_head(spec["family"], model)
    cfg = run.bind(spec, head)
    fake.cfg = cfg
    tok = Fake(cfg)
    for ch in ("t", "h"):
        tok.add(ch)
    with (
        patch.object(generation, "HEAD", "#" * 10 + "7th#"),
        patch.object(generation, "QUESTIONS", {"N": "?" * 9, "W": "!" * 9}),
    ):
        batch, checks = proposals.generate(tok, spec["formal"], spec["counts"])
    assert checks["names"] == 16 and sorted(j["w"] for j in batch["jobs"]) == [6, 7]
    assert all(len(j["up"]) == cfg.start + 8 * j["w"] for j in batch["jobs"])
    out.mkdir(mode=0o700)
    doc = p.save(out / "run.json", dict(spec=spec, artificial=True, code=p.code_hash()))
    pin = p.save(out / "head.json", head)
    identity = p.save(out / "inputs.json", dict(batch=batch, head=pin, run=doc, checks=checks))
    versions = {"artificial": True}
    state = NS()

    def context(net, job, palette, tag):
        assert tag == identity
        net.model.tick()
        net.model.tick()
        width = job["w"]
        n = cfg.start + 11 + 8 * width
        rng = np.random.default_rng(800 + width)
        state.q0 = fake.tensor(rng.normal(size=(2, cfg.heads, 2, 128)).astype("f"))
        state.q1 = state.q0.clone()
        state.q1[:, :, 1] += rng.normal(size=(2, cfg.heads, 128)).astype("f")
        state.q1[0, 0] = state.q0[0, 0]
        state.key = fake.tensor(rng.normal(size=(2, cfg.kv, n, 128)).astype("f"))
        state.mask = fake.tensor(np.zeros((1, 1, 2, n)))
        state.mask[..., 0, -1] = -np.inf
        state.weights = rng.normal(size=(2, cfg.heads, n))
        state.write = object()
        return NS(w=width, bank=NS(shape=(1, n, 1)), job=job)

    def indices(w, device, first):
        table = np.arange(cfg.start, cfg.start + 8 * w).reshape(8, w)
        return table, np.delete(table, first - 1, axis=0).ravel()

    def forward(s, mode, zero=None, schedule="natural", code="11", probe=None):
        model.model.tick()
        q = state.q0 if code == "00" or mode == "zero" else (probe if code == "probe" else state.q1)
        row = fake.row(q, state.key, state.mask)
        value = np.asarray((row[:, :, 1] * state.weights).sum((1, 2)))
        if mode == "send_N" and code in ("01", "10"):
            assert (out / "sealed.json").is_file()
            value = np.full(2, 1.0 if code == "01" else -1.0)
        return NS(
            raw=value,
            delivered=value,
            residual=value,
            entering=value,
            scores=value,
            heads=value,
            row=row,
            key=state.key,
            q={cfg.query: q},
            write=state.write,
        )

    stubs = dict(
        torch=fake.shim,
        geometry=NS(finite64=fake.row, target=fake.mix, pin=fake.pin, probabilities=fake.row),
        context=NS(
            context=context,
            origin=lambda s, *a: p.digest(p.encoded(s.job)),
            array=np.asarray,
            effect=lambda s, r, z: (r.scores - z.scores)[:, None],
        ),
        same_write=NS(run=forward, check_entry=lambda *_: None),
        oarms=NS(b=NS(indices=indices, mask_for=lambda *_: state.mask)),
    )
    with patch.dict(sys.modules, stubs):
        run.predict(model, batch, identity, spec["comparison"], out, versions)
        run.observe(model, batch, identity, out, versions)
    result = run.score(spec, out)
    checked = recompute.verify(out)
    assert checked["source"].startswith("artificial") and checked == result
    assert result["predict_calls"] == (22 if spec["comparison"] == "direct" else 52)
    # Mutating one reading cannot change any other prediction, including history.
    import json

    row = json.loads((out / "predictions.jsonl").read_text().splitlines()[0])
    fit = run.fit_module(spec["comparison"])
    h = np.array(row["locked"]["history"])
    compact = np.array(row["locked"]["decoder"])
    x = np.array(row["extra"])
    pred = np.array(row["estimates"])
    for j in range(fit.EXTRA):
        changed = x.copy()
        changed[:, j] += 1.0
        delta = fit.decode(h, changed, compact) - pred
        assert not np.delete(delta, j, axis=1).any()
    print(
        "PASS",
        name,
        "synthetic sampling, paired planning, isolated readings, sealed replay and exact recalculation",
    )


def verify_resampling():
    # Interleaved widths and opposite signs; the two phrasings must travel together.
    for n6, n7 in ((560, 208), (2975, 1105)):
        gen = np.random.default_rng(316)
        widths = gen.permutation([6] * n6 + [7] * n7)
        n = len(widths)
        bits = gen.integers(0, 2, (n, 2, 2))
        net = bits[:, :, 0] - bits[:, :, 1]
        records = []
        for i, w in enumerate(widths):
            item = dict(id=i, width=w, list_net=net[i].sum())
            for j, key in enumerate(("N", "W")):
                item["tie_" + key] = 0
                item["baseline_" + key], item["dplus_" + key] = bits[i, j]
                item["difference_" + key] = net[i, j]
            records.append(item)
        result = recompute.recalculate(records, 99001)
        rng = np.random.Generator(np.random.PCG64(99001))
        totals = np.zeros(10000, dtype=np.int64)
        for w, count in ((6, n6), (7, n7)):
            for start in range(0, 10000, 250):
                ix = rng.choice(np.flatnonzero(widths == w), (250, count), replace=True)
                totals[start : start + 250] += net[ix].sum((1, 2))
        np.testing.assert_allclose(
            result["ci95"],
            np.quantile(totals / (2 * n), [0.025, 0.975], method="linear"),
            atol=1e-14,
            rtol=0,
        )
    print("PASS paired whole-list resampling at both full sample sizes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New directory for inspectable artificial fixtures")
    args = parser.parse_args()
    verify_resampling()
    import toy_write

    for family in ("qwen2", "llama"):
        with patch.object(settings, "_config", None):
            toy_write.main(family, 1 if family == "qwen2" else 31)
        import local_model

        try:
            local_model.verify(Path(__file__).parent / "missing-checkpoint", family)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("Missing checkpoint was accepted")
    assert recompute.verdict(1.0, 1.0, [-1.0, 2.0]) is None
    assert recompute.verdict(0.0, 2.0, [1.0, 3.0]) is False
    assert recompute.verdict(0.0, 2.0, [0.0, 1.0]) is False
    assert recompute.verdict(1.0, np.nextafter(1.0, 2.0), [1.0, np.nextafter(1.0, 2.0)])
    assert recompute.verdict(2.0, 0.0, [1.5, 0.5])
    # One strategy gets each arm right, but neither passes both tests.
    pairs = [[-1.0, -1.0], [1.0, 1.0]] * 9
    pairs[16] = [-1.0, 1.0]
    assert recompute.score_question([-1.0, 0.0, 0.0, 1.0], pairs, [-1.0, 1.0], "menu") == (0, 1, 0)
    assert recompute.score_question([0.0, 0.0, 0.0, 0.0], pairs, [-1.0, 1.0], "menu") == (1, 0, 0)
    with Path(__file__).with_name("example.csv").open(newline="", encoding="utf-8") as stream:
        sample = recompute.recalculate(list(csv.DictReader(stream)), 99001)
    assert (
        sample["baseline_errors"],
        sample["dplus_errors"],
        sample["net"],
        sample["endpoint_ties"],
    ) == (4, 2, 2, 1)
    print("PASS strict ties, descending endpoints, adjacent floats, whole verdicts and toy CSV")

    def check(folder):
        for name in ("qwen-direct", "llama-direct", "qwen-menu", "llama-menu"):
            with patch.object(settings, "_config", None):
                exercise(name, folder / name)

    if args.out:
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        check(args.out)
    else:
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            check(Path(folder))


if __name__ == "__main__":
    main()
