"""Independent CPU check: no inference, fit module, runner or model imports."""

import argparse
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError("Do not disable checks")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    return hashlib.sha256(raw.encode()).hexdigest()


def verdict(start, end, pair):
    low, high = map(Fraction, (start, end))
    y, x = map(Fraction, pair)  # 01, 10
    if low == high:
        return None
    middle = (low + high) / 2
    return y < middle < x if high > low else x < middle < y


def score_question(h, forecasts, controls, mode):
    truth = verdict(h[0], h[3], controls)
    guesses = [verdict(h[0], h[3], pair) for pair in forecasts]
    errors = [int(truth is not None and guess != truth) for guess in guesses]
    if mode == "direct":
        assert len(errors) == 2
        a, d = errors
    else:
        assert mode == "menu" and len(errors) == 18
        a, d = min(errors[:16] + [errors[17]]), errors[16]
    return (int(truth is None), a, d)


def verify_rows(folder, records, spec):
    checks = read(folder / "checksums.json")
    names = {
        "run.json",
        "head.json",
        "inputs.json",
        "predictions.jsonl",
        "sealed.json",
        "controls.json",
        "contributions.csv",
        "results.json",
    }
    assert set(checks) == names
    for name in names:
        assert sha(folder / name) == checks[name], f"Changed file: {name}"
    inputs = read(folder / "inputs.json")
    head = read(folder / "head.json")
    seal = read(folder / "sealed.json")
    truth = read(folder / "controls.json")
    assert inputs["run"] == checks["run.json"] and inputs["head"] == checks["head.json"]
    assert truth["seal"] == checks["sealed.json"] and seal["inputs"] == checks["inputs.json"]
    assert seal["predictions"] == checks["predictions.jsonl"]
    n = len(records)
    assert [sum(int(r["width"]) == w for r in records) for w in (6, 7)] == spec["counts"]
    mode = spec["comparison"]
    assert seal["calls"] == n * (11 if mode == "direct" else 26) and truth["calls"] == 10 * n
    if spec["family"] == "llama":
        matrix = np.asarray(head["scores"])
        assert matrix.shape == (64, 32) and np.isfinite(matrix).all()
        assert head["calls"] == 64 and head["layer"] == 26 and head["head"] == matrix.mean(0).argmax()
        assert np.array_equal(head["means"], matrix.mean(0))
    else:
        assert spec["family"] == "qwen2" and head == {"layer": 22, "head": 1, "calls": 0}
    grid = [k / 4 for k in range(-8, 9) if k not in (0, 1, 2, 4)]
    with (folder / "predictions.jsonl").open("rb") as stream:
        for i, (raw, job, base, observed, record) in enumerate(
            zip(stream, inputs["batch"]["jobs"], seal["base"], truth["truth"], records, strict=True)
        ):
            row = json.loads(raw)
            plan = row["locked"]
            assert plan["i"] == job["i"] == i and job["w"] == int(record["width"])
            assert plan["base"] == base and row["commitment"] == canonical_digest(plan)
            for u, suffix in enumerate(("N", "W")):
                residual = plan["axis_residual"][u]
                assert len(residual) == 13 and all(
                    len(r) == 2 and all(math.isfinite(v) and v >= 0 for v in r) for r in residual
                )
                best = min(range(13), key=lambda k: max(residual[k]))
                assert plan["axis_step"][u] == best and float(record["axis_t_" + suffix]) == grid[best]
                h = plan["history"][u]
                probes = row["extra"][u]
                estimates = row["estimates"][u]
                assert len(h) == 4 and len(probes) == (2 if mode == "direct" else 17)
                for m, (rows, expected, decoders) in enumerate(
                    zip(plan["coefficients"][u], estimates, plan["decoder"][u], strict=True)
                ):
                    assert len(rows) == len(expected) == len(decoders) == 2
                    for coeff, estimate, (offset, gain) in zip(rows, expected, decoders, strict=True):
                        assert len(coeff) == 4 and sum(map(abs, coeff)) <= 2 + 1e-12
                        if m == len(probes):
                            assert mode == "menu" and coeff[3] == 0
                        assert gain == coeff[3]
                        delta = sum(coeff[k] * (h[k + 1] - h[0]) for k in range(3))
                        assert math.isclose(delta, offset, rel_tol=1e-12, abs_tol=1e-12)
                        measured = offset + (gain * (probes[m] - h[0]) if m < len(probes) else 0)
                        assert h[0] + measured == estimate
                bits = score_question(h, estimates, observed[u], mode)
                assert bits == tuple(
                    int(record[k + "_" + suffix]) for k in ("tie", "baseline", "dplus")
                )
    return dict(
        write_head=head["head"],
        write_layer=head["layer"],
        query_layer=head["layer"] + 1,
        development_calls=head["calls"],
        predict_calls=seal["calls"],
        control_calls=truth["calls"],
    )


def recalculate(records, seed):
    # Recreate the same PCG64 stream using integer positions rather than choice(ids).
    groups = {6: [], 7: []}
    a = d = ties = disagree = 0
    for i, row in enumerate(records):
        assert int(row["id"]) == i
        pair = 0
        for suffix in ("N", "W"):
            tied, left, right, delta = [
                int(row[k + "_" + suffix]) for k in ("tie", "baseline", "dplus", "difference")
            ]
            assert tied in (0, 1) and left in (0, 1) and right in (0, 1)
            assert not tied or left == right == 0
            assert delta == left - right
            ties += tied
            a += left
            d += right
            pair += delta
            disagree += abs(delta)
        assert int(row["list_net"]) == pair
        groups[int(row["width"])].append(pair)
    denominator = 2 * len(records)
    rng = np.random.Generator(np.random.PCG64(seed))
    samples = np.zeros(10000, dtype=np.int64)
    for w in (6, 7):
        block = np.array(groups[w], dtype=np.int64)
        assert len(block)
        for i in range(0, 10000, 100):
            ids = rng.integers(0, len(block), size=(100, len(block)))
            samples[i : i + 100] += block[ids].sum(axis=1)
    samples.sort()

    def percentile(p):
        x = p * (len(samples) - 1)
        j = math.floor(x)
        return float((samples[j] + (x - j) * (samples[j + 1] - samples[j])) / denominator)

    return dict(
        lists=len(records),
        questions=denominator,
        endpoint_ties=ties,
        disagreements=disagree,
        baseline_errors=a,
        dplus_errors=d,
        net=a - d,
        delta=(a - d) / denominator,
        ci95=[percentile(0.025), percentile(0.975)],
        bootstrap_seed=seed,
    )


def verify(folder):
    spec = read(folder / "run.json")["spec"]
    assert spec["draws"] == 10000
    with (folder / "contributions.csv").open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    result = recalculate(records, spec["bootstrap"])
    result.update(verify_rows(folder, records, spec))
    result.update(
        preset=spec["name"],
        smoke=spec["smoke"],
        model=spec["family"],
        comparator="Axis" if spec["comparison"] == "direct" else "oracle17",
    )
    if read(folder / "run.json").get("artificial"):
        result["source"] = "artificial CPU self-check, not a model result"
    expected = read(folder / "results.json")
    assert result.keys() == expected.keys()
    for k in result:
        if k == "ci95":
            np.testing.assert_allclose(result[k], expected[k], atol=1e-14, rtol=0)
        else:
            assert result[k] == expected[k], k
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--csv-seed", type=int, help="CSV-only calculation; does not verify upstream measurements"
    )
    args = parser.parse_args()
    if args.csv_seed is None:
        output = verify(args.path)
    else:
        with args.path.open(newline="", encoding="utf-8") as stream:
            output = recalculate(list(csv.DictReader(stream)), args.csv_seed)
    print(json.dumps(output, indent=2, allow_nan=False))
