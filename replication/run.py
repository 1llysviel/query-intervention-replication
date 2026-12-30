"""Offline entry point. Each stage starts in a fresh interpreter, not a notebook kernel."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

if not __debug__:
    raise RuntimeError("Run without -O or PYTHONOPTIMIZE")

from protocol import (
    PRESETS,
    STRENGTHS,
    code_hash,
    digest,
    encoded,
    file_hash,
    put,
    read,
    save,
    preset,
    NAMES,
)
from local_model import MODELS, load


def setup(spec, weights, out):
    import numpy as np
    import settings
    from positions import DEV_PATTERN

    family = spec["family"]
    if family == "llama":
        import dev_sampling, localize, selector

        settings.bind("llama", write=26, head=0, query=27, pattern=DEV_PATTERN)
        seeds = spec["development"].copy()
        model, tok, versions = load(weights, family, seeds.pop("runtime"))
        development = dev_sampling.prepare(tok, family, "development", seeds, 4096)
        calls, head, scores, _ = localize.measure(model, development, selector.score_native)
        assert calls == 64 and head == int(np.argmax(scores.mean(0)))
        doc = dict(
            layer=26,
            head=head,
            calls=calls,
            means=scores.mean(0).tolist(),
            scores=scores.tolist(),
            inputs=development,
            versions=versions,
        )
    else:
        doc = dict(layer=22, head=1, calls=0)
    save(out / "head.json", doc)


def bind(spec, head):
    import settings

    family = spec["family"]
    if family == "llama":
        assert head["calls"] == 64 and head["layer"] == 26
    else:
        assert head == dict(layer=22, head=1, calls=0)
    return settings.bind(
        family,
        write=head["layer"],
        head=head["head"],
        query=head["layer"] + 1,
        pattern=r"[a-z]{5}[A-Z]",
    )


def generate(spec, weights, out):
    from tokenizers import Tokenizer
    import proposals

    head = read(out / "head.json")
    bind(spec, head)
    family = spec["family"]
    raw = (weights / "tokenizer.json").read_bytes()
    assert digest(raw) == MODELS[family]["sha256"]["tokenizer.json"]
    batch, checks = proposals.generate(Tokenizer.from_buffer(raw), spec["formal"], spec["counts"])
    n = sum(spec["counts"])
    assert (
        checks["names"] == 8 * n
        and checks["lists"] == checks["ordered"] == n
        and checks["prompts"] == 2 * n
    )
    doc = dict(batch=batch, checks=checks, head=digest(encoded(head)), run=file_hash(out / "run.json"))
    save(out / "inputs.json", doc)


def inputs(out):
    data = read(out / "inputs.json")
    assert data["run"] == file_hash(out / "run.json") and data["head"] == file_hash(out / "head.json")
    return data["batch"], read(out / "head.json", data["head"]), digest(encoded(data))


def fit_module(mode):
    if mode == "direct":
        import direct_fit as fit
    else:
        assert mode == "menu"
        import menu_fit as fit
    return fit


def predict(model, batch, identity, mode, out, versions):
    import numpy as np
    import experiment

    if mode == "direct":
        from direct_plan import design
    else:
        from menu_plan import design
    fit = fit_module(mode)
    calls = 0
    unit = 9 + fit.EXTRA
    handoff = []
    pending = None

    def tick(*_):
        nonlocal calls
        calls += 1
        assert calls <= unit * len(batch["jobs"])

    def commit(index, base, plan, geometry, h, step, compact, residual, coef):
        nonlocal pending
        assert pending is None and index == len(handoff) and calls == index * unit + 9
        assert residual.shape == (2, 13, 2) and np.isfinite(residual).all()
        assert np.array_equal(step, residual.max(-1).argmin(-1))
        pending = dict(
            i=index,
            base=base,
            plan=plan,
            geometry=geometry,
            history=h.tolist(),
            axis_step=step.tolist(),
            axis_residual=residual.tolist(),
            coefficients=coef.tolist(),
            decoder=compact.tolist(),
        )
        return digest(encoded(pending))

    assert not (out / "controls.json").exists() and not (out / "sealed.json").exists()
    path = out / "predictions.jsonl"
    with path.open("xb") as stream, model.model.register_forward_pre_hook(tick):
        for i, job in enumerate(batch["jobs"]):
            assert calls == i * unit and job["i"] == i
            token, base, history, extra, estimate = experiment.forecast(
                model, job, batch["palette"], identity, commit, design, fit
            )
            assert calls == (i + 1) * unit and token == digest(encoded(pending))
            assert pending["base"] == base and pending["history"] == history.tolist()
            assert len(pending["coefficients"][0]) == fit.METHODS
            row = dict(
                locked=pending, commitment=token, extra=extra.tolist(), estimates=estimate.tolist()
            )
            raw = encoded(row)
            written = stream.write(raw)
            assert written == len(raw)
            handoff.append(base)
            pending = None
    assert len(handoff) == len(batch["jobs"]) and calls == unit * len(handoff)
    # The observer receives baseline hashes, not estimates or extra measurements.
    save(
        out / "sealed.json",
        dict(
            inputs=identity,
            predictions=file_hash(path),
            base=handoff,
            methods=NAMES[mode],
            calls=calls,
            versions=versions,
        ),
    )


def observe(model, batch, identity, out, versions):
    from experiment import observe as controls

    hand = read(out / "sealed.json")
    assert hand["inputs"] == identity and hand["versions"] == versions
    calls = 0

    def tick(*_):
        nonlocal calls
        calls += 1
        assert calls <= 10 * len(batch["jobs"])

    rows = []
    with model.model.register_forward_pre_hook(tick):
        for i, (job, base) in enumerate(zip(batch["jobs"], hand["base"], strict=True)):
            assert i == job["i"] and calls == 10 * i
            pair = controls(model, job, batch["palette"], identity, base)
            assert pair.shape == (2, 2) and calls == 10 * (i + 1)
            rows.append(pair.tolist())
    save(out / "controls.json", dict(seal=digest(encoded(hand)), calls=calls, truth=rows))


def model_stage(stage, spec, weights, out):
    batch, head, identity = inputs(out)
    bind(spec, head)
    if stage == "observe":
        blocked = out / "predictions.jsonl"

        def guard(event, args):
            if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
                if Path(os.fsdecode(args[0])).absolute() == blocked:
                    raise PermissionError("The observer cannot load the forecasts")

        sys.addaudithook(guard)
    model, _, versions = load(weights, spec["family"], spec["formal"]["runtime"])
    if stage == "predict":
        predict(model, batch, identity, spec["comparison"], out, versions)
    else:
        observe(model, batch, identity, out, versions)


def score(spec, out):
    import numpy as np
    import csv, io

    batch, head, identity = inputs(out)
    mode = spec["comparison"]
    fit = fit_module(mode)
    n = sum(spec["counts"])
    seal = read(out / "sealed.json")
    control = read(out / "controls.json")
    assert identity == seal["inputs"] and control["seal"] == digest(encoded(seal))
    assert seal["methods"] == NAMES[mode]
    assert len(batch["jobs"]) == n == len(seal["base"]) == len(control["truth"])
    assert seal["calls"] == (9 + fit.EXTRA) * n and control["calls"] == 10 * n
    path = out / "predictions.jsonl"
    assert file_hash(path) == seal["predictions"]
    histories, estimates, steps = [], [], []
    import json

    with path.open("rb") as stream:
        for i, (raw, base) in enumerate(zip(stream, seal["base"], strict=True)):
            row = json.loads(raw)
            fixed = row["locked"]
            assert raw == encoded(row) and fixed["i"] == i and fixed["base"] == base
            assert digest(encoded(fixed)) == row["commitment"]
            h = np.asarray(fixed["history"], dtype=np.float64)
            x = np.asarray(row["extra"], dtype=np.float64)
            co = np.asarray(fixed["coefficients"], dtype=np.float64)
            decoder = np.asarray(fixed["decoder"], dtype=np.float64)
            assert np.array_equal(fit.compress(h, co), decoder)
            p = np.asarray(row["estimates"], dtype=np.float64)
            assert np.array_equal(fit.decode(h, x, decoder), p)
            residual = np.asarray(fixed["axis_residual"])
            assert residual.shape == (2, 13, 2) and np.isfinite(residual).all()
            assert np.array_equal(residual.max(-1).argmin(-1), fixed["axis_step"])
            steps.append(fixed["axis_step"])
            histories.append(h)
            estimates.append(p)
    data = fit.evaluate(
        np.stack(histories), np.stack(estimates), np.asarray(control["truth"]), np.asarray(steps)
    )
    d = data["error"][:, :, fit.D]
    a = data["error"][:, :, 0] if mode == "direct" else data["bound"]
    valid = data["valid"]
    signed = data["net"]
    assert np.array_equal(a - d, signed) and not signed[~valid].any()
    widths = np.array([j["w"] for j in batch["jobs"]])
    assert [int(sum(widths == w)) for w in (6, 7)] == spec["counts"]
    rng = np.random.Generator(np.random.PCG64(spec["bootstrap"]))
    total = np.zeros(spec["draws"], dtype=np.int64)
    for w, count in zip((6, 7), spec["counts"], strict=True):
        indices = rng.choice(np.flatnonzero(widths == w), (spec["draws"], count), replace=True)
        total += signed.sum(1)[indices].sum(1)
        del indices
    ci = np.quantile(total / (2 * n), [0.025, 0.975], method="linear").tolist()
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "id",
            "width",
            "axis_t_N",
            "axis_t_W",
            "tie_N",
            "tie_W",
            "baseline_N",
            "baseline_W",
            "dplus_N",
            "dplus_W",
            "difference_N",
            "difference_W",
            "list_net",
        ]
    )
    for i in range(n):
        writer.writerow(
            [
                i,
                widths[i],
                *[STRENGTHS[k] for k in steps[i]],
                *map(int, ~valid[i]),
                *a[i],
                *d[i],
                *signed[i],
                signed[i].sum(),
            ]
        )
    put(out / "contributions.csv", buf.getvalue().encode())
    result = dict(
        preset=spec["name"],
        smoke=spec["smoke"],
        model=spec["family"],
        comparator="Axis" if mode == "direct" else "oracle17",
        lists=n,
        questions=2 * n,
        write_layer=head["layer"],
        write_head=head["head"],
        query_layer=head["layer"] + 1,
        development_calls=head["calls"],
        predict_calls=seal["calls"],
        control_calls=control["calls"],
        endpoint_ties=int((~valid).sum()),
        disagreements=int(np.count_nonzero(signed)),
        baseline_errors=int(a.sum()),
        dplus_errors=int(d.sum()),
        net=int(signed.sum()),
        delta=int(signed.sum()) / (2 * n),
        ci95=ci,
        bootstrap_seed=spec["bootstrap"],
    )
    if read(out / "run.json").get("artificial"):
        result["source"] = "artificial CPU self-check, not a model result"
    save(out / "results.json", result)
    names = (
        "run.json",
        "head.json",
        "inputs.json",
        "predictions.jsonl",
        "sealed.json",
        "controls.json",
        "contributions.csv",
        "results.json",
    )
    save(out / "checksums.json", {name: file_hash(out / name) for name in names})
    return result


def child(args):
    manifest = read(args.out / "run.json")
    spec = preset(args.preset, args.smoke)
    assert manifest == dict(spec=spec, weights=MODELS[spec["family"]], code=code_hash())
    if args.stage == "setup":
        setup(spec, args.weights, args.out)
    elif args.stage == "generate":
        generate(spec, args.weights, args.out)
    elif args.stage in ("predict", "observe"):
        model_stage(args.stage, spec, args.weights, args.out)
    else:
        assert args.stage == "score"
        score(spec, args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", required=True, choices=PRESETS)
    parser.add_argument("--weights", required=True, type=Path, help="Existing local snapshot directory")
    parser.add_argument(
        "--out", required=True, type=Path, help="New directory, not inside the snapshot"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Two lists only; not a scientific estimate"
    )
    parser.add_argument(
        "--stage", choices=("setup", "generate", "predict", "observe", "score"), help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    args.weights = args.weights.resolve(strict=True)
    args.out = args.out.resolve()
    assert args.weights.is_dir() and not args.out.is_relative_to(args.weights)
    if args.stage:
        assert os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("TRANSFORMERS_OFFLINE") == "1"
        child(args)
        return
    spec = preset(args.preset, args.smoke)
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "run.json", dict(spec=spec, weights=MODELS[spec["family"]], code=code_hash()))
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        TOKENIZERS_PARALLELISM="false",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for phase in ("setup", "generate", "predict", "observe", "score"):
        print(phase, flush=True)
        cmd = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "--preset",
            args.preset,
            "--weights",
            str(args.weights),
            "--out",
            str(args.out),
            "--stage",
            phase,
        ]
        if args.smoke:
            cmd.append("--smoke")
        subprocess.run(cmd, env=env, check=True)
        if phase == "predict":
            seal = read(args.out / "sealed.json")
            assert seal["inputs"] == file_hash(args.out / "inputs.json")
            assert seal["calls"] == sum(spec["counts"]) * (11 if spec["comparison"] == "direct" else 26)
            assert not (args.out / "controls.json").exists()
            assert len(seal["base"]) == sum(spec["counts"])
            assert seal["predictions"] == file_hash(args.out / "predictions.jsonl")
    subprocess.run(
        [sys.executable, "-B", str(Path(__file__).with_name("recompute.py")), str(args.out)],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
