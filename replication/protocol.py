"""Public, deterministic synthetic replication presets. Neither historical data nor historical seeds."""

import hashlib
import json
from pathlib import Path

if not __debug__:
    raise RuntimeError("Do not disable assertions")

PRESETS = {
    # family, comparison, width-6 count, width-7 count, master seed, bootstrap seed
    "qwen-direct": ("qwen2", "direct", 560, 208, 9305101, 9315101),
    "qwen-repeat": ("qwen2", "direct", 560, 208, 9305102, 9315102),
    "qwen-large": ("qwen2", "direct", 2975, 1105, 9305103, 9315103),
    "llama-direct": ("llama", "direct", 560, 208, 9305104, 9315104),
    "qwen-menu": ("qwen2", "menu", 2975, 1105, 9305105, 9315105),
    "llama-menu": ("llama", "menu", 2975, 1105, 9305106, 9315106),
}
STRENGTHS = tuple(i / 4 for i in range(-8, 9) if i not in (0, 1, 2, 4))
NAMES = {
    "direct": ["Axis", "D+"],
    "menu": [f"t={v:g}" for v in STRENGTHS] + ["G", "H", "R", "D+", "history"],
}


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def put(path, data):
    with path.open("xb") as handle:
        written = handle.write(data)
        assert written == len(data)
    assert file_hash(path) == digest(data)
    return digest(data)


def save(path, obj):
    return put(path, encoded(obj))


def read(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        assert digest(raw) == expected, f"Hash mismatch: {path.name}"
    obj = json.loads(raw)
    assert encoded(obj) == raw
    return obj


def code_hash():
    root = Path(__file__).resolve().parent
    paths = sorted(root.glob("*.py")) + [root / "models.json"]
    return digest(encoded({path.name: file_hash(path) for path in paths}))


def preset(name, smoke=False):
    family, comparison, n6, n7, master, bootstrap = PRESETS[name]
    if smoke:
        n6, n7 = 1, 1
        master += 10000
        bootstrap += 10000

    def seeds(stage, keys):
        return {k: int(digest(f"{name}/{master}/{stage}/{k}".encode())[:16], 16) >> 1 for k in keys}

    return dict(
        name=name,
        family=family,
        comparison=comparison,
        smoke=smoke,
        counts=[n6, n7],
        master=master,
        bootstrap=bootstrap,
        draws=10000,
        formal=seeds("formal", ["names6", "names7", "colors", "widths", "runtime"]),
        development=seeds("development", ["names6", "names7", "order", "color", "runtime"])
        if family == "llama"
        else None,
    )
