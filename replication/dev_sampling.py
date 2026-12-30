"""Pure caller-supplied inputs only. No key source, model loader or saved evidence."""

from itertools import combinations
from math import prod
import re, random
import dev_generation as g
from positions import SITES, NAME_PATTERN, DEV_PATTERN
from settings import current


def buckets(tok, lowercase=4):
    assert lowercase in (3, 4)
    pieces = {}
    for code in sorted(tok.get_vocab(with_added_tokens=False).values()):
        part = tok.decode([code], skip_special_tokens=False)
        if not re.fullmatch(" ?[a-zA-Z]{1,5}", part):
            continue
        for start in range(6):
            text = part[1:] if start == 0 else part
            if not text or (start == 0 and part[:1] != " "):
                continue
            end = start + len(text)
            if end > 6:
                continue
            lower = min(end, lowercase) - min(start, lowercase)
            upper = len(text) - lower
            if re.fullmatch(f"[a-z]{{{lower}}}[A-Z]{{{upper}}}", text):
                pieces.setdefault((start, end), []).append((code, text))
    return pieces


def ranges(pieces, n):
    assert n in (2, 3)
    options = []
    total = 0
    for cuts in combinations(range(1, 6), n - 1):
        edges = (0, *cuts, 6)
        words = [pieces.get(pair, ()) for pair in zip(edges[:-1], edges[1:], strict=True)]
        size = prod(map(len, words))
        if size:
            options.append((total, total + size, words))
            total += size
    if total < 8:
        raise ValueError("insufficient bucket count")
    return total, options


def decode(options, index):
    for lo, hi, words in options:
        if lo <= index < hi:
            i = index - lo
            answer = []
            for choices in reversed(words):
                i, j = divmod(i, len(choices))
                answer.append(choices[j])
            assert not i
            return tuple(reversed(answer))
    raise ValueError("outside tuple support")


def draw_names(tok, bank, rng, limit):
    total, opts = bank
    names = []
    for _ in range(limit):
        row = decode(opts, rng.randrange(total))
        text = "".join(part for code, part in row)
        if text in names or text.lower() in g.SKIP:
            continue
        ids = [code for code, part in row]
        if g.encode(tok, " " + text) != ids:
            continue
        assert re.fullmatch(current().pattern, text)
        names.append(text)
        if len(names) == 8:
            return names
    raise ValueError("fixed per-list attempt limit exhausted")


def schedule(reps, rng):
    assert type(reps) is int and reps == 8
    out = [(a, b, w) for a, b in SITES for w in (6, 7) for _ in range(reps)]
    rng.shuffle(out)
    return out


def prepare(tok, model, phase, seeds, limit):
    assert phase == "development" and model == "llama"
    cfg = current()
    assert model == cfg.model_type and cfg.pattern == (
        DEV_PATTERN if phase == "development" else NAME_PATTERN
    )
    assert phase in ("development", "evaluation") and (phase == "evaluation" or model == "llama")
    assert type(limit) is int and limit == 4096
    assert set(seeds) == {"order", "color", "names6", "names7"} and len(set(seeds.values())) == 4
    assert all(type(x) is int and 0 <= x < 2**256 for x in seeds.values())
    streams = {k: random.Random(g.fingerprint([model, phase, k, x])) for k, x in seeds.items()}
    order = schedule(8, streams["order"])
    pieces = buckets(tok, 3)
    banks = {w: ranges(pieces, w - 4) for w in (6, 7)}
    palette = g.forms(tok)
    jobs = []
    for i, (first, target, w) in enumerate(order):
        names = draw_names(tok, banks[w], streams["names" + str(w)], limit)
        colors = g.next_order(streams["color"])
        job, _ = g.layout(
            tok, i, w, names, colors, palette, first, target, development=phase == "development"
        )
        jobs.append(job)
    return dict(jobs=jobs, palette=palette)
