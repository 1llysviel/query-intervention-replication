from settings import current
import json, re
from hashlib import sha256

HEAD = "Answer with one word. What color is the 7th one?"
QUESTIONS = {
    "N": " Which color appears in 5th position?",
    "W": " Which color appears in the fifth position here?",
}
TAIL = " Answer:"
COLORS = "red blue green yellow black white brown gold pink purple orange gray silver violet cyan tan navy".split()
SKIP = set(COLORS) | set(
    re.findall("[a-z]+", " ".join([HEAD, *QUESTIONS.values(), TAIL, " The is ."]).lower())
)
LIMIT = 2_000_000


def fingerprint(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def encode(tok, text):
    obj = tok.encode(text, add_special_tokens=False)
    assert tok.decode(obj.ids, skip_special_tokens=False) == text and not obj.overflowing
    return obj.ids


def full_ids(tok, text):
    seq = tok.encode(text, add_special_tokens=True)
    assert not seq.overflowing and seq.ids == list(current().bos) + encode(tok, text)
    if current().bos:
        assert seq.ids.count(current().bos[0]) == 1
    return seq.ids


def next_order(stream, orders, used, limit):
    while used < limit:
        row = tuple(stream.sample(COLORS, 8))
        used += 1
        if row not in orders:
            orders.add(row)
            return [COLORS.index(c) for c in row], used
    raise ValueError("fixed order budget exhausted")


def forms(tok):
    result = []
    for c in COLORS:
        row = []
        for v in (c, c.capitalize()):
            ids = encode(tok, " " + v)
            assert len(ids) == 1
            row.append(ids[0])
        result.append(row)
    assert len(set(sum(result, []))) == 34
    return result


def layout(tok, i, w, names, order, palette):
    assert len(set(names)) == len(set(order)) == len(names) == len(order) == 8
    assert all(re.fullmatch("[a-z]{5}[A-Z]", s) and s.lower() not in SKIP for s in names)
    assert set(order) <= set(range(17)) and w in (6, 7)
    up = full_ids(tok, HEAD)
    start = current().start
    assert len(up) == start
    prefix = HEAD
    for entity, k in zip(names, order, strict=True):
        sent = f" The {entity} is {COLORS[k]}."
        ids = encode(tok, sent)
        assert len(ids) == w and ids[-2:] == [palette[k][0], *encode(tok, ".")]
        prefix += sent
        up.extend(ids)
        assert full_ids(tok, prefix) == up
    alt = full_ids(tok, prefix.replace("7th", "5th", 1))
    assert (
        alt[start:] == up[start:]
        and alt[start - 4] != up[start - 4]
        and sum(a != b for a, b in zip(up, alt, strict=True)) == 1
    )
    tail = encode(tok, TAIL)
    assert [tok.decode([v]) for v in tail] == [" Answer", ":"]
    job = dict(i=i, w=w, up=up, alternate=alt, first=7, target=5, eight=order, tail=tail, start=start)
    pins = []
    for k, suffix in QUESTIONS.items():
        job[k] = encode(tok, suffix)
        assert len(job[k]) == 9
        text = prefix + suffix + TAIL
        full = full_ids(tok, text)
        assert full == up + job[k] + tail and len(full) == start + 11 + 8 * w
        for c, row in zip(COLORS, palette, strict=True):
            for v, token in zip((c, c.capitalize()), row, strict=True):
                assert full_ids(tok, text + " " + v) == full + [token]
        pins.append(fingerprint(full))
    return job, pins
