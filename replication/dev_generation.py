from positions import SITES, TAIL, templates
from settings import current
import json, re
from hashlib import sha256

COLORS = "red blue green yellow black white brown gold pink purple orange gray silver violet cyan tan navy".split()
SKIP = set(COLORS) | set(
    re.findall(
        "[a-z]+", " ".join([v for a, b in SITES for v in templates(a, b)] + [TAIL, " The is ."]).lower()
    )
)
LIMIT = 2_000_000


def fingerprint(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def encode(tok, text):
    # Chunks, suffixes and forms never receive a second beginning-of-sequence token.
    obj = tok.encode(text, add_special_tokens=False)
    assert tok.decode(obj.ids, skip_special_tokens=False) == text and not obj.overflowing
    return obj.ids


def full_ids(tok, text):
    raw = encode(tok, text)
    ids = tok.encode(text, add_special_tokens=True)
    assert not ids.overflowing and ids.ids == list(current().bos) + raw
    return ids.ids


def next_order(stream):
    # Draw independently across lists. No exclusion of another list's order.
    return stream.sample(range(len(COLORS)), 8)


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


def layout(tok, i, w, names, order, palette, first, target, *, development=False):
    lead, alternate, digit, word = templates(first, target)
    assert type(i) is int and i >= 0
    assert len(set(names)) == len(set(order)) == len(names) == len(order) == 8
    assert all(re.fullmatch(current().pattern, s) and s.lower() not in SKIP for s in names)
    assert set(order) <= set(range(17)) and w in (6, 7)
    up = full_ids(tok, lead)
    assert len(up) == current().start
    prefix = lead
    for entity, k in zip(names, order, strict=True):
        sent = f" The {entity} is {COLORS[k]}."
        ids = encode(tok, sent)
        assert len(ids) == w and ids[-2:] == [palette[k][0], *encode(tok, ".")]
        prefix += sent
        up.extend(ids)
        assert full_ids(tok, prefix) == up
    alt = full_ids(tok, alternate + prefix[len(lead) :])
    assert (
        alt[current().start :] == up[current().start :]
        and sum(a != b for a, b in zip(up, alt, strict=True)) == 1
    )
    tail = encode(tok, TAIL)
    assert [tok.decode([v]) for v in tail] == [" Answer", ":"]
    job = dict(
        i=i,
        w=w,
        up=up,
        alternate=alt,
        first=first,
        target=target,
        eight=order,
        tail=tail,
        start=current().start,
    )
    pins = []
    for k, suffix in (("N", digit),) if development else (("N", digit), ("W", word)):
        job[k] = encode(tok, suffix)
        assert len(job[k]) == 9
        text = prefix + suffix + TAIL
        full = full_ids(tok, text)
        assert full == up + job[k] + tail and len(full) == current().start + 11 + 8 * w
        for c, row in zip(COLORS, palette, strict=True):
            for v, token in zip((c, c.capitalize()), row, strict=True):
                assert full_ids(tok, text + " " + v) == full + [token]
        pins.append(fingerprint(full))
    return job, pins
