from settings import current

"""Five lowercase ASCII letters and one final uppercase ASCII letter."""

from itertools import product
from math import prod
from collections import Counter
import random, re
import generation as g


def fragments(tok):
    tables = [{n: [] for n in range(1, 6)} for _ in range(3)]
    for code in sorted(tok.get_vocab(with_added_tokens=False).values()):
        piece = tok.decode([code], skip_special_tokens=False)
        if re.fullmatch(" [a-z]{1,5}", piece):
            slot, text = 0, piece[1:]
        elif re.fullmatch("[a-z]{1,4}", piece):
            slot, text = 1, piece
        elif re.fullmatch("[a-z]{0,4}[A-Z]", piece):
            slot, text = 2, piece
        else:
            continue
        tables[slot][len(text)].append((code, text))
    return tables


def ranges(tables, count):
    assert count in (2, 3)
    groups = []
    total = 0
    slots = (0, 2) if count == 2 else (0, 1, 2)
    for lengths in product(range(1, 6), repeat=count):
        if sum(lengths) != 6:
            continue
        parts = [tables[slot][n] for slot, n in zip(slots, lengths, strict=True)]
        span = prod(map(len, parts))
        if span:
            groups.append((total, total + span, parts))
            total += span
    assert total > 0
    return groups, total


def proposal(groups, index):
    for lo, hi, parts in groups:
        if lo <= index < hi:
            v = index - lo
            seq = []
            for options in reversed(parts):
                v, k = divmod(v, len(options))
                seq.append(options[k])
            assert not v
            return list(reversed(seq))
    raise ValueError("invalid token tuple")


def sample(tok, tables, w, need, stream, limit):
    groups, total = ranges(tables, w - 4)
    seen = set()
    output = []
    stats = Counter()
    head = g.encode(tok, " The")
    tail = g.encode(tok, " is red.")
    assert len(head) == 1 and len(tail) == 3
    for _ in range(limit):
        stats["proposed"] += 1
        drawn = proposal(groups, stream.randrange(total))
        text = "".join(k for _, k in drawn)
        codes = [i for i, _ in drawn]
        if text in seen or text.lower() in g.SKIP:
            stats["skip"] += 1
            continue
        if (
            g.encode(tok, " " + text) != codes
            or g.encode(tok, f" The {text} is red.") != head + codes + tail
        ):
            stats["noncanonical"] += 1
            continue
        assert re.fullmatch("[a-z]{5}[A-Z]", text)
        seen.add(text)
        output.append(text)
        if len(output) == need:
            return output, dict(stats)
    raise ValueError("fixed proposal cap")


def generate(tok, streams, counts):
    N6, N7 = counts
    N = N6 + N7
    ENTITIES, M = 8 * N, 2 * N
    widths = [6] * N6 + [7] * N7
    random.Random(streams["widths"]).shuffle(widths)
    palette = g.forms(tok)
    tables = fragments(tok)
    bins = {}
    stats = {}
    for w in (6, 7):
        names, stats[str(w)] = sample(
            tok, tables, w, 8 * widths.count(w), random.Random(streams["names" + str(w)]), g.LIMIT
        )
        bins[w] = iter(names)
    colors = random.Random(streams["colors"])
    used = 0
    orders = set()
    jobs = []
    tables_text = []
    prompts = set()
    seen = set()
    lists = set()
    for i, w in enumerate(widths):
        names = [next(bins[w]) for _ in range(8)]
        order, used = g.next_order(colors, orders, used, g.LIMIT)
        job, pins = g.layout(tok, i, w, names, order, palette)
        jobs.append(job)
        tables_text.append(dict(i=i, width=w, names=names, colors=[g.COLORS[c] for c in order]))
        seen.update(names)
        prompts.update(pins)
        lists.add(g.fingerprint(job["up"][current().start :]))
    assert len(seen) == ENTITIES and len(orders) == len(lists) == N and len(prompts) == M
    return dict(jobs=jobs, palette=palette, tables=tables_text), dict(
        proposals=stats,
        colors=used,
        names=len(seen),
        lists=len(lists),
        prompts=len(prompts),
        ordered=len(orders),
    )
