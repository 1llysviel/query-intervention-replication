"""Table arithmetic only. Run with Python 3.11 and NumPy 2.4.6, without -O."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('Run with assertions enabled')

ROOT = Path(__file__).resolve().parent
SPECS = {
    'qwen_direct': (560, 208, 1342701, 'bits'),
    'qwen_repeat': (560, 208, 1342701, 'bits'),
    'qwen_large': (2975, 1105, 1342701, 'bits'),
    'qwen_oracle17': (2975, 1105, 1342701, 'bits'),
    'llama_direct': (560, 208, 1482701, 'bits'),
    'llama_oracle17': (2975, 1105, 1342701, 'bits'),
}


def arithmetic(label, records):
    n6, n7, seed, format_ = SPECS[label]
    assert format_ == 'bits'
    n = n6+n7
    assert len(records) == n
    groups = {6: [], 7: []}
    cells = [0, 0, 0, 0]
    ties = left = right = 0
    for i, row in enumerate(records):
        width = int(row['width'])
        assert width == (6 if i < n6 else 7)
        assert int(row['within_width_index']) == len(groups[width])
        value = 0
        for j in ('N', 'W'):
            valid, a, d = (int(row[k+'_'+j]) for k in ('valid', 'left', 'dplus'))
            assert valid in (0, 1) and a in (0, 1) and d in (0, 1)
            if valid:
                cells[a+2*d] += 1
            else:
                assert a == d == 0
                ties += 1
            left += a
            right += d
            value += a-d
        groups[width].append(value)
    rng = np.random.Generator(np.random.PCG64(seed))
    totals = np.zeros(10000, dtype=np.int64)
    for width in (6, 7):
        block = np.asarray(groups[width], dtype=np.int64)
        for start in range(0, 10000, 100):
            indices = rng.integers(len(block), size=(100, len(block)))
            totals[start:start+100] += block[indices].sum(axis=1)
    net = sum(map(sum, groups.values()))
    result = dict(lists=n, questions=2*n, seed=seed, net=net, delta=net/(2*n),
                  ci95=np.quantile(totals/(2*n), [.025, .975], method='linear').tolist())
    assert left-right == net == cells[1]-cells[2]
    assert sum(cells)+ties == 2*n
    result.update(left_errors=left, dplus_errors=right, ties=ties, valid=sum(cells), cells=cells)
    return result


def verify():
    summary = json.loads((ROOT/'summary.json').read_bytes())
    assert set(summary) == set(SPECS)
    for name, item in summary.items():
        with (ROOT/(name+'.csv')).open(newline='', encoding='utf-8') as stream:
            result = arithmetic(name, list(csv.DictReader(stream)))
        assert all(item[k] == v for k, v in result.items()), name
        assert item['format']=='bits' and item['comparator']==('O17' if name.endswith('oracle17') else 'Axis')
        print(name, 'recomputed:', json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    verify()
