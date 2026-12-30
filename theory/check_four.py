"""Four-position examples and two loss functions. No model or empirical inputs."""
import csv
from fractions import Fraction as F
from itertools import permutations
from math import hypot, isclose, log, sqrt
from pathlib import Path

DATA = Path(__file__).resolve().parent


def close(a, b):
    assert isclose(a, b, rel_tol=1e-10, abs_tol=2e-12), (a, b)


def head(values):
    """The two column means fix the whole sweep, not both controls."""
    v = list(map(F, values))
    assert 2*v[0] + v[2] == 3 and v[1] + 2*v[3] == -3
    p = [F(r, 6) for r in (2, 1, 1, 2)]
    assert sum(w*t*t for w, t in zip(p, v)) <= 9
    x = sum(n*t for n, t in zip((6, 3, 2, 4), v))/15
    y = sum(n*t for n, t in zip((8, 1, 6, 3), v))/18
    return x, y


def ellipse(x, y):
    return (15*x - 1)**2 + (25*x + 24*y - 15)**2


def geometry():
    h1 = head([3, 0, -3, F(-3, 2)])
    h2 = head([F(3, 2), 3, 0, -3])
    c = F(3, 10)
    assert h1 == (F(2, 5), F(1, 12)) and h2 == (F(2, 5), F(1, 3))
    assert h1[0] > c > h1[1] and h2[0] > h2[1] > c
    upper = lambda x: (15 - 25*x + sqrt(64-(15*x-1)**2))/24
    assert upper(.4) > c > upper(.5)
    # Corner inside: both independent gates are locally active. Outside:
    # a supporting halfspace rules out simultaneous x<=c,y<=c (low c)
    # or x>=c,y>=c (high c). Nonconstant examples exclude zero readings.
    for t in (F(1, 10), F(1, 2)):
        u, v = 15*t-1, 49*t-15
        assert ellipse(t, t) > 64
        assert (15*u+25*v)*(t-c) > 0 and 24*v*(t-c) > 0
        for x,y in ((F(3, 5), 0), (F(1, 15), F(5, 9))):
            assert ellipse(x, y) <= 64 and ((x>t>y) == (x>y))
    assert ellipse(c, c) < 64
    print('[Fixed head] x=.40 for both, y=1/12 or 1/3: opposite verdicts at .30.')
    print(f'  At x=.50, upper y={upper(.5):.9f}. Unrestricted count at .10/.30/.50: 1/2/1.')


def depth_bounds(w):
    # In a=x-c,b=c-y coordinates let the successful point be (t,t).
    # Equal-read failures are ((1+2w)t,-t) and (-t,(1+2/w)t).
    # Solve for their intersections with the original ellipse, using a
    # rescaled second ray to include w=0 without division by zero.
    def endpoint(d, e):
        lo, hi = 0., 1.
        assert ellipse(.3+d*hi, .3-e*hi) > 64
        for _ in range(65):
            t = (lo+hi)/2
            if ellipse(.3+d*t, .3-e*t) > 64:
                hi = t
            else:
                lo = t
        return (lo+hi)/2
    return endpoint(1+2*w, -1), w*endpoint(-w, 2+w)


def estimation(w):
    # Same reading: dx=w*dy. Maximal half-chord on the radius-eight disk.
    return 8/hypot(15*w, 25*w+24)


def loss_switch():
    lo, hi = 0., 1.
    for _ in range(60):
        w = (lo+hi)/2
        left, right = depth_bounds(w)
        if left > right:
            lo = w
        else:
            hi = w
    w = (lo+hi)/2
    left, right = depth_bounds(w)
    close(left, right)
    # Verify the all-linear lower-bound witness at the crossing.
    t = max(left, right)
    u, v = (1+2*w)*t, (1+2/w)*t
    close(2*t/(u+t) + 2*t/(v+t), 1)
    for a, b in [(u,-t),(-t,v)]:
        close(ellipse(.3+a, .3-b), 64)
        close(a+w*b, (1+w)*t)
    assert ellipse(.3+t, .3-t) < 64 and ellipse(.3-t, .3+t) < 64
    length = hypot(log(32/17,4), log(2/3,4))
    grid = sorted([i/200 for i in range(201)] + [w])
    for name in ('objectives.csv', 'depth.csv'):
        with (DATA/name).open(encoding='utf-8', newline='') as src:
            rows = list(csv.DictReader(src))
        assert len(rows) == len(grid) == 202
        for weight, row in zip(grid, rows):
            a, b = depth_bounds(weight)
            close(weight, float(row['lambda']))
            close(max(a,b), float(row['worst_mistake_depth']))
            if name == 'objectives.csv':
                close(estimated := estimation(weight), float(row['worst_max_error']))
                assert estimated >= estimation(1) and max(a,b) >= t-1e-12
            else:
                close(a, float(row['b_failure_bound']))
                close(b, float(row['a_failure_bound']))
                q1, q2 = float(row['q1']), float(row['q2'])
                close(4**q1, (12+20*weight)/(12+5*weight))
                close(hypot(q1,q2), length)
                assert q2 != 0
    print(f'[Different objective] 202 weights; decision weight {w:.8f}.')
    for x in (0., 1., w):
        print(f'  weight={x:.8f}  worst Max={estimation(x):.8f}  worst depth={max(depth_bounds(x)):.8f}')
    print(f'  vs exact gap: Max {100*(estimation(w)/estimation(1)-1):+.2f}%, depth {100*(t/max(depth_bounds(1))-1):+.2f}%.')
    print(f'  vs x only: depth {100*(t/max(depth_bounds(0))-1):+.2f}%. Not model error rates.')


def search():
    triples = [head([F(x,m) for x in row]) for m,row in
               [(10,[23,14,-16,-22]),(50,[101,38,-52,-94]),(50,[81,198,-12,-174])]]
    assert triples[0][0]-triples[0][1] == triples[2][0]-triples[2][1]
    assert [[i+1 for i,(x,y) in enumerate(triples) if x>c>y]
            for c in (F(1,4),F(3,10),F(9,20))] == [[1],[1,2,3],[3]]
    def cost(order, first):
        paid = 0
        for count,(x,y) in enumerate(order,1):
            gates = (x>F(1,4), y<F(1,4))
            paid += 1+int(gates[first])
            if all(gates):
                return paid,count
        raise AssertionError('missing verified hit')
    sums = [tuple(F(sum(k), len(k)) for k in zip(*(cost(a,i) for a in permutations(triples)))) for i in (0,1)]
    assert sums == [(4,2),(3,2)]
    print('[Three shuffled heads] checks to first hit 4 -> 3; visits 2 -> 2.')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O to enable all checks.')
    geometry()
    loss_switch()
    search()
