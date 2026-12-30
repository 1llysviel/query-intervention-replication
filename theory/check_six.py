"""Exact certificates for the six-slot walkthrough in Appendix B and C.3.

No model/data imports. Four historical queries and one additional query.
The chosen policies are determined from rows, before the witness values.
Use: python3 -I -B -S -W error check_six.py
"""
from fractions import Fraction as F
from math import prod, sqrt

j = range(6)  # 2*k+i; k is slot, i is item.  In the drawing A=(0,2,4), B=(1,3,5).
p = (F(1, 6),) * 6
p10 = tuple(F(1 + t % 2, 9) for t in j)
p01 = tuple(F(4 ** (t // 2), 42) for t in j)
pplus = tuple(p[t] + (p10[t] - p01[t]) / 2 for t in j)
for row in (p, p10, p01, pplus):
    assert min(row) > 0 and sum(row) == 1
    print('numerators /252: A', [int(252*u) for u in row[::2]], 'B', [int(252*u) for u in row[1::2]])
assert tuple(252*u for u in pplus) == (53, 67, 44, 58, 8, 22)
# q=(0,2) realizes pplus: the second scaled key is log(pplus_j/p_j)/2.
# It is not affine in j (the ratios of consecutive weights are unequal).
assert pplus[1] ** 2 != pplus[0] * pplus[2]
assert all(pplus[l] > pplus[l+2] for l in range(4))
assert all(pplus[l+1] > pplus[l] for l in (0, 2, 4))

# Enclose the fourth root and all axial probability rows using only rationals.
# x=t*4 is an integer, so the probabilities are proportional to root**(x*j).
a = F('1.18920711500272')
b = a + F(1, 10**14)
assert a**4 < 2 < b**4

def row_bounds(x):
    def z(t):
        if x % 4 == 0:
            v = F(2)**((x//4)*t)
            return v, v
        return sorted((a**(t*x), b**(t*x)))
    lo, hi = zip(*(z(t) for t in j))
    return tuple((l/sum(hi), h/sum(lo)) for l,h in zip(lo,hi))

rows = {x: row_bounds(x) for x in range(-8, 9)}
axis = tuple(u for u,_ in rows[8])
assert axis == tuple(F(4**t,1365) for t in j)
assert all(l == h for l,h in rows[8])
# Recover the two recombined rows directly from the baseline and live endpoint.
live = tuple(u for u,_ in rows[4])
for start in (0,1):
    assert sum(live[start::2]) == F(1+start,3)
    for t in range(start,6,2):
        assert p10[t] == sum(live[start::2])*p[t]/sum(p[start::2])
        assert p01[t] == sum(p[start::2])*live[t]/sum(live[start::2])

# Certify the minimizer without needing a solver or trusting a rounded minimum.
# W(b)=sqrt(6)*(b-p). For every column except t=2, |w . b| < 1/2.
w = (1, -1, 1, -15, 19, -5)
def dot(u,v):
    return sum(x*y for x,y in zip(u,v,strict=True))
assert dot(w,p) == 0 and dot(w,p01) == 4 and dot(w,w) == 614
assert len(set(rows)-{0,1,2,4}) == 13
bound = 0
for x in range(-8,8):
    upper = sum(max(c*l,c*h) for c,(l,h) in zip(w,rows[x]))
    lower = sum(min(c*l,c*h) for c,(l,h) in zip(w,rows[x]))
    bound = max(bound, upper, -lower)
assert bound < F(1,2)
# With coefficient l1 <= 2, duality gives a lower bound on the 01 residual.
print('max |w.p(t)| at all grid points except 2 <=', f'{float(bound):.10f}', '(rounded)')
assert F(54,614) > F('0.296')**2
print('12 rejected choices: H2 > 3*sqrt(6/614) =', sqrt(54/614))

def upper2(y, coeff):
    assert len(coeff)==4 and sum(map(abs,coeff)) <= 2
    squares = []
    for t in j:
        lo = hi = y[t]-p[t]
        for x,c in zip((1,2,4,8),coeff):
            u,v = rows[x][t]
            terms = (c*(u-p[t]), c*(v-p[t]))
            lo -= max(terms)
            hi -= min(terms)
        squares.append(max(lo**2,hi**2))
    return 6*sum(squares)

u = upper2(p10,(1,0,F(-2,3),F(1,3)))
v = upper2(p01,(0,0,F(3,2),F(-1,2)))
assert max(u,v) < F('0.296')**2
print('t=2 feasible upper bounds:', sqrt(u),sqrt(v))
print('Axis chosen: (2,0). D+ solves the row target exactly: (0,2).')

# Now specialize the manuscript's five-root witness to the selected strength.
# H(z)=6 prod_l [(z-z_l)/(1+z_l)].  H(-1)=-6, H(1)=0; all five
# axial evaluations of H vanish. H(-2) is negative. Its magnitude decreases
# in each z_l, so the two rational endpoint vectors enclose it rigorously.
base = tuple(F(30*(t%2)+7*(t//2)-22,100) for t in j)
assert dot(base,p) == 0 and dot(base,live) == F(1,10)
assert dot(base,p10) == dot(base,p01) == F(1,20)
assert dot(base,axis) == F(101,650)
assert dot(tuple(v*v for v in base),p) == F(773,30000)
# Parity and the sign pattern give sum(h_odd)=3, sum(h_even)=-3.
# Thus ||h||_p<=sqrt(3), and ||base||_p + .9*sqrt(3) < sqrt(3).
assert dot(tuple(v*v for v in base),p) < F(3,100)
roots_lo=(F(1),a,a*a,F(2),F(4))
roots_hi=(F(1),b,b*b,F(2),F(4))
def H(z,roots):
    return 6*prod((z-r)/(1+r) for r in roots)
for r in (roots_lo,roots_hi):
    assert H(-1,r)==-6 and all(H(z,r)==0 for z in r)
    assert H(-2,r)<0
    x = F(1,20)+F(9,10)/3
    y = F(1,20)+F(9,10)*H(-2,r)/168
    x2, y2 = F(1,10)-x, F(1,10)-y
    assert x == F(7,20) and x2==F(-1,4)
    assert x > F(1,20) > y and y2 > F(1,20) > x2
    assert F('.2294651294768') < (x-y)/2 < F('.2294651294771')
    assert (x-y)/2 == -(x2-y2)/2

for t in [0,1,2,4,8]:
    vals=[sum(min(e*l,e*h) for e,(l,h) in zip(base,rows[t])),sum(max(e*l,e*h) for e,(l,h) in zip(base,rows[t]))]
    assert vals[1]-vals[0]<F(1,10**11)
    print('shared axial reading at', F(t,4), ':', f'{float(sum(vals)/2):.10f}')
print('D+ readings: +.229465129477 and -.229465129477 to 12 decimals.')
print('The observed order differs. The two values were constructed for these five')
print('axis points. This is not equality throughout the sweep, or universal verdict recovery.')
