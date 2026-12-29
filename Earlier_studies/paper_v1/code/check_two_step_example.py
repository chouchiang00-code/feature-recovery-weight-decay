"""Rational interval enclosure for the two-update finite-budget example."""
from fractions import Fraction as F
from itertools import product
from math import exp

ETA, LAM = F(3,100), F(1,100)
M, G = F(-13,20), F(3,2)
BASE, CAP = F(1,160), F(1,10)
R = F(1,100)
INITIAL = M, M, F(3,4), F(3,4)
ALPHABET = (1,0,-1)  # favorable pull, safe, unfavorable pull


def step(state,x):
    l,h,s,t=state
    assert s>0
    err=[M+G*x+e-b-a*a*x if x else F(0)
         for b,a,e in product((l,h),(s,t),(-R,R))]
    factor=[a*(1+ETA*(x*e-LAM)) for a,e in product((s,t),err)]
    return l+ETA*min(err),h+ETA*max(err),min(factor),max(factor)


def enclose(path):
    state=INITIAL
    for x in path:
        state=step(state,x)
    l,h,s,t=state
    assert s>0 and h-s*s<F(-6,5)
    return l+s*s,h+t*t


def main():
    first=max(enclose([x])[1] for x in ALPHABET)
    fail=max(enclose(path)[1] for path in product(ALPHABET,repeat=2) if path!=(1,1))
    hit=enclose((1,1))[0]
    hold=min(enclose((1,1,z))[0] for z in ALPHABET)
    assert first<F(-26,1000) and fail<F(-20,1000)
    assert hit>F(28,1000) and hold>F(28,1000)
    print("First maximum, failure maximum, hit minimum, hold minimum")
    print(*(float(v) for v in (first,fail,hit,hold)))
    full=CAP*BASE/4
    spread=(CAP+BASE)**2/16
    tail=6*exp(-25/2)
    assert float(spread)-tail>float(full)+tail
    print("Concentrated / equal / Gaussian error bound")
    print(float(full),float(spread),tail)


if __name__=="__main__":
    main()
