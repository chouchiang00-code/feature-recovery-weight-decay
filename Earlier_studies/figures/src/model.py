"""Shared post-update events and analytical quantities. No simulation or I/O."""
from __future__ import annotations
import numpy as np

def policy(b, w, eps, sign=1):
    return np.where(np.asarray(b) + sign*np.asarray(w) > 0, 1.-eps*.5, eps*.5)

def events(w, b, target=.5):
    """W, D. Both greedy ties choose safe. Inputs must be unrounded."""
    w, b = np.asarray(w), np.asarray(b)
    if not (np.isfinite(w).all() and np.isfinite(b).all()):
        raise ValueError('Non-finite state')
    return w > target, (b+w > 0) & (b-w <= 0)

def first_check(t, cutoff):
    """Non-positive/NaN first-check indices are censored. Times start at one."""
    t = np.asarray(t)
    return (t > 0) & (t <= cutoff)

def grid(*lengths, every=20):
    """Post-update check indices, restarting the counter at each new phase."""
    return np.concatenate([off+np.arange(every, n+1, every)
                           for n,off in zip(lengths,np.cumsum((0,)+lengths[:-1]))])

def wilson(k, n, z=1.96):
    """Return proportions. z matches the author's convention."""
    k = np.asarray(k)
    n = np.asarray(n)
    if np.any(n <= 0) or np.any(k < 0) or np.any(k > n) or np.any(k != np.floor(k)):
        raise ValueError('Invalid binomial count')
    p = k/n
    den = 1+z*z/n
    c = (p + .5*z*z/n)/den
    d = z*np.sqrt((p*(1-p)+.25*z*z/n)/n)/den
    return np.maximum(0, c-d), np.minimum(1, c+d)

def bounds(eps, g=1.5, m=-.5):
    e = np.asarray(eps)
    return e*g/2, np.minimum((1-e/2)*(m+g), e*(g-m)/2)

def coexist(eps, lam, g=1.5, m=-.5):
    lo, hi = bounds(eps,g,m)
    return (lo < lam) & (lam < hi)

def branch(eps, lam=.01, g=1.5, m=-.5):
    """Candidate coordinates plus validity flag. Evaluate signs without cancellation."""
    e = np.asarray(eps)
    if np.any((e <= 0) | (e >= 1)):
        raise ValueError('0 < epsilon < 1 required')
    w = g-lam/(e*(1-e/2))
    b = m+(1-e)*(g-w)
    return w, b, lam < bounds(e,g,m)[1]

def drift(time, state, eps=.012, lam=.01, g=1.5, m=-.5):
    b, th, rho = state
    w = th*rho
    rp, rm = policy(b,w,eps), policy(b,w,eps,-1)
    p, d = (rp+rm)/2, (rp-rm)/2
    c = d*(m-b)+p*(g-w)
    return np.array([p*(m-b)+d*(g-w), rho*c-lam*th, th*c-lam*rho])

def budget(s, lam, g=1.5, hi=.1, lo=.004, eta=.02, wc=.5):
    """Minimum nominal additional pulls within Proposition 3 only. eta=1 gives MF units."""
    s, lam, hi = np.broadcast_arrays(s, lam, hi)
    ok = ((s>0) & (s*s<wc) & (lo>=0) & (lo<hi) & (hi<=1) &
          (lo*g<lam) & (lam<hi*(g-wc)) & (eta>0))
    if not np.all(ok):
        raise ValueError('Outside the scalar benchmark assumptions')
    A = hi*g-lam
    logratio = np.log(wc/(s*s))+np.log(A-hi*s*s)-np.log(A-hi*wc)
    return (hi-lo)*logratio/(2*A*eta)

def theory_steps(K):
    """Fixed U/K passage benchmark. Only integer action counts 1,...,39 are feasible."""
    k = np.asarray(K)
    if not np.all((k>=1) & (k<40) & (k==np.floor(k))):
        raise ValueError('The finite-time bound is strict')
    u=.4/k
    return budget(.1*np.exp(-1),.01,hi=u,lo=0)/u
