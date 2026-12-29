"""Deterministic control and finite-step bounds for the original policy."""
from __future__ import annotations
from closed_loop_common import np
from dataclasses import dataclass
from math import exp, log, sqrt, ceil, prod, inf
from scipy.optimize import brentq
from scipy.integrate import solve_ivp, quad


@dataclass(frozen=True)
class Product:
    tag: str
    factors: tuple[float, ...]
    lam: float
    b0: float = -.25
    m: float = -.65
    g: float = 1.5
    base: float = .00625
    cap: float = .10
    sigma: float = .5

    @property
    def M(self):
        return -self.m

    @property
    def depth(self):
        return len(self.factors)

    @property
    def w0(self):
        return prod(self.factors)

    @property
    def h(self):
        return 2*self.base*(1-self.base)

    @property
    def k(self):
        return 1-2*self.base

    def F(self, w):
        return (self.g-w)*w**(1-2/self.depth)

    def bias(self, t, rate=None):
        return self.m+(self.b0-self.m)*exp(-(rate or self.cap)*t)

    def informative(self):
        r = 1-2/self.depth
        peak = self.g*r/(1+r)
        if self.h*self.F(peak) <= self.lam:
            return None
        w = brentq(lambda w:self.h*self.F(w)-self.lam, peak, self.g)
        b = self.m+self.k*(self.g-w)
        return b, w

    def seed_floor(self):
        if self.depth == 2:
            return 0. if self.cap*self.g > self.lam else inf
        r = 1-2/self.depth
        peak = self.g*r/(1+r)
        if self.cap*self.F(peak) <= self.lam:
            return inf
        return brentq(lambda w:self.cap*self.F(w)-self.lam, 0., peak)**(1/self.depth)


CASES = (Product("d2", (.08, .08), .01),
         Product("d2_unequal", (.08*1.15, .08/1.15), .01),
         Product("d3", (.12,)*3, .0085),
         Product("d4", (.30,)*4, .0075),
         Product("d3_small", (.04,)*3, .0085))


def w2(p, t, u=None, w=None):
    """Balanced two-factor smooth blind flow, extended past switching."""
    w = p.w0 if w is None else w
    u = p.cap if u is None else u
    A = u*p.g-p.lam
    if A == 0:
        return w/(1+2*u*w*t)
    return w / (np.exp(-2*A*t) - (u*w/A)*np.expm1(-2*A*t))


def blind_rhs(p, u):
    def rhs(_t, state):
        b, z = state[0], state[1:]
        w = np.prod(z)
        return np.r_[u*(p.m-b), u*(p.g-w)*w/z - p.lam*z]
    return rhs


def active_rhs(p, u):
    def rhs(_t, state):
        b, z = state[0], state[1:]
        w = np.prod(z)
        k = 1-2*u
        c = .5*(k*(p.m-b)+p.g-w)
        return np.r_[.5*(p.m-b+k*(p.g-w)), c*w/z-p.lam*z]
    return rhs


def boundary(_t, state):
    return state[0]+np.prod(state[1:])


boundary.terminal = True
boundary.direction = 1


def max_switch(p, horizon=500.):
    return solve_ivp(blind_rhs(p,p.cap), (0.,horizon), np.r_[p.b0,p.factors],
                     rtol=2e-11, atol=1e-13, events=boundary, dense_output=True,
                     method="DOP853", max_step=1.0)


def policy_certificate(p, L=.50):
    d = p.depth
    peak = p.g*(d-2)/(2*d-2)
    R = p.w0**(2/d)*sum(z**(-2) for z in p.factors)/d
    trap_gap = p.lam-p.base*R*p.F(min(p.M,peak))
    assert p.b0 >= p.m and p.b0 < -p.w0 and trap_gap>0
    sol = max_switch(p)
    active = p.informative()
    if active is None:
        raise ValueError("This illustration requires a stable informative equilibrium")
    bi, wi = active
    B = p.m+p.k*(p.g-L)
    cap_face = p.m+(1-2*p.cap)*p.g
    assert B<L and cap_face>=0 and p.h*min(p.F(L),p.F(p.M))>p.lam
    assert bi+wi>0 and bi-wi<0
    hit = bool(len(sol.t_events[0]))
    row = dict(case=p.tag, d=d, b0=p.b0, w0=p.w0, lam=p.lam, u0=p.base, u1=p.cap,
               R0=R, trap_slack=trap_gap, L=L, bias_ceiling=B, cap_face=cap_face,
               lower_face_slack=p.h*min(p.F(L),p.F(p.M))-p.lam,
               informed_bias=bi, informed_weight=wi, seed_floor=p.seed_floor(),
               reached=int(hit), t_star="", w_star="", cost="", time_fixed_target="",
               analytic_error="", pre_speed="", post_speed="", distance_at_1000="")
    if not hit:
        assert np.ptp(p.factors)==0 and p.factors[0] < p.seed_floor()
        return row
    t = float(sol.t_events[0][0])
    state = sol.y_events[0][0]
    W = prod(state[1:])
    assert W>=L and W<=p.M+1e-9 and abs(W+p.bias(t))<1e-9
    assert abs(W+state[0])<1e-9
    def speed(rhs):
        v = rhs(t,state)
        return v[0]+sum(W*v[1:]/state[1:])
    before, after = speed(blind_rhs(p,p.cap)), speed(active_rhs(p,p.cap))
    assert min(before,after)>0
    post = solve_ivp(active_rhs(p,p.base),(0,1000),state,rtol=2e-10,atol=1e-12,
                     method="DOP853", max_step=.5)
    w = np.prod(post.y[1:],axis=0)
    assert np.min(w-post.y[0]) > 0 and np.min(w+post.y[0])>=-1e-9
    err = max(abs(w[-1]-wi), abs(post.y[0,-1]-bi))
    row.update(t_star=t, w_star=W, cost=t*(p.cap-p.base), pre_speed=before,
               post_speed=after, distance_at_1000=err)
    if np.ptp(p.factors)==0:
        def to(target):
            return quad(lambda v:1/(d*v*(p.cap*p.F(v)-p.lam)),
                        p.w0,target,epsabs=1e-12,epsrel=2e-12)[0]
        row["time_fixed_target"] = to(p.M)
        row["analytic_error"] = abs(t-to(W))
        assert row["analytic_error"]<2e-8
    return row


def bound2(p, eta, N, delta=.05, budget=None):
    """Time-uniform stopped log-amplitude bound. Budget in rescaled time."""
    assert p.depth==2 and p.factors[0]==p.factors[1]
    A = min(N*p.cap, N*p.base + budget/eta) if budget is not None else N*p.cap
    a = log(10/delta)
    count = sqrt(2*A*a)+2*a/3
    J = min(N,ceil(A+count))
    rho = sqrt(2*eta*(p.g**2+p.sigma**2)*log(10*J/delta)/(2-eta))
    z = p.b0-p.m
    b_err = rho+z*(eta*count+J*eta**2/(2*(1-eta)))
    noise = sqrt(2*J*((z+rho)**2+p.sigma**2)*a)
    K = p.lam+p.g+z+rho+p.sigma*sqrt(2*log(10*J/delta))
    conditions = eta<1 and 2*eta*p.cap*p.g<=1 and rho<min(p.g-p.M,-p.b0) and eta*K<1
    if eta*K>=1:
        return False, b_err, inf, rho, J
    rem = eta**2*((N-J)*p.lam**2+J*K**2)/(2*(1-eta*K))
    l_err = 2*eta*(p.g*count+noise)+rem+N*eta**2*p.cap*p.g*(p.cap*p.g+p.lam)
    return conditions, b_err, l_err, rho, J


def time_window(p, eta, N, delta=.05):
    """Integer-time bounds, using the same horizon for the entire confidence event."""
    valid, db, dl, rho, J = bound2(p,eta,N,delta)
    out=dict(valid=int(valid), b_error=db, log_error=dl, rho=rho, max_pulls=J,
             first_possible_step=1, guaranteed_step="", time_lo=eta, time_hi="")
    if not valid:
        return out
    # First step where upper curve is positive; likewise first on lower curve.
    # Use all integer checkpoints, without assuming monotonicity near time zero.
    found = [None,None]
    for i in range(1,N+1,32768):
        t = eta*np.arange(i,min(i+32768,N+1))
        b = p.m+(p.b0-p.m)*np.exp(-p.cap*t)
        w = w2(p,t)
        for j, sign in enumerate((1,-1)):
            if found[j] is not None:
                continue
            good = np.flatnonzero(b+sign*db+w*exp(sign*2*dl)>0)
            if len(good):
                found[j]=int(i+good[0])
        if found[1] is not None:
            break
    lb, ub = found
    out.update(first_possible_step=lb or N+1, time_lo=eta*(lb or N+1))
    if ub is not None:
        out.update(guaranteed_step=ub,time_hi=eta*ub)
    return out
