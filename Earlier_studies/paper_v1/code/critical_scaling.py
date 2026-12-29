"""Depth-dependent commitment cutoff and stochastic critical-window constants."""
from __future__ import annotations
from closed_loop_common import np, csv_out
from closed_loop_theory import CASES
from numpy.polynomial import Polynomial as Poly
from scipy.integrate import quad, solve_ivp
from math import log,exp,sqrt
from functools import lru_cache

DEEP = CASES[2:4]


def seed(p,t):
    n=2*p.depth-2
    s=p.factors[0]
    return s*exp(-p.lam*t)/(1+(p.base/p.lam)*s**n*(-np.expm1(-n*p.lam*t)))**(1/n)


@lru_cache(None)
def constants(p):
    d=p.depth
    lo=p.seed_floor()
    sc=p.M**(1/d)
    si=p.factors[0]
    assert 0<lo<si<sc
    n=2*d-2
    ratio=p.base/p.lam
    tc=log((lo**(-n)+ratio)/(si**(-n)+ratio))/(n*p.lam)
    beta=p.lam*lo+p.base*lo**(2*d-1)
    assert abs(seed(p,tc)-lo)<2.e-12
    # Divide out the simple zero before quadrature of the regular part.
    s=Poly([0,1])
    f=p.cap*(p.g-s**d)*s**(d-1)-p.lam*s
    Q,remainder=divmod(f,s-lo)
    k=float(Q(lo))
    J,remainder2=divmod(Q-k,s-lo)
    assert max(abs(remainder(0)),abs(remainder2(0)))<1.e-12 and k>0
    assert abs(k-p.cap*d*lo**d*((1-2/d)*lo**(-2)*(p.g-lo**d)-lo**(d-2)))<1e-10
    def reg(a,b):
        return quad(lambda x:-J(x)/Q(x),a,b,epsabs=1.e-12,epsrel=1.e-12)[0]
    psi=(sc-lo)*exp(reg(lo,sc))
    def pre(s):
        return -p.lam*s-p.base*s**(2*d-1)
    def var(s,g,u):
        return u*s**(2*d-2)*(p.sigma**2+(1-u)*(g-s**d)**2)
    def before(t,state):
        x,v=state
        jac=-p.lam-(2*d-1)*p.base*x**(2*d-2)
        return pre(x),2*jac*v+var(x,0.,p.base)
    sol=solve_ivp(before,(0,tc),(si,0.),method="DOP853",rtol=1.e-12,atol=1.e-15,max_step=.5)
    assert sol.success and abs(sol.y[0,-1]-lo)<1.e-11
    pre_var=beta**2*quad(lambda x:var(x,0.,p.base)/(-pre(x))**3,lo,si,epsabs=1.e-13)[0]
    assert abs(pre_var-sol.y[1,-1])<1.e-12
    post_var=var(lo,p.g,p.cap)/(2*k)
    sigma=sqrt(pre_var+post_var)
    assert p.base*p.F(min(p.M,p.g*(d-2)/(2*d-2)))<p.lam
    assert p.m+p.k*(p.g-p.M)<p.M and p.m+(1-2*p.cap)*p.g>=0
    assert min(p.cap,p.h)*p.F(p.M)>p.lam
    return dict(case=p.tag,lo=lo,upper=sc,t_cut=tc,beta=beta,kappa=k,
                log_cost_slope=(p.cap-p.base)/k,psi=psi,pre_var=pre_var,post_var=post_var,
                sigma=sigma,shift=sigma/beta,offset=log(psi/sigma)/k)


def check_cutoff():
    out=[]
    for p in DEEP:
        c=constants(p)
        d,tc,k,lo,sc=p.depth,c["t_cut"],c["kappa"],c["lo"],c["upper"]
        def f(t,s):
            return p.cap*(p.g-s**d)*s**(d-1)-p.lam*s
        def event(t,s):
            return s[0]-sc
        event.terminal=True
        for frac in (1.,.5,.10,.01,.001,.0001,.00001,.000001):
            t0=tc*(1-frac)
            st=seed(p,t0)
            q=quad(lambda x:1/f(0.,x),st,sc,epsabs=1e-8,epsrel=1.e-9,limit=180)[0]
            ode=solve_ivp(f,(0,q+10),[st],method="DOP853",rtol=1e-12,atol=1e-14,max_step=.50,
                          events=event)
            assert ode.success and ode.t_events[0].size
            td=ode.t_events[0][0]
            assert abs(td-q)<1.e-4
            asym=log(c["psi"]/(c["beta"]*(tc-t0)))/k
            out.append(dict(case=p.tag,fraction=frac,T0=t0,seed=st,cost=q*(p.cap-p.base),
                            time_integral=q,time_ode=td,time_asymptotic=asym,absdiff=abs(q-td)))
    return out


if __name__=="__main__":
    certs=[constants(p) for p in DEEP]
    for c in certs: print(c)
    rows=check_cutoff()
    csv_out("critical_constants.csv",certs)
    csv_out("critical_quadrature.csv",rows)
    print("Quadrature - ODE max abs",max(t["absdiff"] for t in rows))
