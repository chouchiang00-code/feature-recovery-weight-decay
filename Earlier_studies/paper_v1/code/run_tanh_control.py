"""Experiment 16. Original closed-loop control with equal tanh units."""
from __future__ import annotations
from closed_loop_common import np, csv_out, log_protocol, paired, binary_summary
from closed_loop_theory import CASES
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import ndtri
from concurrent.futures import ProcessPoolExecutor
from math import tanh, sinh, sqrt, ceil, floor
from functools import lru_cache
import argparse

p = CASES[0]
N, SEED, LEVELS, WIDTHS, STEPS = 768, 2026121716, (.1,.5,.9), (16,32), (.01,.001)
DELTA = p.cap-p.base


def init(r):
    a = .08/sqrt(r)
    return np.array([p.b0,p.w0/(r*tanh(a)),a])


def mean(r,x,u,active=False):
    b,v,a=x
    t=tanh(a)
    g1=p.g-r*v*t
    bias=p.m-b
    d=(.5-u) if active else 0.
    bar=.5 if active else u
    c=d*bias+bar*g1
    return np.array([bar*bias+d*g1,c*t-p.lam*v,c*v*(1-t*t)-p.lam*a])


def analytic(r,x):
    b,v,a=x
    t=tanh(a)
    s,u=1-t*t,p.cap
    w=r*v*t
    l,y=p.m-b,p.g-w
    z=v*s
    jac=np.array([[-u,0.,0.],[0.,-u*r*t*t-p.lam,u*(p.g-2*w)*s],
                  [0.,u*(p.g-2*w)*s,-u*r*z*z-2*u*y*z*t-p.lam]])
    matrix=np.array([[1.,0.],[0.,t],[0.,z]])
    d=l*l+y*y+p.sigma**2
    cov=matrix@(u*np.array([[d,2*l*y],[2*l*y,d]])-u*u*np.outer([l,y],[l,y]))@matrix.T
    return jac,cov


def check(r,x):
    # Enumerate innovations of the full width-r network, then extract one unit.
    J,V=analytic(r,x)
    b,v,a=x
    vv=np.full(r,v)
    aa=np.full(r,a)
    D=np.r_[0.,-p.lam*vv,-p.lam*aa]
    outcomes,weights=[D],[1-p.cap]
    for s in (-1.,1.):
        h=np.tanh(aa*s)
        for e in (-p.sigma,p.sigma):
            residual=p.m+p.g*s+e-b-vv@h
            outcomes.append(D+residual*np.r_[1.,h,s*vv*(1-h*h)])
            weights.append(p.cap/4)
    steps=np.array(outcomes)
    assert np.all(np.ptp(steps[:,1:1+r],axis=1)==0)
    assert np.all(np.ptp(steps[:,1+r:],axis=1)==0)
    q=steps[:,[0,1,r+1]]
    est=np.array(weights)@q
    np.testing.assert_allclose(est,mean(r,x,p.cap),atol=1e-11)
    np.testing.assert_allclose((q-est).T@np.diag(weights)@(q-est),V,atol=1e-11)
    numerical=np.column_stack([(mean(r,x+e,p.cap)-mean(r,x-e,p.cap))/(2e-6)
                               for e in 1e-6*np.eye(3)])
    np.testing.assert_allclose(numerical,J,atol=1e-8,rtol=0.)


@lru_cache(None)
def trajectory(r):
    def fn(t,y):
        J,V=analytic(r,y[:3])
        P=y[3:].reshape(3,3)
        return np.r_[mean(r,y[:3],p.cap),(J@P+P@J.T+V).ravel()]
    def contact(t,y):
        return y[0]+r*y[1]*tanh(y[2])
    contact.terminal=True
    flow=solve_ivp(fn,(0.,100.),np.r_[init(r),np.zeros(9)],events=contact,
                   method="DOP853",rtol=1e-11,atol=1e-13,max_step=.20,dense_output=True)
    assert flow.success
    ts=flow.t_events[0][0]
    x=flow.y[:3,-1]
    for t in (0.,.5*ts,ts):
        check(r,flow.sol(t)[:3])
    b,v,a=x
    t=tanh(a)
    n=np.array([1.,r*t,r*v*(1-t*t)])
    gam=n@mean(r,x,p.cap)
    sd=sqrt(n@flow.y[3:,-1].reshape(3,3)@n)/gam
    L=.50
    am=brentq(lambda z:r*z*tanh(z)-p.M,1e-10,2.)
    Rmax=sqrt(sinh(2*am)/(2*am))
    chi=p.lam-p.base*p.g*Rmax
    active=p.h*(p.g-p.M)*(1.-tanh(am)**2)-p.lam
    x0=init(r)
    assert (chi>0 and active>0 and 1.<x0[1]/x0[2]<Rmax and p.M<p.g/2
            and -b>=L and p.m+p.k*(p.g-L)<L and p.m+(1-2*p.cap)*p.g>=0 and gam>0)
    out=solve_ivp(lambda t,z:mean(r,z,p.base,True),(0.,1500.),x,method="DOP853",
                  rtol=1e-11,atol=1e-13,max_step=.25)
    assert out.success and min(r*out.y[1]*np.tanh(out.y[2])-np.abs(out.y[0]))>-1e-9
    return dict(width=r,initial_v=x0[1],initial_a=x0[2],amax=am,ratio=Rmax,slack=chi,
                withdrawal_slack=active,L=L,t_star=ts,contact_w=-b,speed=gam,Bstar=ts*DELTA,
                sd_time=sd,last_w=r*out.y[1,-1]*tanh(out.y[2,-1]),last_b=out.y[0,-1])


def run(job):
    k,r,eta,level=job
    cert=trajectory(r)
    ts,sd=cert["t_star"],cert["sd_time"]
    rng=np.random.default_rng(np.random.SeedSequence(SEED,spawn_key=(k,)))
    b,v,a=[np.full((2,N),z) for z in init(r)]
    T,H=ceil(1.5*ts/eta),ceil(5/eta)
    pulse=floor((ts+sqrt(eta)*sd*ndtri(level))/eta)
    assert 0<pulse<T
    rates=np.array([p.cap,p.base+DELTA*pulse/T])[:,None]
    first=np.full((2,N),-1)
    hold=np.ones_like(first,bool)
    t=np.tanh(a)
    w=r*v*t
    for start in range(0,T+H,256):
        size=(min(T+H-start,256),N)
        contexts=np.where(rng.random(size)<.5,-1.,1.)
        coins=rng.random(size)
        noise=p.sigma*rng.standard_normal(size)
        for j,x in enumerate(contexts):
            i=start+j
            if i==pulse:
                rates[0]=p.base
            if i==T:
                rates[1]=p.base
            take=coins[j]<np.where(b+w*x>0,1-rates,rates)
            update=eta*take*(p.m-b+(p.g-w)*x+noise[j])
            b+=update
            a=(1-eta*p.lam)*a+update*x*v*(1-t*t)
            v=(1-eta*p.lam)*v+update*x*t
            t=np.tanh(a)
            w=r*v*t
            good=w>np.abs(b)
            first[(first<0)&good]=i+1
            if i+1>=T:
                hold &= good
    assert np.isfinite(b).all() and np.isfinite(w).all()
    head=dict(case=f"tanh{r}",eta=eta,n=N,p=level,window=T,follow=H,pulse=pulse,
              t_star=ts,sd_time=sd,Bstar=ts*DELTA,B=eta*pulse*DELTA)
    rows,raw=[],[]
    hit=(first>0)&(first<=T)
    early=(first>0)&(first<=pulse)
    for i,arm in enumerate(("early","uniform")):
        rows.append(dict(**head,arm=arm,**binary_summary(early[i],"by_pulse"),
                         **binary_summary(hit[i],"by_window"),**binary_summary(hold[i],"hold"),
                         **binary_summary(good[i],"final")))
        raw.extend([dict(**head,arm=arm,pair=j+1,first_correct=first[i,j],
                         hold=int(hold[i,j]),final=int(good[i,j])) for j in range(N)])
    comp=dict(**head,**paired(hold[0],hold[1],"delta_hold"),
              **paired(hit[0],hit[1],"delta_by_window"))
    return rows,raw,comp


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=6)
    args=ap.parse_args()
    certs=[trajectory(w) for w in WIDTHS]
    csv_out("tanh_certificates.csv",certs)
    tasks=[(2*i+j,r,eta,y) for i,r in enumerate(WIDTHS)
           for j,eta in enumerate(STEPS) for y in LEVELS]
    log_protocol("tanh_protocol.json",tasks=tasks,seed=SEED,params=vars(p),n=N,
                 initial="norm of input weights .08, equal units, slope .0064",
                 T="ceil(1.5*t_star/eta)",follow="ceil(5/eta)")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result=list(pool.map(run,tasks))
    csv_out("tanh_summary.csv",(q for rows,_,_ in result for q in rows))
    csv_out("tanh_runs.csv",(q for _,rows,_ in result for q in rows))
    csv_out("tanh_paired.csv",[r[2] for r in result])
    for a,_,_ in result:
        print(a[0]["case"],a[0]["eta"],a[0]["p"],a[0]["hold_n"],a[1]["hold_n"])


if __name__=="__main__":
    main()
