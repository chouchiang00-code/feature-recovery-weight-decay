"""Experiments 11 and 14. No fitting of the asymptotic variance to passage data."""
from __future__ import annotations
from closed_loop_common import np, binary_summary, csv_out, log_protocol, paired
from closed_loop_theory import CASES, Product, max_switch, blind_rhs, time_window
from scipy.integrate import solve_ivp
from scipy.special import ndtri
import scipy
from math import ceil, floor, sqrt, prod
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
import argparse
import time

SEED11, SEED14 = 2026121711, 2026121714
ETA11 = (.02,.005,.001,.00025,.0000625)
ETA14 = (.01,.001,.0001)
N11, N14 = 1024, 768
LEVELS = (.1,.5,.9)


def jac_cov(p,state):
    """Jacobian and covariance per unscaled update up to policy activation."""
    bias, z = state[0], state[1:]
    n = p.depth+1
    w = np.prod(z)
    a = w/z
    jac = np.zeros((n,n))
    hess = np.outer(a,a)/w
    np.fill_diagonal(hess,0.)
    l, r, u = p.m-bias, p.g-w, p.cap
    jac[0,0] = -u
    jac[1:,1:] = u*(r*hess-np.outer(a,a)) - p.lam*np.eye(p.depth)
    basis = np.zeros((n,2))
    basis[0,0], basis[1:,1] = 1.,a
    d = l*l+r*r+p.sigma**2
    second = u*np.array([[d, 2*l*r],[2*l*r,d]])
    raw = u*np.array([l,r])
    cov = basis @ (second-np.outer(raw,raw)) @ basis.T
    return jac, cov


def independent_check(p, state):
    # Central differences for drift. For covariance replace N(0,sigma²) by
    # Rademacher noise of the same variance; an affine update has the same moments.
    fun = blind_rhs(p,p.cap)
    h = 1e-6
    J, cov = jac_cov(p,state)
    numerical = np.column_stack([(fun(0,state+h*v)-fun(0,state-h*v))/(2*h)
                                 for v in np.eye(len(state))])
    np.testing.assert_allclose(J,numerical,atol=1e-8)
    b, z = state[0],state[1:]
    w = prod(z)
    drift = fun(0,state)
    reg = np.r_[0.,-p.lam*z]
    m2 = (1-p.cap)*np.outer(reg-drift,reg-drift)
    for x in (-1.,1.):
        for err in (p.sigma,-p.sigma):
            diff = (p.m-b+(p.g-w)*x+err)*np.r_[1.,x*w/z]+reg-drift
            m2 += .25*p.cap*np.outer(diff,diff)
    np.testing.assert_allclose(m2,cov,atol=1e-10)


@lru_cache(maxsize=None)
def passage_prediction(p: Product):
    sol = max_switch(p)
    t_star = float(sol.t_events[0][0])
    n = p.depth+1
    def deriv(t, flat):
        J,C = jac_cov(p, sol.sol(t))
        P = flat.reshape(n,n)
        return (J@P+P@J.T+C).ravel()
    flow = solve_ivp(deriv,(0,t_star),np.zeros(n*n),method="DOP853",
                     rtol=2e-11,atol=2e-13,max_step=.35)
    assert flow.success
    V = flow.y[:,-1].reshape(n,n)
    X = sol.sol(t_star)
    for t in [0.,.5*t_star,t_star]:
        independent_check(p,sol.sol(t))
    grad = np.r_[1.,prod(X[1:])/X[1:]]
    speed = float(grad @ blind_rhs(p,p.cap)(t_star,X))
    var_q = float(grad @ V @ grad)
    assert var_q>0 and speed>0 and np.linalg.eigvalsh(V).min()>=-1e-9
    return t_star, sqrt(var_q)/speed


def exact_waiting(p, eta, N, n, rng):
    """Exact in law through the first switch. Skip only blind safe actions.

    While b + s² <= 0, a safe action cannot make that sign positive. Thus
    the next risky pull has a geometric waiting time, and we can apply the
    skipped shrinkage algebraically. Negative factors stay on the diagonal.
    """
    b, s = np.full(n,p.b0),np.full(n,p.factors[0])
    first = np.full(n,-1,dtype=np.int64)
    other_sign = np.zeros(n,dtype=bool)
    steps = np.zeros(n,dtype=np.int64)
    alive = np.ones(n,dtype=bool)
    while alive.any():
        wait = rng.geometric(p.cap,n)
        steps += wait
        alive &= steps <= N
        x = np.where(rng.random(n)<.5,1.,-1.)
        eps = p.sigma*rng.standard_normal(n)
        s *= np.power(1-eta*p.lam,wait-1)
        e = p.m-b+(p.g-s*s)*x+eps
        b += eta*e
        s *= 1+eta*(x*e-p.lam)
        activated = alive & (b+s*s>0.)
        first[activated] = steps[activated]
        other_sign[activated] = (b-s*s)[activated]<0
        alive[activated] = False
        # Inactive copies no longer enter any statistic.
        b[~alive],s[~alive] = p.b0,p.factors[0]
    return first,other_sign


def experiment11(job):
    k, p, eta = job
    n = N11
    rng = np.random.default_rng(np.random.SeedSequence(SEED11,spawn_key=(k,)))
    t_star, sd = passage_prediction(p)
    N = ceil(2*t_star/eta)
    bracket = time_window(p,eta,N)
    first, good_sign = exact_waiting(p,eta,N,n,rng)
    seen = first>0
    cutoffs = [floor((t_star+sqrt(eta)*sd*ndtri(a))/eta) for a in LEVELS]
    assert max(cutoffs)<=N and min(cutoffs)>0
    def emp(q):
        idx = ceil(n*q)-1
        arr = np.sort(first[seen])
        return float(eta*arr[idx]) if idx<len(arr) else ""
    within = (~seen) | (first>=bracket["first_possible_step"])
    if bracket["guaranteed_step"]!="":
        within &= seen & (first<=bracket["guaranteed_step"])
    head = {"bias":p.b0,"eta":eta,"n":n,"horizon":N}
    entry = {**head,"t_star":t_star,"sd_time":sd,**bracket,
             "n_in_bracket":int(within.sum()) if bracket["valid"] else "",
             "seen":int(seen.sum()), "strict_at_first":int(good_sign.sum()),
             "q10":emp(.1),"q50":emp(.5),"q90":emp(.9),
             "pred_q10":t_star+sd*sqrt(eta)*ndtri(.1),
             "pred_q90":t_star+sd*sqrt(eta)*ndtri(.9)}
    for a,cut in zip(LEVELS,cutoffs):
        entry.update(binary_summary(seen & (first<=cut),"at"+str(round(100*a))))
    runs = [{**head,"run":i+1,"first":first[i],"strict":int(good_sign[i])} for i in range(n)]
    print("passage",p.b0,eta,"median, q90, pred_q90",entry["q50"],entry["q90"],entry["pred_q90"],flush=True)
    return entry,runs


def gradient(z):
    if len(z)==2:
        return z[::-1]
    if len(z)==3:
        a,b,c=z
        return np.array([b*c, a*c, a*b])
    a,b,c,d=z
    return np.array([b*c*d,a*c*d,a*b*d,a*b*c])


def experiment14(job):
    k, p, eta, level = job
    n = N14
    # Same exogenous draws across the candidate rates and target probabilities.
    rng = np.random.default_rng(np.random.SeedSequence(SEED14,spawn_key=(k,)))
    t_star, sd = passage_prediction(p)
    T = ceil(1.5*t_star/eta)
    H = ceil(5/eta)
    dur = floor((t_star+sqrt(eta)*sd*ndtri(level))/eta)
    assert 0<dur<T
    b = np.full((2,n),p.b0)
    z = np.broadcast_to(np.array(p.factors)[:,None,None], (p.depth,2,n)).copy()
    w = np.prod(z,axis=0)
    first = np.full((2,n),-1)
    u = np.array([p.cap, p.base+(p.cap-p.base)*dur/T])[:,None]
    hold = np.ones_like(b,bool)
    for start in range(0,T+H,256):
        shape=(min(T+H-start,256),n)
        contexts=np.where(rng.random(shape)<.5,1.,-1.)
        coins=rng.random(shape)
        noises=p.sigma*rng.standard_normal(shape)
        for j in range(shape[0]):
            t = start+j
            if t==dur:
                u[0] = p.base
            if t==T:
                u[1] = p.base
            x = contexts[j]
            take = coins[j] < np.where(b+w*x>0,1-u,u)
            e = np.where(take, p.m-b+(p.g-w)*x+noises[j], 0.)
            b += eta*e
            z = (1-eta*p.lam)*z + (eta*e*x)*gradient(z)
            w = np.prod(z,axis=0)
            good = (b+w>0)&(b-w<0)
            first[(first<0)&good] = t+1
            if t+1>=T:
                hold &= good
    assert np.isfinite(z).all() and np.isfinite(b).all()
    rows,runs = [],[]
    by_dur = (first>0)&(first<=dur)
    by_T = (first>0)&(first<=T)
    head = dict(case=p.tag,eta=eta,n=n,p=level,window=T,follow=H,pulse=dur,
                t_star=t_star,sd_time=sd,Bstar=(p.cap-p.base)*t_star,
                B=eta*(p.cap-p.base)*dur)
    for i,arm in enumerate(("early","uniform")):
        rows.append({**head,"arm":arm,**binary_summary(by_dur[i],"by_pulse"),
                     **binary_summary(by_T[i],"by_window"),**binary_summary(hold[i],"hold"),
                     **binary_summary(good[i],"final")})
        runs.extend([{**head,"arm":arm,"pair":j+1,"first_correct":first[i,j],
                      "hold":int(hold[i,j]),"final":int(good[i,j])} for j in range(n)])
    comp = {**head,**paired(hold[0],hold[1],"delta_hold"),
            **paired(by_T[0],by_T[1],"delta_by_window")}
    print("hold",p.tag,eta,level,"by pulse/early hold/uniform hold",
          rows[0]["by_pulse"],rows[0]["hold"],rows[1]["hold"],flush=True)
    return rows,runs,comp


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--exp",choices=("11","14","both"),default="both")
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.exp in ("11","both"):
            jobs = [(5*i+j,replace(CASES[0],b0=b),e) for i,b in enumerate((-.25,-.65))
                    for j,e in enumerate(ETA11)]
            res = list(pool.map(experiment11,jobs))
            csv_out("passage_summary.csv",[r[0] for r in res])
            csv_out("passage_runs.csv",(q for r in res for q in r[1]))
            log_protocol("passage_protocol.json",seed=SEED11,n=N11,steps=ETA11,scipy=scipy.__version__,
                         target_p=LEVELS,init=vars(CASES[0]),bias=[-.25,-.65],
                         horizon="ceil(2*t_star/eta)",time="eta times first positive Q(+)",
                         bound_delta=.05, event="Every post-update. Censoring code -1.")
        if args.exp in ("14","both"):
            specs=[(CASES[0],e) for e in ETA14]+[(p,.001) for p in CASES[1:4]]
            jobs = [(i,p,e,level) for i,(p,e) in enumerate(specs) for level in LEVELS]
            res = list(pool.map(experiment14,jobs))
            csv_out("frontier_summary.csv",(q for r in res for q in r[0]))
            csv_out("frontier_runs.csv",(q for r in res for q in r[1]))
            csv_out("frontier_paired.csv",[r[2] for r in res])
            log_protocol("frontier_protocol.json",seed=SEED14,n=N14,scipy=scipy.__version__,
                         target_p=LEVELS,settings=[dict(eta=e,**vars(p)) for p,e in specs],
                         duration="floor((t_star+sqrt(eta)*sd_time*ndtri(p))/eta)",
                         window="ceil(1.5*t_star/eta)",tail="ceil(5/eta)",
                         hold="strictly correct at the window end and every following update",
                         paired="same random stream for levels and schedules within a setting")
    print("Elapsed",time.monotonic()-start)


if __name__=="__main__":
    main()
