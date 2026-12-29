"""Experiment 17. Entry and post-withdrawal retention near the commitment cutoff."""
from __future__ import annotations
from closed_loop_common import np, csv_out, log_protocol, binary_summary
from critical_scaling import constants, DEEP
from concurrent.futures import ProcessPoolExecutor
from scipy.special import ndtr
from math import sqrt, ceil, floor, log
import argparse
import time

SEED, N = 2026121717, 512
ETA, SHIFTS, OFFSETS = (.01,.0025,.000625), (-1,0,1,2), (2.,1.,.5,.25)


def blind_wait(p,eta,steps,b,s,signal,rate,rng):
    """Use a geometric wait until the next blind pull. Check every sign change."""
    n=len(s)
    clock=np.zeros(n,dtype=np.int64)
    first=np.full(n,-1,dtype=np.int64)
    live=np.arange(n)
    d=p.depth
    decay=1-eta*p.lam
    while live.size:
        gaps=rng.geometric(rate,live.size)
        left=steps-clock[live]
        risky=gaps<=left
        s[live]*=np.power(decay,np.minimum(gaps-1,left))
        li=live[risky]
        clock[li]+=gaps[risky]
        if not li.size:
            break
        x=np.where(rng.random(li.size)<.5,1.,-1.)
        y=s[li]
        e=p.m-b[li]+(signal-y**d)*x+p.sigma*rng.standard_normal(li.size)
        b[li]+=eta*e
        s[li]=y*decay+eta*(e*x)*y**(d-1)
        if np.any(s[li]<=0) or np.any(b[li]>=0):
            raise ArithmeticError("Safe-step reduction requires negative bias and positive factors")
        hit=b[li]+s[li]**d>0
        if not signal and hit.any():
            raise ArithmeticError("Unexpected crossing in pre-phase")
        first[li[hit]]=clock[li[hit]]
        live=li[(~hit)&(clock[li]<steps)]
    assert np.isfinite(s).all() and np.isfinite(b).all()
    return first


def follow_after_hit(p,eta,b,s,first,deadline,rng):
    """Roll forward from each entry state. Time here is since entry."""
    idx=np.flatnonzero((first>0)&(first<=deadline))
    hold=np.zeros(len(s),bool)
    if not idx.size:
        return hold
    m=len(idx)
    b,s=b[idx],s[idx]
    d=p.depth
    w=s**d
    remaining=deadline-first[idx]
    follow=ceil(5/eta)
    ends=remaining+follow
    cap_steps=np.minimum(ceil(eta**(-.75)),remaining)
    ok=np.ones(m,bool)
    maxlen=int(ends.max())
    for start in range(0,maxlen,256):
        shape=(min(256,maxlen-start),m)
        signs=np.where(rng.random(shape)<.5,1.,-1.)
        coins=rng.random(shape)
        noises=p.sigma*rng.standard_normal(shape)
        for j,x in enumerate(signs):
            k=start+j
            u=np.where(k<cap_steps,p.cap,p.base)
            pull=coins[j]<np.where(b+w*x>0,1.-u,u)
            e=eta*pull*(p.m-b+(p.g-w)*x+noises[j])
            b+=e
            s=(1-eta*p.lam)*s+e*x*s**(d-1)
            w=s**d
            ok &= (k+1<remaining)|(k+1>ends)|(w>np.abs(b))
    if not np.isfinite(w).all() or not np.isfinite(b).all():
        raise ArithmeticError("Nonfinite post-entry state")
    hold[idx]=ok
    return hold


def run(job):
    k,p,eta,z=job
    c=constants(p)
    pre,post,extra=map(np.random.default_rng,np.random.SeedSequence(SEED,spawn_key=(k,)).spawn(3))
    base=log(1/eta)/(2*c["kappa"])
    t0=c["t_cut"]-sqrt(eta)*z*c["shift"]
    n0=floor(t0/eta)
    cuts=[floor((base+c["offset"]-log(h)/c["kappa"])/eta) for h in OFFSETS]
    assert n0>0 and min(cuts)>0
    s=np.full(N,p.factors[0])
    b=np.full(N,p.m)
    blind_wait(p,eta,n0,b,s,0.,p.base,pre)
    initial=s.copy()
    first=blind_wait(p,eta,max(cuts),b,s,p.g,p.cap,post)
    hold=follow_after_hit(p,eta,b,s,first,cuts[1],extra)
    assert np.all(~hold|((first>0)&(first<=cuts[1])))
    head=dict(case=p.tag,eta=eta,z=z,n=N,pre_steps=n0,deadline=cuts[1],last_cut=cuts[-1])
    trial=[dict(**head,run=i+1,initial=initial[i],first=first[i],hold=int(hold[i])) for i in range(N)]
    summary=[dict(**head,h=h,cut=cut,limit=ndtr(z-h),
                  **binary_summary((first>0)&(first<=cut),"entry")) for h,cut in zip(OFFSETS,cuts)]
    retention=dict(**head,limit=ndtr(z-1),**binary_summary(hold,"hold"))
    print("cell",p.tag,eta,z,"entry/hold",summary[1]["entry_n"],retention["hold_n"],flush=True)
    return trial,summary,retention


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=6)
    args=ap.parse_args()
    start=time.monotonic()
    grid=[(p,eta,z) for eta in ETA[::-1] for z in SHIFTS[::-1] for p in DEEP]
    jobs=[(i,p,eta,z) for i,(p,eta,z) in enumerate(grid)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        result=list(ex.map(run,jobs))
    csv_out("critical_runs.csv",(q for t,_,_ in result for q in t))
    csv_out("critical_summary.csv",(q for _,s,_ in result for q in s))
    csv_out("critical_hold.csv",(h for _,_,h in result))
    log_protocol("critical_protocol.json",seed=SEED,n=N,steps=ETA,z=SHIFTS,h=OFFSETS,
                 phase="baseline G=0 then cap G=g; b0=m; positive equal factors",
                 deadline="floor((log(1/eta)/(2*kappa)+log(psi/(sigma*h))/kappa)/eta)",
                 after_entry="cap for at most ceil(eta^(-.75)) more steps before h=1 deadline",
                 follow="strict at the h=1 deadline and every one of ceil(5/eta) further updates",
                 censored=-1,grid=[(p.tag,e,z) for p,e,z in grid])
    print("Elapsed",time.monotonic()-start)


if __name__=="__main__":
    main()
