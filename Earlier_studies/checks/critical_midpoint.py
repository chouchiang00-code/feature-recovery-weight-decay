"""Fresh confirmation after exploratory slack test, target = 0.5.
New independent random streams. One full discrete recursion per history,
no skipped safe steps, no censoring assumptions. N includes log(2)/k extra
time after the maximum paid window. All ratios conditional on the given tasks.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from math import log,ceil,floor,sqrt
from critical_slack import DEEP, constants, wilson, save, U,CAP,DU,M,G,NOISE
import numpy as np
import argparse
SEED=20261218082
BATCH=2048

def simulate(job):
    ci,rep,d,eta=job
    c=constants(d)
    lam,sinit=DEEP[d]
    sigma,beta,k,psi=c["sigma"],c["beta"],c["kappa"],c["psi"]
    n0=floor((c["tc"]-sqrt(eta)*sigma/beta)/eta)
    K=floor(log(psi/(sigma*sqrt(eta)))/(eta*k))
    N=floor(log(2*psi/(sigma*sqrt(eta)))/(eta*k))
    H=ceil(5/eta); buffer=ceil(eta**(-.75))
    rng=np.random.default_rng(np.random.SeedSequence(SEED,spawn_key=(ci,rep)))
    s=np.full(BATCH,sinit)
    b=np.full(BATCH,-M)
    hit=np.full(BATCH,N+1,dtype=np.int64)
    hold=np.ones(BATCH,dtype=bool)
    g=1.-eta*lam
    pre_s=pre_b=None
    for j in range(-n0,N+H,64):
        rho=(min(64,N+H-j),BATCH)
        contexts=2.*(rng.random(rho)<.5)-1.
        coins=rng.random(rho)
        zeta=NOISE*rng.standard_normal(rho)
        for k0,x in enumerate(contexts):
            i=j+k0
            if i==0:
                pre_s=s.copy();pre_b=b.copy()
                hit[s**d>np.abs(b)]=0
            signal=0. if i<0 else G
            rate=U if i<0 or i>=K else np.where(i<hit+buffer,CAP,U)
            slope=s*s if d==3 else s*s*s
            val=b+s*slope*x
            risky=coins[k0]<np.where(val>0.,1.-rate,rate)
            update=eta*risky*(signal*x-M+zeta[k0]-val)
            s=g*s+update*x*slope
            b+=update
            if i>=0:
                w=s*s*s if d==3 else (s*s)*(s*s)
                good=w>np.abs(b)
                if i<N: hit[good&(hit>N)]=i+1
                if i>=N-1: hold&=good
    assert np.all(np.isfinite(s)) and np.all(np.isfinite(b))
    assert np.all((hit<=N)|(~hold))
    res=np.column_stack((pre_b,pre_s,hit,hold))
    return ci,rep,d,eta,n0,K,N,H,res

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--batches",type=int,default=8)
    args=ap.parse_args()
    cells=[(d,e) for e in (.000625,.0025,.01) for d in (3,4)]
    jobs=[(ci,r,d,e) for r in range(args.batches) for ci,(d,e) in enumerate(cells)]
    table={i:[] for i in range(len(cells))}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for ci,rep,d,e,n0,K,N,H,arr in pool.map(simulate,jobs):
            print(ci,rep,d,e,int(arr[:,3].sum()),flush=True)
            table[ci].append((rep,d,e,n0,K,N,H,arr))
    data=[]; summary=[]
    for ci,items in table.items():
        recs=[]
        for rep,d,e,n0,K,N,H,arr in sorted(items):
            recs.append(arr)
            for i,(b0,s0,first,ok) in enumerate(arr):
                data.append(dict(cell=ci,batch=rep,row=i,pre_b=b0,pre_s=s0,
                       first=int(first) if first<=N else -1,hold=int(ok)))
        arr=np.vstack(recs)
        n=len(arr)
        m=int(arr[:,3].sum())
        lo,hi=wilson(m,n)
        summary.append(dict(cell=ci,d=d,eta=e,n=n,pre=n0,K=K,deadline=N,follow=H,
                       cap_hit=int((arr[:,2]<=K).sum()),hit=int((arr[:,2]<=N).sum()),
                       hold=m,rate=m/n,low=lo,high=hi,limit=.5))
    save("midpoint_summary.csv",summary)
    save("midpoint_paths.csv",data)

if __name__=="__main__":
    main()
