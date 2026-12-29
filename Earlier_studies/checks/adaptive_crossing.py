"""Transverse-budget audit independent of the authors' implementation.
Calculates covariance by endpoint influence weights, then directly updates
each paired SGD path. There is no fitted timing or model selection.
"""
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
from pathlib import Path
import csv,math
from concurrent.futures import ProcessPoolExecutor
from math import exp,sqrt,ceil,floor
import numpy as np
from scipy.special import ndtri
from scipy.integrate import solve_ivp,quad
from scipy.optimize import brentq
OUT=Path(__file__).resolve().parent
SEED=20261218079
m,g,b0,sigma,u,c=-.65,1.5,-.25,.5,.00625,.1
CASES={
    "d2":(2,.010,.08),
    "moving":(2,.010,sqrt(.09821267324461708)),
    "d3":(3,.0085,.12),
    "d4":(4,.0075,.30)}
ARMS=["fixed","spread","pause_if_ahead","stop_on_entry"]

def calculations(name):
    d,lam,s0=CASES[name]
    def f(s,rate=c): return rate*(g-s**d)*s**(d-1)-lam*s
    def bias(t): return m+(b0-m)*exp(-c*t)
    def target(t,s): return bias(t)+s[0]**d
    target.terminal=True
    target.direction=1.
    sol=solve_ivp(lambda t,s:f(s),[0,200],[s0],method="DOP853",rtol=1.e-12,
             atol=1.e-14,dense_output=True,events=target,max_step=.15)
    assert sol.success
    T=sol.t_events[0][0];amp=lambda t:sol.sol(t)[0]
    s1=amp(T); nb=1.; ns=d*s1**(d-1)
    gamma=c*(m-bias(T))+ns*f(s1)
    def weights(t):
        return exp(-c*(T-t)),ns*f(s1)/f(amp(t))
    def variance(t,i):
        s=amp(t); x=m-bias(t); y=g-s**d
        B,S=weights(t)
        vs=c*s**(2*d-2)*(x*x+sigma**2+(1.-c)*y*y)
        vb=c*(y*y+sigma**2+(1.-c)*x*x)
        cov=c*(2.-c)*x*y*s**(d-1)
        return (B*B*vb,S*S*vs,2*B*S*cov)[i]
    vb,vs,cross=[quad(lambda t:variance(t,i),0.,T,epsabs=1.e-11,epsrel=1.e-10)[0] for i in range(3)]
    sd=sqrt(vb+vs+cross)/gamma
    B,S=weights(T/2)
    penalty=-(B*u*(m-bias(T/2))+S*f(amp(T/2),u))
    assert penalty>0
    rho=min(2*T,.75*gamma*sd/penalty)
    assert gamma>0 and abs(bias(T)+s1**d)<1.e-9
    return dict(name=name,d=d,lam=lam,s0=s0,contact=T,W=s1**d,gamma=gamma,
                vb=vb,vs=vs,cross=cross,sd=sd,sd_no_cross=sqrt(vb+vs)/gamma,
                delay_scale=rho,delay_penalty=penalty),lambda t:bias(t)+amp(t)**d

def run(job):
    index,name,eta,target,n=job
    calc,q=calculations(name)
    d,lam,s0=CASES[name]
    t=calc["contact"];sd=calc["sd"]
    N=ceil(1.5*t/eta);R=ceil(5/eta)
    mid=floor(.5*t/eta);ref=q(mid*eta)
    K=floor((t+sqrt(eta)*sd*ndtri(target))/eta)
    gap=floor(calc["delay_scale"]/sqrt(eta))
    assert mid<K and gap+K<=N
    rng=np.random.default_rng(np.random.SeedSequence(SEED,spawn_key=(index,)))
    b=np.full((len(ARMS),n),b0);s=np.full_like(b,s0);w=s**d
    first=np.full(b.shape,N+1,int)
    good=np.ones_like(b,dtype=bool)
    rate=np.full_like(b,c)
    charge=np.zeros_like(b)
    wait=np.zeros(n,int)
    for start in range(0,N+R,64):
        size=(min(64,N+R-start),n)
        sc=2.*(rng.random(size)<.5)-1.
        actions=rng.random(size)
        noise=sigma*rng.standard_normal(size)
        for j,x in enumerate(sc):
            i=start+j
            if i==mid:
                wait=gap*((b[2]+w[2])>=ref)
            if i<N:
                rate[0]=c if i<K else u
                rate[1]=u+(c-u)*K/N
                rate[2]=np.where(((i<mid)|(i>=mid+wait))&(i<K+wait),c,u)
                rate[3]=np.where((i<K)&(i<first[3]),c,u)
                charge+=rate-u
            elif i==N:
                rate.fill(u)
            pull=actions[j]<np.where(b+w*x>0,1-rate,rate)
            dv=eta*pull*(m-b+(g-w)*x+noise[j])
            b+=dv
            grad=s if d==2 else s*s if d==3 else s*s*s
            s=(1-eta*lam)*s+dv*x*grad
            w=s*s if d==2 else s*s*s if d==3 else (s*s)*(s*s)
            entered=w>abs(b)
            if i<N: first[(first>N)&entered]=i+1
            if i+1>=N: good&=entered
    assert np.isfinite(w).all() and np.all(good<=(first<=N))
    assert np.max(abs(charge[:3]-(c-u)*K))<1.e-6 and np.all(charge[3]<=(c-u)*K+1e-6)
    stats=[]
    for j,arm in enumerate(ARMS):
        dif=good[j].astype(float)-good[0].astype(float)
        stats.append(dict(case=name,eta=eta,p=target,n=n,window=N,steps=K,follow=R,arm=arm,
                          charge_limit=eta*(c-u)*K,charge_mean=eta*charge[j].mean(),
                          hit=int((first[j]<=N).sum()),held=int(good[j].sum()),probability=good[j].mean(),
                          difference=dif.mean(),paired_se=dif.std(ddof=1)/sqrt(n),
                          pause_steps=gap if j==2 else 0,paused=int((wait>0).sum()) if j==2 else 0))
    trials=[]
    for i in range(n):
        rec=dict(case=name,eta=eta,p=target,pair=i+1,wait_steps=wait[i])
        for j,arm in enumerate(ARMS):
            rec[arm+"_first"]=int(first[j,i]) if first[j,i]<=N else -1
            rec[arm+"_hold"]=int(good[j,i])
        trials.append(rec)
    print(name,eta,target,[r["held"] for r in stats],flush=True)
    return stats,trials
def save(name,rows):
    with (OUT/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
if __name__=="__main__":
    n=4096
    save("transverse_scales.csv",[calculations(case)[0] for case in CASES])
    jobs=[(name,eta,p,n) for eta in (.001,.01) for name in ("d3","d4","d2","moving") for p in (.50,.90)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        res=list(pool.map(run,[(i,*task) for i,task in enumerate(jobs)]))
    save("transverse_summary.csv",[r for rows,_ in res for r in rows])
    save("transverse_pairs.csv",[r for _,pairs in res for r in pairs])
