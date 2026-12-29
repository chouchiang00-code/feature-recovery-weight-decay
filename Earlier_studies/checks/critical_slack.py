"""Independent referee check of Theorem 8 with a nonbinding time deadline.
No paper code imports or stored analytic constants. All steps are simulated.
Python>=3.10, numpy, scipy. Run python -B critical_slack.py --workers 4.
Default 2048 histories per cell. Post-change rates use past data only.
"""
from pathlib import Path
import os, argparse, csv, math
from concurrent.futures import ProcessPoolExecutor
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.optimize import brentq
from scipy.integrate import quad
from numpy.polynomial import Polynomial
from statistics import NormalDist
from math import ceil, floor, sqrt, exp, log
OUT=Path(__file__).resolve().parent
SEED=20261218081
U=0.00625
CAP=0.1
DU=CAP-U
M=0.65
G=1.5
NOISE=0.5
ARMS=["release","fixed","spread","state_delay","higher_budget"]
DEEP={3:(.0085,.12),4:(.0075,.30)}

def constants(d):
    lam,si=DEEP[d]
    sb=M**(1/d)
    s=Polynomial([0.,1.])
    f=CAP*s**(d-1)*(G-s**d)-lam*s
    a=brentq(lambda t: CAP*(G-t**d)*t**(d-2)-lam,0.,sb,
             xtol=1e-15,rtol=1e-15)
    def pre(t): return -lam*t-U*t**(2*d-1)
    tc=quad(lambda t:-1/pre(t),a,si,epsabs=2e-13,epsrel=2e-13)[0]
    k=f.deriv()(a)
    beta=-pre(a)
    v=lambda g,u,t: u*t**(2*d-2)*(NOISE**2+(1-u)*(g-t**d)**2)
    # Integrate the fundamental solution f0(a)/f0(s) in the amplitude variable.
    p0=beta**2*quad(lambda t:v(0,U,t)/(-pre(t))**3,a,si,epsrel=2e-13,epsabs=2e-13)[0]
    post=v(G,CAP,a)/(2*k)
    sigma=sqrt(p0+post)
    # Remove both cancellations in kappa/f-1/(s-a) by polynomial division.
    A,rem=divmod(f,s-a)
    B,rem2=divmod(Polynomial([k])-A,s-a)
    assert np.max(abs(rem.coef))<1e-12 and np.max(abs(rem2.coef))<1e-12
    psi=(sb-a)*exp(quad(lambda t:B(t)/A(t),a,sb,epsabs=2e-13,epsrel=2e-13)[0])
    return dict(d=d,lam=lam,sinit=si,root=a,tc=tc,kappa=k,beta=beta,
                prevar=p0,postvar=post,sigma=sigma,psi=psi)

def wilson(m,n):
    z=NormalDist().inv_cdf(.975)
    pp=m/n
    t=1+z*z/n
    c=(pp+z*z/(2*n))/t
    r=z*sqrt(pp*(1-pp)/n+z*z/(4*n*n))/t
    return max(0,c-r),min(1,c+r)

def save(name,records):
    with (OUT/name).open('w',newline='',encoding='utf-8') as fp:
        w=csv.DictWriter(fp,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def samples(nsteps,n,rng):
    for start in range(0,nsteps,96):
        size=(min(nsteps-start,96),n)
        x=np.where(rng.random(size)<.5,1.,-1.)
        rnd=rng.random(size)
        r=NOISE*rng.standard_normal(size)-M
        for i in range(len(x)):
            yield start+i,x[i],rnd[i],r[i]

def do(job):
    index,d,eta,z,target,n=job
    c=constants(d)
    k,beta,sigma=c["kappa"],c["beta"],c["sigma"]
    lam,sinit=DEEP[d]
    hs=z-ndtri(target) # omega at the last paid step
    hl=hs/2          # observation continues log(2)/kappa time units longer
    ofst=lambda h:log(c["psi"]/(sigma*h))/k
    budget=lambda h:.5*log(1/eta)/k+ofst(h)
    K=floor(budget(hs)/eta)
    N=floor(budget(hl)/eta)
    R=ceil(5/eta)
    pre=floor((c["tc"]-sqrt(eta)*z*sigma/beta)/eta)
    buf=ceil(eta**(-.75))
    g=1-eta*lam
    s=np.full(n,sinit); b=np.full(n,-M)
    pr,po=map(np.random.default_rng,np.random.SeedSequence(SEED,spawn_key=(index,)).spawn(2))
    for j,x,u,r in samples(pre,n,pr):
        w=s**d
        pull=u<np.where(b+x*w>0,1-U,U)
        de=eta*pull*(r-b-x*w)
        s=g*s+de*x*s**(d-1)
        b+=de
    s0=s.copy(); b0=b.copy()
    nu=2*d-2
    mean0=((sinit**(-nu)+U/lam)*exp(nu*lam*pre*eta)-U/lam)**(-1/nu)
    delay=(s>mean0)*floor(sigma/(beta*sqrt(eta)))
    assert delay.max()+K<=N and K>0 and pre>0
    b=np.tile(b,(len(ARMS),1)); s=np.tile(s,(len(ARMS),1))
    good=s**d>np.abs(b)
    first=np.where(good,0,N+R+10)
    keep=np.ones_like(good)
    cnt=np.zeros_like(b)
    rates=np.full_like(b,U)
    w=s**d
    for j,x,u,r in samples(N+R,n,po):
        if j<N:
            rates[0]=np.where((j<K)&(j<first[0]+buf),CAP,U)
            rates[1]=CAP if j<K else U
            rates[2]=U+(K/N)*DU
            rates[3]=np.where((j>=delay)&(j<K+delay),CAP,U)
            rates[4]=np.where(j<first[4]+buf,CAP,U)
            cnt+=rates-U
        elif j==N: rates.fill(U)
        pull=u<np.where(b+x*w>0,1-rates,rates)
        de=eta*pull*(r-b+x*(G-w))
        b+=de
        s=g*s+de*x*(s*s if d==3 else s*s*s)
        w=s*s*s if d==3 else (s*s)*(s*s)
        good=w>np.abs(b)
        if j+1<=N:
            first[(first>N)&good]=j+1
        if j+1>=N: keep&=good
    assert np.isfinite(s).all() and np.isfinite(b).all()
    assert np.all(keep<=(first<=N))
    assert np.all(cnt[:4]<=K*DU+1e-6) and np.all(cnt[4]<=N*DU+1e-6)
    # State-based delay with the same paid steps as the fixed pulse.
    # Its limiting probability comes from inserting the initial signed offset
    # and the missing growth during the delay into the normal convolution.
    r0=sqrt(c["prevar"])/sigma
    def kernel(v):
        return (exp(-v*v/2)/sqrt(2*math.pi)*
                ndtr((z-hs+r0*v-float(v>0))/sqrt(1-r0*r0)))
    adaptive=quad(kernel,-np.inf,0)[0]+quad(kernel,0,np.inf)[0]
    rows=[]
    for i,arm in enumerate(ARMS):
        h=first[i]<=N
        cnt_hold=int(keep[i].sum())
        diff=keep[i].astype(float)-keep[0].astype(float)
        lo,hi=wilson(cnt_hold,n)
        rows.append(dict(cell=index,d=d,eta=eta,z=z,target=target,arm=arm,n=n,
                         K=K,deadline=N,R=R,pre=pre,omega_x=hs,omega_l=hl,
                         max_charge=eta*(N if i==4 else K)*DU,
                         realized_mean_charge=eta*cnt[i].mean(),
                         entry=int(h.sum()),hold=cnt_hold,rate=cnt_hold/n,
                         low=lo,high=hi,diff_vs_release=diff.mean(),
                         paired_se=diff.std(ddof=1)/sqrt(n),
                         optimal_limit=ndtr(z-hl) if i==4 else target,
                         delay_formula=adaptive if i==3 else "",
                         delayed_n=(delay>0).sum() if i==3 else ""))
    # initial & final parameters not needed to reproduce draws from the seed
    raw=[]
    for idx in range(n):
        a=dict(cell=index,pair=idx+1,pre_s=s0[idx],pre_b=b0[idx],delay=delay[idx])
        for j,arm in enumerate(ARMS):
            a[arm+"_first"]=int(first[j,idx]) if first[j,idx]<=N else -1
            a[arm+"_hold"]=int(keep[j,idx])
            a[arm+"_charge"]=eta*cnt[j,idx]
        raw.append(a)
    print("cell",index,d,eta,z,target,"retained",[q["hold"] for q in rows],flush=True)
    return rows,raw

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--n",type=int,default=2048)
    ap.add_argument("--workers",type=int,default=4)
    args=ap.parse_args()
    save("slack_constants.csv",[constants(d) for d in [3,4]])
    tasks=[(d,eta,z,p,args.n) for eta in (.0025,.01) for d in (3,4) for z,p in [(1,.50),(2,.90)]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        res=list(pool.map(do,[(i,*v) for i,v in enumerate(tasks)]))
    save("slack_summary.csv",[r for rows,_ in res for r in rows])
    save("slack_paths.csv",[r for _,raw in res for r in raw])

if __name__=="__main__":
    main()
