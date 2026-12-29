"""E3--E5: finite horizons, shrinkage clocks and depth, balanced factors."""
from common import *
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
import time, math, sys

STAT='first_q first_entry active_deadline retained active_final fraction pulls conditional_reward realized_reward shrink_integral s_at_deadline b_at_deadline s_end b_end cost'.split()
CLOCKS=('round','on_pull','round_scaled','on_pull_scaled')
SIZE3=128
SIZE4=1024
SIZE5=512
DECAYS=np.arange(8,33)/2000.
STARTS=np.arange(4,35)/200.
RATIOS=np.array([.85,.90,.94,.96,.98,.99,1.,1.01,1.02,1.04,1.06,1.10,1.15])
def flow_threshold(d,lam,T=120.):
    # Integrate y=log(s) backward. Target s_b^d=-m.
    def rate(s):
        return HI*s**(d-2)*(G-s**d)-lam
    sb=(-M)**(1/d)
    root=0. if d==2 else brentq(rate,0.,sb,xtol=1.e-15)
    sol=solve_ivp(lambda t,y: [-rate(math.exp(y[0]))],(0,T),[math.log(sb)],method='DOP853',rtol=5e-13,atol=1e-14,max_step=.25)
    assert sol.success
    st=math.exp(sol.y[0,-1])
    # Independent separation-of-variables check in log scale.
    check=quad(lambda z:1./rate(math.exp(z)),math.log(st),math.log(sb),epsabs=1e-9,epsrel=1e-11,limit=400)[0]
    assert abs(check-T)<.000003 and st>root
    return root,st,check

@nb.njit(cache=True)
def path(seed,d,init,lam,N,pulse,clock):
    # Re-seeding reconstructs identical independent x, U, normal potential noise for each arm.
    np.random.seed(seed)
    b=M
    s=init
    fq=first=-1
    active=0
    pulls=0
    y=0.
    actual=0.
    penalty=0.
    for n in range(N+FOLLOW):
        x=1. if np.random.random()<.5 else -1.
        coin=np.random.random()
        z=np.random.standard_normal()
        u=HI if n<pulse else LO
        der=ipow(s,d-1)
        w=der*s
        q=b+x*w
        take=coin<(1.-u if q>0. else u)
        meanp=u+(.5-u)*(int(b+w>0.)+int(b-w>0.))
        if clock==0:
            rate=lam
        elif clock==1:
            rate=lam if take else 0.
        elif clock==2:
            rate=lam*meanp
        else:
            rate=lam/meanp if take else 0.
        penalty+=ETA*rate
        s*=1.-ETA*rate
        if take:
            pulls+=1
            mu=M+G*x
            y+=mu
            actual+=mu+SIG*z
            error=mu+SIG*z-q
            b+=ETA*error
            s+=ETA*error*x*der
        w=ipow(s,d)
        good=b+w>0. and b-w<0.
        if n+1<=N:
            if b+w>0. and fq<0:
                fq=n+1
            if good and first<0:
                first=n+1
        if n+1==N:
            qd=(1.0 if good else 0.0)
            sd=s
            bd=b
        if n+1>=N:
            active+=int(good)
    return np.array([float(fq),float(first),qd,(1.0 if active==FOLLOW+1 else 0.0),(1.0 if good else 0.0),active/(FOLLOW+1),float(pulls),y,actual,penalty,sd,bd,s,b,ETA*GAP*pulse])

@nb.njit(cache=True,parallel=True)
def grid3(starts,lams,base,R):
    n=R*len(starts)*len(lams)
    out=np.empty((n,15))
    for i in nb.prange(n):
        out[i]=path(base+i,3,starts[(i//R)%len(starts)],lams[i//(R*len(starts))],12000,12000,0)
    return out

def e3():
    master=2030000000
    out=grid3(STARTS,DECAYS,master,SIZE3)
    assert np.isfinite(out).all()
    df=pd.DataFrame(out,columns=STAT)
    df.insert(0,'seed',master+np.arange(len(df)))
    df.insert(0,'s0',np.tile(np.repeat(STARTS,SIZE3),len(DECAYS)))
    df.insert(0,'lam',np.repeat(DECAYS,SIZE3*len(STARTS)))
    table(df,RAW/'E3_grid.csv.gz')
    th=table([[l,*flow_threshold(3,l)] for l in DECAYS],RAW/'E3_thresholds.csv',['lam','s_infinite','s_T','check_time'])
    print('E3',len(df),'paths. Boundary at .0085:',th.iloc[9].to_list(),flush=True)

@nb.njit(cache=True,parallel=True)
def experiment4(base,R):
    out=np.empty((2*R*4,15))
    for i in nb.prange(2*R*4):
        d=2+i//(4*R)
        s,lam=(.08,.01) if d==2 else (.12,.0085)
        out[i]=path(base+i//4,d,s,lam,120000,0,i%4)
    return out

def e4():
    base=2040000000
    df=pd.DataFrame(experiment4(base,SIZE4),columns=STAT)
    assert np.isfinite(df.to_numpy()).all()
    df.insert(0,'clock',np.tile(CLOCKS,SIZE4*2))
    df.insert(0,'seed',np.repeat(base+np.arange(SIZE4*2),4))
    df.insert(0,'d',np.repeat([2,3],4*SIZE4))
    table(df,RAW/'E4_clock.csv.gz')
    print('E4\n',df.assign(contact=df.first_q>0).groupby(['d','clock'])[['contact','retained','shrink_integral']].mean().to_string(),flush=True)

@nb.njit(cache=True)
def skip(seed,d,eta,lam,starts):
    # While both scores are nonpositive, the distribution of the next pull
    # is geometric with parameter HI. Its context and reward are fresh.
    np.random.seed(seed)
    s=starts.copy()
    b=np.full(len(s),M)
    entry=np.full(len(s),-1,np.int64)
    left=len(s)
    N=round(120./eta)
    t=0
    while left:
        delay=np.random.geometric(HI)
        t+=delay
        if t>N:
            break
        x=1. if np.random.random()<.5 else -1.
        noise=SIG*np.random.standard_normal()
        keep=(1.-eta*lam)**(delay-1)
        for j in range(len(s)):
            if entry[j]>=0:
                continue
            s[j]*=keep
            der=ipow(s[j],d-1)
            err=M-b[j]+(G-der*s[j])*x+noise
            b[j]+=eta*err
            s[j]=(1.-eta*lam)*s[j]+eta*x*der*err
            if not (s[j]>0. and math.isfinite(s[j]) and math.isfinite(b[j])):
                return np.full(len(s),-2,np.int64)
            if b[j]+ipow(s[j],d)>0.:
                entry[j]=t
                left-=1
    return entry

@nb.njit(cache=True,parallel=True)
def grid5(base,d,eta,starts,R):
    out=np.empty((R,len(starts)),dtype=np.int64)
    for i in nb.prange(R):
        out[i]=skip(base+i,d,eta,.0085,starts)
    return out

def e5():
    rows=[]
    boundaries=[]
    for d in range(2,7):
        sr,st,timecheck=flow_threshold(d,.0085)
        boundaries.append([d,sr,st,st**d,timecheck])
        for j,eta in enumerate((.01,.0025,.000625)):
            base=2050000000+10000*d+1000*j
            starts=np.r_[st*RATIOS,.001**(1/d)]
            r=grid5(base,d,eta,starts,SIZE5)
            assert np.all(r>=-1)
            df=pd.DataFrame(dict(d=d,eta=eta,seed=np.repeat(base+np.arange(SIZE5),len(starts)),grid_id=np.tile(np.arange(len(starts)),SIZE5),s0=np.tile(starts,SIZE5),first_q=r.ravel()))
            rows.append(df)
            print('E5',d,eta,st,(r>0).sum(0),flush=True)
    table(pd.concat(rows),RAW/'E5_depth.csv.gz')
    table(boundaries,RAW/'E5_thresholds.csv',['d','s_infinite','s_T','w_T','check_time'])

if __name__=='__main__':
    for key in (sys.argv[1:] or ['E3','E4','E5']):
        then=time.monotonic()
        {'E3':e3,'E4':e4,'E5':e5}[key]()
        print(key,'elapsed',round(time.monotonic()-then,2),flush=True)
