"""Follow-ups selected after viewing the initial outcomes. See FOLLOW_UP.md."""
from common import *
from unknown import forecast,advance,drift,Q90,WORLDS
from geometry import grid5,flow_threshold
import math,time
REPS=2048
EXTRA=np.array([.5,.65,.75,.8,1.20,1.25,1.30,1.40,1.50,1.75,2.])
MASTER=2060000000
DETAILS='nneg npos b s mhat ghat sighat tstar tau_sd dt_dm dt_dg added_sd plain_steps adjusted_steps status'.split()
OUT='first_q first_entry active_deadline retained active_final fraction pulls conditional_reward realized_reward cost cap_steps b_end s_end'.split()

@nb.njit(cache=True)
def slope_rate(s,U,d,lam,g):
    a=ipow(s,d-1)
    r=g-s*a
    return HI*a*r-lam*s,(HI*((d-1)*ipow(s,d-2)*r-d*a*a)-lam)*U+HI*a

@nb.njit(cache=True)
def sensitivities(b,s,d,lam,m,g,t,step=.05):
    # U = derivative of the balanced factor with respect to g at fixed initial state.
    U=0.
    for j in range(int(math.ceil(t/step))):
        h=min(step,t-j*step)
        k1,a1=slope_rate(s,U,d,lam,g)
        k2,a2=slope_rate(s+.5*h*k1,U+.5*h*a1,d,lam,g)
        k3,a3=slope_rate(s+.5*h*k2,U+.5*h*a2,d,lam,g)
        k4,a4=slope_rate(s+h*k3,U+h*a3,d,lam,g)
        s+=h*(k1+2*k2+2*k3+k4)/6.
        U+=h*(a1+2*a2+2*a3+a4)/6.
    deriv=d*ipow(s,d-1)
    gamma=HI*(m-b)*math.exp(-HI*t)+deriv*slope_rate(s,U,d,lam,g)[0]
    return -(1.-math.exp(-HI*t))/gamma,-deriv*U/gamma

@nb.njit(cache=True)
def predict(count0,count1,r0,r1,sumsq,b,s,d,lam,remaining,fallback,eta,a):
    if min(count0,count1)==0 or count0+count1<=2:
        return np.array([count0*1.,count1*1.,b,s,np.nan,np.nan,np.nan,-1.,-1.,np.nan,np.nan,np.nan,fallback*1.,fallback*1.,4.])
    y0,y1=r0/count0,r1/count1
    m=(y0+y1)*.5
    g=(y1-y0)*.5
    sd=math.sqrt(max(0.,sumsq-y0*r0-y1*r1)/(count0+count1-2))
    # All horizons in this design are integer multiples of the original .01.
    _,t,st,flag=forecast(b,s,d,lam,m,g,sd,round(remaining*eta/ETA))
    dm=dg=se=0.
    if flag==3:
        n=r=0
    elif flag==1:
        n=r=remaining
    else:
        dm,dg=sensitivities(b,s,d,lam,m,g,t)
        se=sd*math.sqrt((dm*dm+dg*dg)/(HI*a))
        n=int(math.floor((t+math.sqrt(eta)*Q90*st)/eta))
        r=int(math.floor((t+math.sqrt(eta)*Q90*math.hypot(st,se))/eta))
        flag=2 if r>remaining else 0
        n=min(n,remaining)
        r=min(r,remaining)
    return np.array([count0*1.,count1*1.,b,s,m,g,sd,t,st,dm,dg,se,n*1.,r*1.,flag*1.])

@nb.njit(cache=True)
def paired(seed,d,m,g,sd,eta):
    init,lam,T,fixed=(.08,.01,35,20) if d==2 else (.12,.0085,130,75)
    N=round(T/eta)
    H=round(50./eta)
    sqsum=np.zeros(2)
    Ns=np.zeros(2,dtype=np.int64)
    Nsum=np.zeros(2)
    # Potential outcomes have the same distribution but independent seeds from E1.
    np.random.seed(seed)
    sign=np.random.random(N+H)
    u=np.random.random(N+H)
    noise=np.random.standard_normal(N+H)
    plans=np.zeros((2,15))
    results=np.empty((4,13))
    for arm in range(4):
        j=arm//2
        a=2 if j==0 else 8
        pilot=round(a/eta)
        n=pulse=0
        s=init
        b=-.25
        fq=first=-1
        pulls=active=0
        val=earned=qd=0.
        if arm%2==1:
            n=round(plans[j,13])
        for i in range(N+H):
            rate=HI if i<pilot+n else LO
            x=1. if sign[i]<.5 else -1.
            der=ipow(s,d-1)
            pred=b+der*s*x
            take=u[i]<(1.-rate if pred>0. else rate)
            s*=1.-eta*lam
            if take:
                mu=m+g*x
                reward=mu+noise[i]*sd
                if i<pilot and arm%2==0:
                    k=int(x>0.)
                    Ns[k]+=1
                    Nsum[k]+=reward
                    sqsum[k]+=reward**2
                val+=mu
                earned+=reward
                pulls+=1
                b+=eta*(reward-pred)
                s+=eta*der*x*(reward-pred)
            if i+1==pilot and arm%2==0:
                plans[j,:]=predict(Ns[0],Ns[1],Nsum[0],Nsum[1],sqsum.sum(),b,s,d,lam,N-pilot,round(fixed/eta)-pilot,eta,a)
                Ns[:]=0
                Nsum[:]=0.
                sqsum[:]=0.
                n=round(plans[j,12])
            w=ipow(s,d)
            ok=b+w>0. and b-w<0.
            if i<N:
                if fq<0 and b+w>0.:
                    fq=i+1
                if first<0 and ok:
                    first=i+1
            if i+1==N:
                qd=1. if ok else 0.
            if i+1>=N and ok:
                active+=1
        results[arm,:]=np.array([fq*1.,first*1.,qd,1. if active==H+1 else 0.,1. if ok else 0.,active/(H+1),pulls*1.,val,earned,(pilot+n)*eta*GAP,1.*(pilot+n),b,s])
    return plans,results

@nb.njit(cache=True,parallel=True)
def sim(seeds,d,m,g,sd,eta):
    plans=np.empty((len(seeds),2,15))
    res=np.empty((len(seeds),4,13))
    for i in nb.prange(len(seeds)):
        plans[i],res[i]=paired(seeds[i],d,m,g,sd,eta)
    return plans,res

def e5_extend():
    results=[]
    st=flow_threshold(2,.0085)[1]
    for j,eta in enumerate((.01,.0025,.000625)):
        base=2050000000+20000+1000*j
        r=grid5(base,2,eta,st*EXTRA,512)
        assert (r>=-1).all()
        results.append(pd.DataFrame(dict(d=2,eta=eta,seed=np.repeat(base+np.arange(512),len(EXTRA)),grid_id=np.tile(14+np.arange(len(EXTRA)),512),s0=np.tile(st*EXTRA,512),first_q=r.ravel())))
        print('E5 supplemental range',eta,(r>0).sum(0),flush=True)
    table(pd.concat(results),RAW/'E5_extension.csv.gz')

def e1_validation():
    policies=[]
    pilots=[]
    for d in (2,3):
        for j,(m,g,sd) in enumerate(WORLDS):
            for k,eta in enumerate((.01,.0025,.000625) if j==1 else (.01,)):
                seeds=MASTER+d*100000+j*10000+k*2500+np.arange(REPS)
                then=time.monotonic()
                stats,obs=sim(seeds,d,m,g,sd,eta)
                assert np.isfinite(obs).all() and (stats[:,:,12]<=stats[:,:,13]).all()
                pf=pd.DataFrame(stats.reshape(-1,len(DETAILS)),columns=DETAILS)
                df=pd.DataFrame(obs.reshape(-1,len(OUT)),columns=OUT)
                df.insert(0,'rule',np.tile(['plain','adjusted'],REPS*2))
                for f,r in ((pf,2),(df,4)):
                    f.insert(0,'a',np.tile(np.repeat([2,8],r//2),REPS))
                    f.insert(0,'seed',np.repeat(seeds,r))
                    f.insert(0,'eta',eta)
                    f.insert(0,'world',j)
                    f.insert(0,'d',d)
                pilots.append(pf)
                policies.append(df)
                print('E1 fresh',d,j,eta,'holds',obs[:,:,3].sum(0),'costs',obs[:,:,9].mean(0).round(5),'seconds',round(time.monotonic()-then,1),flush=True)
    table(pd.concat(policies),RAW/'E1_validation.csv.gz')
    table(pd.concat(pilots),RAW/'E1_validation_pilots.csv.gz')

if __name__=='__main__':
    e5_extend()
    e1_validation()
