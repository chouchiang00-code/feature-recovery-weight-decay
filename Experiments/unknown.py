"""E1. Estimate the reward law from the paid pilot and forecast a duration.
No planner is given a simulator object or latent reward stream. The informed benchmark
is called separately with the true parameters. The other functions use observed inputs.
"""
from common import *
import math,time
from statistics import NormalDist
Q90=NormalDist().inv_cdf(.9)
REPS=2048
MASTER=2010000000
WORLDS=((-0.55,1.4,.50),(-.65,1.5,.50),(-.70,1.58,.85))
ARMS=['fixed','fixed_spread','fit200','spread200','fit800','spread800','base','informed','margin']
ENDPOINTS='first_q first_entry active_deadline retained active_final fraction pulls conditional_reward realized_reward cost cap_equiv b_end s_end'.split()
LOG='nneg npos mhat ghat sighat b s tstar tau_sd added status'.split()
PILOTS=(200,800)

@nb.njit(cache=True)
def drift(y,d,lam,m,g,sigma):
    b,s,V,C,W=y
    a=ipow(s,d-1)
    l=m-b
    r=g-s*a
    jb=-HI
    js=HI*((d-1)*ipow(s,d-2)*r-d*a*a)-lam
    D=HI*(l*l+r*r+sigma*sigma)
    return (HI*l,HI*r*a-lam*s,2*jb*V+D-(HI*l)**2,(jb+js)*C+(2-HI)*HI*l*r*a,2*js*W+D*a*a-(HI*r*a)**2)

@nb.njit(cache=True)
def advance(y,h,d,lam,m,g,sigma):
    k=drift(y,d,lam,m,g,sigma)
    z=(y[0]+.5*h*k[0],y[1]+.5*h*k[1],y[2]+.5*h*k[2],y[3]+.5*h*k[3],y[4]+.5*h*k[4])
    l=drift(z,d,lam,m,g,sigma)
    z=(y[0]+.5*h*l[0],y[1]+.5*h*l[1],y[2]+.5*h*l[2],y[3]+.5*h*l[3],y[4]+.5*h*l[4])
    r=drift(z,d,lam,m,g,sigma)
    z=(y[0]+h*r[0],y[1]+h*r[1],y[2]+h*r[2],y[3]+h*r[3],y[4]+h*r[4])
    f=drift(z,d,lam,m,g,sigma)
    return (y[0]+h*(k[0]+2*l[0]+2*r[0]+f[0])/6.,y[1]+h*(k[1]+2*l[1]+2*r[1]+f[1])/6.,y[2]+h*(k[2]+2*l[2]+2*r[2]+f[2])/6.,y[3]+h*(k[3]+2*l[3]+2*r[3]+f[3])/6.,y[4]+h*(k[4]+2*l[4]+2*r[4]+f[4])/6.)

@nb.njit(cache=True)
def forecast(b,s,d,lam,m,g,sd,remaining,h=.05):
    # Return additional steps, continuous contact time, timing SD and status.
    # 0 usual, 1 no finite contact within horizon/ill-conditioned speed,
    # 2 forecast clipped at horizon, 3 already crossed, 4 insufficient sample.
    if b+ipow(s,d)>0.:
        return 0,0.,0.,3
    y=(b,s,0.,0.,0.)
    jmax=int(math.ceil(ETA*remaining/h))
    for j in range(jmax):
        z=advance(y,h,d,lam,m,g,sd)
        if z[0]+ipow(z[1],d)>=0:
            low=0.
            high=h
            for _ in range(33):
                mid=(low+high)*.5
                z=advance(y,mid,d,lam,m,g,sd)
                if z[0]+ipow(z[1],d)>=0.:
                    high=mid
                else:
                    low=mid
            t=j*h+high
            if t>ETA*remaining+1.e-10:
                break
            z=advance(y,high,d,lam,m,g,sd)
            f=drift(z,d,lam,m,g,sd)
            slope=d*ipow(z[1],d-1)
            gamma=f[0]+slope*f[1]
            if gamma<=0.:
                break
            sdq=math.sqrt(z[2]+2*slope*z[3]+slope*slope*z[4])
            st=sdq/gamma
            pred=int(math.floor((t+math.sqrt(ETA)*Q90*st)/ETA))
            return min(pred,remaining),t,st,2 if pred>remaining else 0
        y=z
    return remaining,-1.,-1.,1

@nb.njit(cache=True)
def fitted(count0,count1,r0,r1,sumsq,b,s,d,lam,remaining,fallback):
    # Only sufficient statistics of rewards on chosen actions and the observed state.
    if min(count0,count1)==0 or count0+count1<=2:
        return np.array([count0*1.,count1*1.,np.nan,np.nan,np.nan,b,s,-1.,-1.,fallback*1.,4.])
    a=r0/count0
    c=r1/count1
    mhat=(a+c)*.5
    ghat=(c-a)*.5
    sd=math.sqrt(max(0.,sumsq-a*r0-c*r1)/(count0+count1-2))
    n,t,st,flag=forecast(b,s,d,lam,mhat,ghat,sd,remaining)
    return np.array([count0*1.,count1*1.,mhat,ghat,sd,b,s,t,st,n*1.,flag*1.])

@nb.njit(cache=True)
def simulate_one(seed,d,m,g,sigma,oracle):
    s0,lam,N,fixed=(.08,.01,3500,2000) if d==2 else (.12,.0085,13000,7500)
    np.random.seed(seed)
    size=N+FOLLOW
    contexts=np.random.random(size)
    coins=np.random.random(size)
    z=np.random.standard_normal(size)
    outcome=np.empty((9,13))
    plans=np.zeros((2,11))
    for arm in range(9):
        b=-.25
        s=s0
        nneg=npos=0
        rn=rp=sq=0.
        pilot=0
        if arm==2 or arm==3:
            pilot=200
        if arm==4 or arm==5:
            pilot=800
        idx=0 if pilot==200 else 1
        extra=0
        if arm==3 or arm==5:
            extra=int(plans[idx,9])
        active=0
        first=fq=-1
        ready=False
        val=earned=spend=0.
        pulls=0
        qd=0.
        good=False
        for j in range(size):
            u=LO
            if j<N:
                if arm==0:
                    if j<fixed:
                        u=HI
                elif arm==1:
                    u=LO+GAP*fixed/N
                elif 2<=arm<=5:
                    if j<pilot:
                        u=HI
                    elif arm==2 or arm==4:
                        if j<pilot+extra:
                            u=HI
                    else:
                        u=LO+GAP*extra/(N-pilot)
                elif arm==7 and j<oracle:
                    u=HI
                elif arm==8 and not ready:
                    u=HI
            spend+=(u-LO)
            x=1. if contexts[j]<.5 else -1.
            der=ipow(s,d-1)
            q=b+der*s*x
            take=coins[j]<(1.-u if q>0. else u)
            s*=1.-ETA*lam
            if take:
                pulls+=1
                mu=m+g*x
                reward=mu+sigma*z[j]
                val+=mu
                earned+=reward
                if j<pilot:
                    if x<0.:
                        nneg+=1
                        rn+=reward
                    else:
                        npos+=1
                        rp+=reward
                    sq+=reward*reward
                delta=reward-q
                b+=ETA*delta
                s+=ETA*der*x*delta
            if j+1==pilot and (arm==2 or arm==4):
                plans[idx,:]=fitted(nneg,npos,rn,rp,sq,b,s,d,lam,N-pilot,fixed-pilot)
                extra=int(plans[idx,9])
            w=ipow(s,d)
            good=b+w>0 and b-w<0
            if w-abs(b)>.15:
                ready=True
            if j<N:
                if b+w>0. and fq<0:
                    fq=j+1
                if good and first<0:
                    first=j+1
            if j+1==N:
                qd=1. if good else 0.
            if j+1>=N and good:
                active+=1
        outcome[arm,:]=np.array([fq*1.,first*1.,qd,1. if active==FOLLOW+1 else 0.,1. if good else 0.,active/(FOLLOW+1),1.*pulls,val,earned,spend*ETA,spend/GAP,b,s])
    return outcome,plans

@nb.njit(cache=True,parallel=True)
def batch(seeds,d,m,g,sd,oracle):
    out=np.empty((len(seeds),9,13))
    plans=np.empty((len(seeds),2,11))
    for j in nb.prange(len(seeds)):
        out[j],plans[j]=simulate_one(seeds[j],d,m,g,sd,oracle)
    return out,plans

def main():
    runs=[]
    fitted_paths=[]
    known=[]
    for d in [2,3]:
        s0,lam,N,fixed=(.08,.01,3500,2000) if d==2 else (.12,.0085,13000,7500)
        for j,(m,g,sd) in enumerate(WORLDS):
            then=time.monotonic()
            seeds=MASTER+d*100000+j*10000+np.arange(REPS)
            oracle,t,st,flag=forecast(-.25,s0,d,lam,m,g,sd,N)
            assert flag==0
            known.append([d,j,m,g,sd,N,fixed,oracle,t,st])
            out,p=batch(seeds,d,m,g,sd,oracle)
            assert np.isfinite(out).all()
            for u,v in ((0,1),(2,3),(4,5)):
                assert np.allclose(out[:,u,9],out[:,v,9],atol=1.e-9,rtol=0.)
            df=pd.DataFrame(out.reshape(-1,len(ENDPOINTS)),columns=ENDPOINTS)
            pf=pd.DataFrame(p.reshape(-1,len(LOG)),columns=LOG)
            df.insert(0,'arm',np.tile(ARMS,REPS))
            pf.insert(0,'pilot',np.tile(PILOTS,REPS))
            for dat,num in ((df,9),(pf,2)):
                dat.insert(0,'seed',np.repeat(seeds,num))
                dat.insert(0,'world',j)
                dat.insert(0,'d',d)
            runs.append(df)
            fitted_paths.append(pf)
            print('E1',d,j,'informed',oracle,'holds',out[:,:,3].sum(0),'costs',np.round(out[:,:,9].mean(0),3),'flags',np.unique(p[:,:,-1],return_counts=True),'seconds',round(time.monotonic()-then,1),flush=True)
    table(pd.concat(runs,ignore_index=True),RAW/'E1_unknown.csv.gz')
    table(pd.concat(fitted_paths,ignore_index=True),RAW/'E1_pilot.csv.gz')
    table(known,RAW/'E1_informed.csv','d world m g sd N fixed informed tstar tau_sd'.split())

if __name__=='__main__': main()
