"""Checks independent of the reporting script, including full-state ODE and direct SGD replays."""
from common import *
from scipy.integrate import solve_ivp
from scipy.stats import binomtest
from scipy.special import ndtr,ndtri
from pathlib import Path
import json
def read(path):
    return pd.read_csv(path,float_precision='round_trip')

def check(a,b,atol=1e-10,rtol=1e-11):
    np.testing.assert_allclose(a,b,atol=atol,rtol=rtol)
def skipentry(y,d):
    return y[0]+np.prod(y[1:1+d])

def full_ode(d,m,g,sigma,s,b,lam,variance=True):
    # State has d separate weights and a full (d+1)-by-(d+1) covariance.
    n=d+1
    def drift(t,y):
        z=y[1:n]
        w=np.prod(z)
        grad=w/z
        a=m-y[0]
        c=g-w
        mean=np.r_[HI*a,HI*c*grad-lam*z]
        if not variance:
            return mean
        hess=np.outer(grad,grad)/w
        np.fill_diagonal(hess,0)
        J=np.zeros((n,n))
        J[0,0]=-HI
        J[1:,1:]=HI*(c*hess-np.outer(grad,grad))-lam*np.eye(d)
        P=y[n:].reshape(n,n)
        reg=np.r_[0.,-lam*z]
        # Enumerate a two-point noise law. Only the two moments enter the covariance.
        C=(1-HI)*np.outer(reg-mean,reg-mean)
        for x in (-1.,1.):
            for eps in (sigma,-sigma):
                inc=(a+c*x+eps)*np.r_[1.,x*grad]+reg-mean
                C+=HI*.25*np.outer(inc,inc)
        return np.r_[mean,(J@P+P@J.T+C).ravel()]
    def event(t,y): return skipentry(y,d)
    event.terminal=True
    event.direction=1
    y0=np.r_[b,np.full(d,s),np.zeros(n*n if variance else 0)]
    sol=solve_ivp(drift,(0,175),y0,events=event,method='DOP853',rtol=1.e-11,atol=5.e-14)
    assert sol.success and len(sol.t_events[0])==1
    t=sol.t_events[0][0]
    if not variance:return t
    y=sol.y_events[0][0]
    q=np.r_[1.,np.prod(y[1:n])/y[1:n]]
    speed=q@drift(t,y)[:n]
    var=q@y[n:].reshape(n,n)@q
    return t,np.sqrt(var)/speed

def theory_checks():
    informed=read(RAW/'E1_informed.csv')
    preds=read(TAB/'E1_predictions.csv')
    err=[]
    for w in informed.itertuples():
        s,lam=(.08,.01) if w.d==2 else (.12,.0085)
        t,sd=full_ode(w.d,w.m,w.g,w.sd,s,-.25,lam)
        check((t,sd),(w.tstar,w.tau_sd),atol=2e-6)
        assert int((t+.1*ndtri(.90)*sd)/.01)==w.informed
        for r in preds[(preds.d==w.d)&(preds.world==w.world)].itertuples():
            def tstar(m,g,V=False):
                return full_ode(w.d,m,g,w.sd,r.s_at_a,r.b_at_a,lam,V)
            h=1e-5
            dm=(tstar(w.m+h,w.g)-tstar(w.m-h,w.g))/(2*h)
            dg=(tstar(w.m,w.g+h)-tstar(w.m,w.g-h))/(2*h)
            tr,sd=tstar(w.m,w.g,True)
            se=w.sd*np.hypot(dm,dg)/np.sqrt(HI*r.a)
            pred=ndtr(ndtri(.9)*sd/np.hypot(sd,se))
            diff=abs(np.array([tr,sd,dm,dg,se,pred])-np.array([r.duration,r.sigma_future,r.dt_dm,r.dt_dg,r.sigma_fit,r.limit_plain]))
            err.append(diff)
            check(tr+r.a,t,2.e-7)
            assert np.all(diff<2.e-5)
    print('Full factor ODE / finite differences, max absolute differences:',np.max(err,axis=0))
    for path in ['E3_thresholds.csv','E5_thresholds.csv']:
        for r in read(RAW/path).itertuples():
            d=int(getattr(r,'d',3))
            lam=getattr(r,'lam',.0085)
            if d>2:
                check(.1*r.s_infinite**(d-2)*(1.5-r.s_infinite**d),lam)
            sol=solve_ivp(lambda t,y:.1*y**(d-1)*(1.5-y**d)-lam*y,(0,120),[r.s_T],method='DOP853',rtol=2e-12,atol=2e-16,max_step=.4)
            check(sol.y[0,-1]**d,.65,atol=5.e-9)
    print('30 deterministic thresholds cross-checked forward.')

def policies():
    a=read(RAW/'E1_unknown.csv.gz')
    info=read(RAW/'E1_informed.csv')
    p=read(RAW/'E1_pilot.csv.gz')
    assert len(a)==9*2*3*2048 and a.seed.nunique()==2*3*2048 and p.seed.nunique()==a.seed.nunique()
    costs=a.pivot(index='seed',columns='arm',values='cost')
    check(costs['fixed'],costs['fixed_spread'])
    for n in (200,800):
        q=p[p.pilot==n].set_index('seed').sort_index()
        check(costs[f'fit{n}'],costs[f'spread{n}'])
        check(costs[f'fit{n}'],(q.added+n)*.01*GAP)
        assert ((q.nneg+q.npos)<=n).all()
    f=read(RAW/'E1_validation.csv.gz')
    pf=read(RAW/'E1_validation_pilots.csv.gz')
    assert len(f)==2048*10*4 and f.seed.nunique()==2048*10
    assert not set(f.seed).intersection(a.seed)
    for r,u in [('plain','plain_steps'),('adjusted','adjusted_steps')]:
        q=f[f.rule==r].sort_values(['seed','a'])
        p0=pf.sort_values(['seed','a'])
        check(q.seed,p0.seed)
        check((q.cap_steps*q.eta).to_numpy(),(p0.a+p0[u]*p0.eta).to_numpy())
        check(q.cost,q.cap_steps*q.eta*GAP)
    # Reconstruct all paid pilot sufficient statistics at selected seeds independently in NumPy.
    for model,world in ((a,p),(f,pf)):
        for idx,r in enumerate(info.itertuples()):
            for pil in (2,8):
                gg=world[(world.d==r.d)&(world.world==r.world)]
                if 'eta' in world:
                    gg=gg[gg.a==pil]
                else:
                    gg=gg[gg.pilot==pil*100]
                for row in gg.iloc[[0,len(gg)//2,-1]].itertuples():
                    eta=getattr(row,'eta',.01)
                    K=round(pil/eta)
                    size=round((r.N*.01+50.)/eta)
                    gen=np.random.RandomState(int(row.seed))
                    xx=np.where(gen.uniform(size=size)[:K]<.5,1,-1)
                    u=gen.uniform(size=size)[:K]
                    reward=r.m+r.g*xx+r.sd*gen.normal(size=size)[:K]
                    b=-.25
                    s,lam=(.08,.01) if r.d==2 else (.12,.0085)
                    seen=[]
                    for j in range(K):
                        y=b+s**r.d*xx[j]
                        err=0.
                        if u[j]<(HI if y<=0. else 1.-HI):
                            seen.append(j)
                            err=reward[j]-y
                        b+=eta*err
                        s=(1-eta*lam)*s+eta*err*xx[j]*s**(r.d-1)
                    mat=np.column_stack([np.ones(len(seen)),xx[seen]])
                    est,ss,rank,_=np.linalg.lstsq(mat,reward[seen],rcond=None)
                    assert len(seen)==row.nneg+row.npos and rank==2
                    check([*est,np.sqrt(ss[0]/(len(seen)-2)),s,b],[row.mhat,row.ghat,row.sighat,row.s,row.b],1.e-8)
    print('Pilot data replay and least-squares fits passed. Matched costs verified on all histories.')
    for code in ('E1_all','E1_validation','E3_rates','E4_rates','E5_rates'):
        df=read(TAB/(code+'.csv'))
        for prefix in ['retained','contact']:
            if prefix+'_count' not in df:continue
            for item in df.itertuples():
                ci=binomtest(int(getattr(item,prefix+'_count')),int(item.n)).proportion_ci(.95,method='wilson')
                check([ci.low,ci.high],[getattr(item,prefix+'_low'),getattr(item,prefix+'_high')])
    print('All binomial intervals cross-checked against SciPy.')

def observed():
    e2=read(RAW/'E2_dense.csv.gz')
    assert len(e2)==15360 and e2.seed.nunique()==3072
    assert e2.groupby('seed').size().eq(5).all()
    for field in ('norm_at_shift','gap_at_shift','fraction_positive_at_shift'):
        assert e2.groupby('seed')[field].nunique().max()==1
    for arm,df in e2.groupby('arm'):
        check(df.cost,0. if arm in ('base','weaker') else 2.8125)
    tr=np.load(RAW/'E2_checks.npz')['traces']
    check((tr[:,:,0]>=.9-1.e-12).sum(1)/51,e2.value90)
    check(tr[:,-1,0],e2.endpoint_ratio)
    check(tr[:,-1,1],e2.gap_at_end)
    print('Dense arms share the change state. All 783,360 checkpoint evaluations re-aggregated.')
    e3=read(RAW/'E3_grid.csv.gz')
    assert e3.seed.nunique()==len(e3)==31*25*128
    e4=read(RAW/'E4_clock.csv.gz')
    assert len(e4)==2*4*1024 and e4.seed.nunique()==2048
    e5=read(RAW/'E5_depth.csv.gz')
    assert e5.seed.nunique()==15*512 and len(e5)==15*512*14
    for ff in ('E1_unknown','E1_validation','E3_grid','E4_clock'):
        df=read(RAW/(ff+'.csv.gz'))
        assert not df.isna().any().any()
        assert ((df.first_entry==-1)|((df.first_q>0)&(df.first_q<=df.first_entry))).all()
        assert ((df.retained==1)==(df.fraction==1)).all()
        assert (df.retained<=df.active_deadline).all() and (df.retained<=df.active_final).all()
        assert (df.active_deadline<=(df.first_entry>0)).all()
    # A separate pure Python implementation reconstructs paired and unpaired paths.
    for df,n in [(e3,12000),(e4,120000)]:
        for row in df.iloc[np.linspace(0,len(df)-1,12,dtype=int)].itertuples():
            d=getattr(row,'d',3)
            s=getattr(row,'s0',.12 if d==3 else .08)
            b=M
            lam=getattr(row,'lam',.0085 if d==3 else .01)
            clock=getattr(row,'clock','round')
            rng=np.random.RandomState(int(row.seed))
            count=0
            first=-1
            retained=0
            for j in range(n+5000):
                x=1 if rng.rand()<.5 else -1
                coin=rng.rand()
                z=rng.randn()
                u=HI if n==12000 and j<n else LO
                pred=b+s**d*x
                take=coin<(1-u if pred>0. else u)
                prob=sum(1.-u if q>0 else u for q in [b+s**d,b-s**d])/2
                rate=lam*{'round':1.,'on_pull':int(take),'round_scaled':prob,'on_pull_scaled':int(take)/prob}[clock]
                count+=int(take)
                e=(M+G*x+SIG*z-pred) if take else 0.
                s=s*(1-ETA*rate)+ETA*e*x*s**(d-1)
                b+=ETA*e
                if j<n and first<0 and b+s**d>0:first=j+1
                if j>=n-1:retained+=int(abs(b)<s**d)
            check([first,count,retained/5001,s,b],[row.first_q,row.pulls,row.fraction,row.s_end,row.b_end],atol=2e-9)
    print('Independent direct SGD replay passed for 24 trajectories. Endpoint logic checked for all arms.')
    # E5 geometric-clock check. Replay selected geometric gaps one step at a time.
    for row in e5.query('grid_id==6').groupby(['d','eta']).head(1).itertuples():
        gen=np.random.RandomState(int(row.seed))
        t=0
        b=M
        s=row.s0
        first=-1
        while True:
            gap=gen.geometric(HI)
            t+=gap
            if t>round(120/row.eta):break
            for _ in range(gap-1):
                s*=1-row.eta*.0085
            x=1 if gen.rand()<.5 else -1
            e=M+G*x+SIG*gen.randn()-b-s**row.d*x
            b+=row.eta*e
            s=s*(1-row.eta*.0085)+row.eta*x*e*s**(row.d-1)
            if b+s**row.d>0:
                first=t
                break
        assert first==row.first_q,(first,row)
    print('Geometric-gap optimization checked against explicit safe steps at all 15 depth/step settings.')

def allowance_check():
    a=read(RAW/'E1_allowance.csv.gz')
    t=read(TAB/'E1_allowance.csv')
    columns=['batch','d','world','eta','a']
    s=t.set_index(columns)
    assert len(s)==21 and len(a)==45056
    for key,g in a.groupby(columns):
        n=len(g)
        assert n==2*s.loc[key,'pairs']
        assert g.seed.is_unique
        d=int(key[1]); eta=key[3]
        T=round((35 if d==2 else 130)/eta)
        assert (g.direct>=round(key[4]/eta)).all() and (g.equal<=T).all() and (g.adjusted<=T).all()
        grouped=g.groupby('pair')
        assert (grouped.size()==2).all()
        check(grouped.adjusted.sum(), grouped.equal.sum(),atol=0,rtol=0)
        direct=g.direct.to_numpy().reshape(-1,2)
        left=g.equal.to_numpy().reshape(-1,2)-direct
        total=(g.adjusted-g.direct).to_numpy().reshape(-1,2).sum(axis=1)
        # Compute the integer split independently starting from the *second* run.
        sec=np.minimum(T-direct[:,1],np.maximum((total+1)//2,total-(T-direct[:,0])))
        check(sec,left[:,1],atol=0,rtol=0)
        for name in ['direct','adjusted','equal']:
            assert g['hold_'+name].sum()==s.loc[key,'hold_'+name]
        diffs=grouped.hold_adjusted.mean()-grouped.hold_equal.mean()
        check([diffs.mean(),diffs.std()/np.sqrt(n/2),eta*GAP*g.equal.mean()],
              s.loc[key,['diff_adj_equal','se','cost_shared']].to_numpy())
    validation=read(RAW/'E1_validation.csv.gz')
    common=['d','world','eta','a','seed']
    v=a[a.batch=='validation'].set_index(common).sort_index()
    for rule,name in [('adjusted','adjusted'),('plain','direct')]:
        b=validation[validation.rule==rule].set_index(common).sort_index()
        assert b.index.equals(v.index)
        check(b.cap_steps,v[name])
        check(b.retained,v['hold_'+name])
    # Independent array replay of all three schedules on the 4,096 new paths.
    # The recurrences keep all three factors separate and sample full potential rewards.
    fresh=a[a.batch=='new'].sort_values('seed')
    assert not np.isin(fresh.seed,validation.seed).any() and len(fresh)==4096
    for start in range(0,len(fresh),512):
        block=fresh.iloc[start:start+512]
        N,H=13000,5000
        lengths=block[['direct','adjusted','equal']].to_numpy()
        count=len(block)
        b=np.full((count,3),-.25)
        z1=np.full((count,3),.12);z2=z1.copy();z3=z1.copy()
        xs=np.empty((N+H,count),dtype=np.int8,order='C')
        coins=np.empty((N+H,count))
        noise=np.empty_like(coins)
        for col,seed in enumerate(block.seed):
            gen=np.random.RandomState(int(seed))
            xs[:,col]=np.where(gen.random_sample(N+H)<.5,1,-1)
            coins[:,col]=gen.random_sample(N+H)
            noise[:,col]=gen.randn(N+H)
        hold=np.ones_like(b,dtype=bool)
        for j in range(N+H):
            x=xs[j,:,None]
            action_prob=np.where(lengths>j,.1,.00625)
            pred=b+z1*z2*z3*x
            take=coins[j,:,None]<np.where(pred>0.,1.-action_prob,action_prob)
            e=.01*take*(-.65+1.5*x+.5*noise[j,:,None]-pred)
            b+=e
            h=e*x
            r=1.-.01*.0085
            z1,z2,z3=r*z1+h*z2*z3,r*z2+h*z1*z3,r*z3+h*z1*z2
            if j+1>=N:
                w=z1*z2*z3
                hold&=(b+w>0)&(b-w<0)
        assert np.array_equal(hold,block[['hold_direct','hold_adjusted','hold_equal']].to_numpy())
    print('Equal-allowance check passed. All 22,528 pair budgets and all 12,288 fresh outcomes verified.')

if __name__=='__main__':
    assert __debug__
    theory_checks()
    policies()
    observed()
    allowance_check()
    print('PASS')
