"""Tabulate all studies. No row filtering except the explicitly labelled E5 grid extension.
Intervals are descriptive Monte Carlo diagnostics. No family of hypothesis tests is performed.
"""
from common import *
from unknown import WORLDS,Q90,forecast,advance
from followup import sensitivities
from scipy.special import ndtr
from scipy.optimize import isotonic_regression
from scipy.integrate import solve_ivp
from statistics import NormalDist
Z=NormalDist().inv_cdf(.975)
B=4000
rng=np.random.default_rng(2070100001)

def rd(stem,raw=True):
    return pd.read_csv((RAW if raw else TAB)/stem, float_precision='round_trip')

def wilson(k,n):
    p=k/n
    a=(p+.5*Z*Z/n)/(1+Z*Z/n)
    b=Z*np.sqrt(p*(1-p)/n+.25*(Z/n)**2)/(1+Z*Z/n)
    return max(a-b,0.),min(a+b,1.)

def stats(x,bin=False):
    x=np.asarray(x,dtype=float)
    n=len(x)
    assert n>0 and np.isfinite(x).all()
    r=dict(mean=x.mean(),sd=x.std(ddof=1),se=x.std(ddof=1)/np.sqrt(n),median=np.median(x),minimum=x.min(),maximum=x.max())
    if bin:
        k=int(x.sum())
        assert np.isin(x,[0.,1.]).all()
        l,h=wilson(k,n)
        r.update(count=k,low=l,high=h)
    return r

def desc(df,groups,values,binvars,split=False):
    summaries=[]
    for key,g in df.groupby(groups,sort=True):
        if not isinstance(key,tuple):key=(key,)
        row={**dict(zip(groups,key)), 'n':len(g)}
        for k in values:
            stat=stats(g[k],k in binvars)
            if split:
                means=[g[g.split==j][k].to_numpy() for j in (0,1)]
                assert len(means[0])==len(means[1])
                stat['se']=np.sqrt(sum(np.var(a,ddof=1)/len(a) for a in means))/2
            row.update({k+'_'+s:v for s,v in stat.items()})
        summaries.append(row)
    return pd.DataFrame(summaries)

def contrast(df,groups,arm,pairs,metric,split=False,bootstrap=True):
    rows=[]
    for key,g in df.groupby(groups,sort=True):
        if not isinstance(key,tuple):key=(key,)
        for a,b in pairs:
            da=g[g[arm]==a].set_index('seed').sort_index()
            db=g[g[arm]==b].set_index('seed').sort_index()
            assert da.index.is_unique and da.index.equals(db.index)
            x=(da[metric]-db[metric]).to_numpy(dtype=float)
            assert np.isfinite(x).all()
            parts=[x[da.split.to_numpy()==j] for j in (0,1)] if split else [x]
            row={**dict(zip(groups,key)),'measure':metric,'left':a,'right':b,'n':len(x),**stats(x),'positive':int((x>0).sum()),'negative':int((x<0).sum()),'zero':int((x==0).sum())}
            row['se']=np.sqrt(sum(np.var(arr,ddof=1)/len(arr) for arr in parts))/len(parts)
            # A degenerate bootstrap distribution is recorded but is not evidence of zero population uncertainty.
            if bootstrap:
                boot=np.zeros(B)
                for arr in parts:
                    if np.all(arr==arr[0]):
                        boot+=arr[0]/len(parts)
                    elif set(np.unique(arr)).issubset({0.,1.,-1.}):
                        counts=rng.multinomial(len(arr),np.array([(arr<0).mean(),(arr==0).mean(),(arr>0).mean()]),size=B)
                        boot+=(counts[:,2]-counts[:,0])/(len(arr)*len(parts))
                    else:
                        for i in range(0,B,200):
                            boot[i:i+200]+=arr[rng.integers(len(arr),size=(200,len(arr)))].mean(1)/len(parts)
                row['low'],row['high']=np.quantile(boot,[.025,.975])
                row['degenerate']=float(np.ptp(boot)==0.)
            rows.append(row)
    return pd.DataFrame(rows)

def describe_paths(df):
    df=df.copy()
    df['contact']=(df.first_q>0).astype(int)
    df['entry']=(df.first_entry>0).astype(int)
    assert (df.entry<=df.contact).all() and (df.active_deadline<=df.entry).all()
    assert (df.retained<=df.active_deadline).all() and (df.retained<=df.active_final).all()
    assert np.allclose(df.retained,df.fraction==1)
    return df

def theory():
    rows=[]
    for d in (2,3):
        s,lam=(.08,.01) if d==2 else (.12,.0085)
        for j,(m,g,sigma) in enumerate(WORLDS):
            for a in (2,8):
                f=lambda t,y:[HI*(m-y[0]), HI*(g-y[1]**d)*y[1]**(d-1)-lam*y[1]]
                center=solve_ivp(f,(0.,a),[-.25,s],method='DOP853',rtol=1.e-12,atol=1.e-13)
                b0,s0=center.y[:,-1]
                _,t,st,flag=forecast(b0,s0,d,lam,m,g,sigma,13000)
                assert flag==0
                dm,dg=sensitivities(b0,s0,d,lam,m,g,t)
                extra=sigma*np.hypot(dm,dg)/np.sqrt(a*HI)
                plain=ndtr(Q90*st/np.hypot(st,extra))
                rows.append([d,j,a,b0,s0,t,st,dm,dg,extra,plain,.9])
    return table(rows,TAB/'E1_predictions.csv','d world a b_at_a s_at_a duration sigma_future dt_dm dt_dg sigma_fit limit_plain limit_adjusted'.split())

def unknown():
    a=describe_paths(rd('E1_unknown.csv.gz'))
    binary='contact entry active_deadline retained active_final'.split()
    vals=binary+'fraction pulls conditional_reward realized_reward cost cap_equiv'.split()
    tab=desc(a,['d','world','arm'],vals,binary)
    table(tab,TAB/'E1_all.csv')
    pairs=[('fixed','fixed_spread'),('fit200','spread200'),('fit800','spread800'),('fit800','fit200'),('fit800','informed'),('margin','informed'),('fit800','fixed')]
    diff=pd.concat([contrast(a,['d','world'],'arm',pairs,out,bootstrap=(out=='retained')) for out in ('retained','cost','conditional_reward')])
    table(diff,TAB/'E1_contrasts.csv')
    p=rd('E1_pilot.csv.gz')
    assert not p.isna().any().any()
    for k in range(5):
        p['flag'+str(k)]=1.*(p.status==k)
    for idx,k in enumerate(('mhat','ghat','sighat')):
        p[k+'_ae']=abs(p[k]-[WORLDS[int(j)][idx] for j in p.world])
    p['nobs']=p.nneg+p.npos
    table(desc(p,['d','world','pilot'],['nobs','mhat','ghat','sighat','mhat_ae','ghat_ae','sighat_ae','added']+['flag'+str(k) for k in range(5)],['flag'+str(k) for k in range(5)]),TAB/'E1_estimators.csv')
    f=describe_paths(rd('E1_validation.csv.gz'))
    cells=['d','world','eta','a']
    table(desc(f,cells+['rule'],binary+['cost','fraction','conditional_reward'],binary),TAB/'E1_validation.csv')
    table(pd.concat([contrast(f,cells,'rule',[('adjusted','plain')],k,bootstrap=True) for k in ('retained','cost')]),TAB/'E1_validation_contrasts.csv')
    theory()

def dense():
    a=rd('E2_dense.csv.gz')
    z=np.load(RAW/'E2_checks.npz')
    traces=z['traces']
    ratios=traces[:,:,0]
    assert np.isfinite(traces).all() and len(a)==len(ratios)
    passing=ratios>=.9-1.e-12
    assert np.allclose(passing.mean(1),a.value90) and (passing.all(1)==a.all51).all()
    assert (passing[:,-1]==a.last90).all() and np.allclose(ratios[:,-1],a.endpoint_ratio)
    assert np.allclose(traces[:,-1,1],a.gap_at_end)
    vals=['value90','all51','last90','fraction_positive_at_shift','initial_gap','gap_at_shift','gap_at_end','conditional_reward','pulls','cost','endpoint_ratio','b_end','realized_reward','norm_at_shift','norm_at_end']
    for groups,name in ((['split','pre','hidden','activation','arm'],'splits'),(['pre','hidden','activation','arm'],'pooled')):
        table(desc(a,groups,vals,['all51','last90'] if name=='splits' else [],split=name=='pooled'),TAB/('E2_'+name+'.csv'))
    groups=['pre','hidden','activation']
    pairs=[('early',b) for b in ('late','uniform','base','weaker')]
    table(contrast(a,groups,'arm',pairs,'value90',split=True),TAB/'E2_contrasts.csv')
    rows=[]
    for keys,g in a.groupby(groups+['arm']):
        for j,t in enumerate(z['steps']):
            rows.append(list(keys)+[t,passing[g.index,j].mean(),ratios[g.index,j].mean(),traces[g.index,j,1].mean()])
    table(rows,TAB/'E2_checks.csv',groups+['arm','step','pass_rate','mean_ratio','mean_gap'])

def grid():
    a=describe_paths(rd('E3_grid.csv.gz'))
    binary='contact entry active_deadline retained active_final'.split()
    t=desc(a,['lam','s0'],binary+['fraction','pulls','conditional_reward','cost'],binary).merge(rd('E3_thresholds.csv'),on='lam',validate='many_to_one')
    table(t,TAB/'E3_rates.csv')
    z=describe_paths(rd('E4_clock.csv.gz'))
    z['t_or_censored']=np.where(z.first_q>0,z.first_q,120000)
    table(desc(z,['d','clock'],binary+['fraction','pulls','conditional_reward','cost','shrink_integral','t_or_censored'],binary),TAB/'E4_rates.csv')
    pairs=[('on_pull','round'),('round_scaled','on_pull'),('on_pull_scaled','round')]
    table(pd.concat([contrast(z,['d'],'clock',pairs,y) for y in ['retained','shrink_integral','t_or_censored']]),TAB/'E4_contrasts.csv')

def crossing(x,p):
    if np.any(np.diff(p)<0.):
        p=isotonic_regression(p).x
    if p[0]>.5 or p[-1]<.5:
        return np.nan
    if np.any(p==.5):
        v=x[p==.5]
        return (v[-1]+v[0])/2.
    return np.interp(.5,p,x)

def depth():
    raw=rd('E5_depth.csv.gz')
    add=rd('E5_extension.csv.gz')
    a=pd.concat([raw,add],ignore_index=True)
    a['contact']=1.*(a.first_q>0)
    bounds=rd('E5_thresholds.csv')
    t=desc(a,['d','eta','grid_id','s0'],['contact'],['contact']).merge(bounds,on='d',validate='many_to_one')
    t['ratio']=t.s0/t.s_T
    table(t,TAB/'E5_rates.csv')
    rows=[]
    for (d,eta),q in a.groupby(['d','eta']):
        st=float(bounds.loc[bounds.d==d,'s_T'].iloc[0])
        for mode in (['planned','extended'] if d==2 else ['planned']):
            g=q[q.grid_id!=13] if mode=='extended' else q[q.grid_id<13]
            matrix=g.pivot(index='seed',columns='s0',values='contact')
            n=len(matrix)
            assert n==512 and not matrix.isna().any().any()
            x=matrix.columns.to_numpy()/st
            p=matrix.to_numpy()
            main=crossing(x,p.mean(0))
            # Paired rows preserve the full curve. Compress identical binary patterns.
            vals,counts=np.unique(p,axis=0,return_counts=True)
            boots=rng.multinomial(n,counts/n,size=B)@vals/n
            half=np.array([crossing(x,b) for b in boots])
            missing=np.isnan(half).sum()
            # Decline CI reporting if the original estimate is absent or appreciable
            # bootstrap mass is outside the data. Always save the count.
            lo,hi=np.nanquantile(half,[.025,.975]) if np.isfinite(main) and missing==0 else (np.nan,np.nan)
            rows.append([d,eta,mode,st,main,main*st,lo,hi,missing,B,p.mean(0).min(),p.mean(0).max()])
    table(rows,TAB/'E5_midpoints.csv','d eta support s_T ratio s50 ratio_lo ratio_hi unbracketed nboot min_rate max_rate'.split())

if __name__=='__main__':
    for fn in (unknown,dense,grid,depth):
        fn()
        print(fn.__name__,'complete',flush=True)
