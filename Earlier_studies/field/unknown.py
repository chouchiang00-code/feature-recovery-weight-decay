"""Supplementary latent change experiment. Costs are eta times the excess u."""
import numpy as np
import pandas as pd
from rule import ErrorAlarm
from pathlib import Path
HERE=Path(__file__).resolve().parent
N=4096
m,g,eta,u,cap,sd=-.65,1.5,.01,.00625,.10,.50
def run(name):
    rng=np.random.default_rng(2026122704)
    change=rng.integers(5000,11001,size=N)
    b=np.full(N,m); s=np.full(N,.08)
    alarm=ErrorAlarm(N)
    count=np.zeros(N,int); total=np.zeros(N); cost=np.zeros(N)
    for t in range(22000):
        start=alarm.start
        if name=='swapped':
            # Use consistent partner times from the common pre-alarm dynamics.
            start=swapped
        if name=='early': start=5000
        if name=='known': start=change
        active=(start>=0)&(t>=start)
        pulse=active&(t<start+3000)
        rate=u
        if name in ('error','swapped','early','known'):
            rate=np.where(pulse,cap,u)
        elif name=='uniform' and 5000<=t<17000: rate=u+(cap-u)/4
        decay=np.where(active,.001,.01) if name=='release' else .01
        cost+=eta*(rate-u)
        x=2*(rng.random(N)<.5)-1
        coin=rng.random(N)
        noise=rng.standard_normal(N)*sd
        switched=(t>=change)&(name!='null')
        mu=m+switched*g*x
        q=b+s*s*x
        take=coin<np.where(q>0,1-rate,rate)
        e=mu+noise-q
        total+=switched*mu*take
        if name in ('error','release','base','null'): alarm.add(t+1,take,e)
        b+=eta*take*e
        s*=1+eta*(take*e*x-decay)
        if t+1>=17000: count+=np.abs(b)<s*s
    assert np.isfinite(s).all() and np.isfinite(b).all() and np.max(cost)<2.8125001
    return pd.DataFrame(dict(run=np.arange(N),arm=name,onset=change,alarm=alarm.start,
                              cost=cost,reward=total,fraction=count/5001,strict=(count==5001).astype(int)))
if __name__=='__main__':
    base=run('base')
    swapped=base.alarm.to_numpy()[np.arange(N)^1]
    arms=['error','swapped','release','early','uniform','known','null']
    df=pd.concat([base]+[run(k) for k in arms],ignore_index=True)
    df.loc[df.arm=='swapped','alarm']=swapped
    for k in ('error','release'): assert np.array_equal(df[df.arm==k].alarm,base.alarm)
    assert abs(df[df.arm=='error'].cost.sum()-df[df.arm=='swapped'].cost.sum())<1e-7
    assert (df[df.arm=='null'].query('alarm>=0').alarm<=14000).all()
    print(df.groupby('arm')[['cost','reward','fraction','strict']].mean())
    print('early, late, missed, null',sum((base.alarm>=0)&(base.alarm<base.onset)),
          sum(base.alarm>=base.onset),sum(base.alarm<0),sum(df[df.arm=='null'].alarm>=0))
    out=HERE/'results';out.mkdir(exist_ok=True)
    df.loc[df.arm=='null',['fraction','strict','reward']]=np.nan
    df.to_csv(out/'unknown_runs.csv',index=False,float_format='%.12g')
    target=df[df.arm!='null']
    comp=[]
    for metric in ('fraction','strict','reward','cost'):
        w=target.pivot(index='run',columns='arm',values=metric)
        for arm in w.columns:
            if arm=='error':continue
            delta=(w.error-w[arm]).to_numpy()
            if arm=='swapped':delta=delta.reshape(-1,2).mean(1)
            comp.append(dict(metric=metric,arm=arm,error_minus=delta.mean(),se=delta.std(ddof=1)/np.sqrt(len(delta))))
    print(pd.DataFrame(comp)[:6])
    pd.DataFrame(comp).to_csv(out/'unknown_contrasts.csv',index=False,float_format='%.12g')
