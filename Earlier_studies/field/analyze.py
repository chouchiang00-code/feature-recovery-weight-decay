"""Re-score from saved decisions, fixed empirical table, and paired history records."""
from pathlib import Path
import numpy as np
import pandas as pd
import jester
import digits
from get_jester import HERE, load
OUT=HERE/'results'
OUT.mkdir(exist_ok=True)
def write(frame,name):
    frame.to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g')
def summarize(df,group,metrics,name):
    arr=[]
    for key,p in df.groupby(group,sort=False):
        for k in metrics:
            x=p[k].to_numpy(dtype=float)
            assert np.isfinite(x).all()
            arr.append(dict(zip(group,key),metric=k,n=len(x),mean=x.mean(),sd=x.std(ddof=1),
                        se=x.std(ddof=1)/np.sqrt(len(x)),median=np.median(x),lo=x.min(),hi=x.max()))
    write(pd.DataFrame(arr),name)

def jscore():
    rows_out=[]
    curves=[]
    for mode in ('fixed','shuffle','second'):
        table=load(mode=='second')
        rows,cols,U,A,_,_=jester.design(mode)
        # Evaluation only. Do not pass this array to the policy.
        env=table[rows[:,:,None],cols[:,32:]]
        oracle=env.max(2)
        fixed=env.mean(0).max(1)
        rec={}
        for arm in jester.ARMS:
            with np.load(jester.LOG/f'{mode}_{arm}.npz',allow_pickle=False) as z:
                acts=z['action']
                assert acts.shape==(len(table),128) and acts.max()<8
                if arm=='random': assert np.array_equal(acts,A)
                vals=np.take_along_axis(env,acts[:,:,None],axis=2)[:,:,0]
                diff=oracle-vals
                assert diff.min()>=0
                cum=diff.cumsum(0)
                for ix in list(range(249,len(vals),250))+[len(vals)-1]:
                    curves.append(dict(mode=mode,arm=arm,t=ix+1,mean=cum[ix].mean(),
                        se=cum[ix].std(ddof=1)/np.sqrt(128)))
                neural=arm not in ('random','linucb')
                mon=arm in ('monitor','monitor80','monitor98','release','pause','both','swapped')
                alarm=z['alarm']
                if arm=='base': base=acts.copy()
                rec[arm]=alarm.copy()
                if mon:
                    until=np.where(alarm<0,len(vals),alarm)
                    for i,t in enumerate(until):assert np.array_equal(acts[:t,i],base[:t,i])
                    if arm in ('monitor','release','pause','both'):assert np.array_equal(alarm,rec['base'])
                    if arm=='swapped':assert np.array_equal(alarm,rec['base'][np.arange(128)^1])
                if neural:
                    amount=(alarm>=0)*562.5 if arm in ('monitor','monitor80','monitor98','both','swapped') else (562.5 if arm in ('early','uniform') else 0.)
                    assert np.allclose(z['extra'],amount,atol=1e-6)
                for i in range(128):
                    rows_out.append(dict(mode=mode,arm=arm,run=i,mean=vals[:,i].mean(),
                          oracle=oracle[:,i].mean(),best_fixed=fixed[i],
                          shortfall=cum[-1,i],tail=vals[12000:,i].mean(),
                          first_alarm=int(alarm[i]) if mon else -1,
                          extra_eps=round(z['extra'][i],6) if neural else np.nan,
                          random_draws=z['coins'][i] if neural else np.nan,
                          end_norm=z['norm'][i] if neural else np.nan,
                          largest_arm_share=np.bincount(acts[:,i],minlength=8).max()/len(vals)))
        del env
    df=pd.DataFrame(rows_out)
    write(df,'jester_runs')
    write(pd.DataFrame(curves),'jester_curve')
    summarize(df,['mode','arm'],['mean','oracle','best_fixed','shortfall','tail','largest_arm_share'],'jester_summary')
    print(df.groupby(['mode','arm'])[['mean','shortfall','extra_eps','tail','largest_arm_share']].mean().round(5))
    print(df.groupby(['mode','arm']).first_alarm.apply(lambda v:sum(v>=0)))
    print(df.groupby('mode')[['oracle','best_fixed']].mean())
    return df

def dscore():
    data=[]; trace=[]
    for batch in [0,1]:
        for arm in digits.ARMS:
            with np.load(digits.LOG/f'{batch}_{arm}.npz',allow_pickle=False) as d:
                if arm=='null':
                    print('null',batch,(d['err_start']>=0).sum())
                    continue
                ok=d['ok']
                assert ok.shape==(5001,128)
                tr=d['traces']
                assert tr.shape==(69,6,128)
                assert np.array_equal(ok[::250],tr[48:,2]>=.9-1e-12)
                if arm=='base':
                    base=d['start'].copy(); err=d['err_start'].copy()
                if arm in ('release','monitor','pause','both'): assert np.array_equal(base,d['start'])
                if arm.startswith('error'): assert np.array_equal(err,d['err_start'])
                for i in range(128):
                    data.append(dict(batch=batch,arm=arm,run=batch*128+i,fraction=ok[:,i].mean(),
                        all_states=int(ok[:,i].all()),checks=int(ok[::250,i].all()),last=int(ok[-1,i]),
                        total=d['cum'][i],pulls=d['pulls'][i],extra_u=round(d['extra'][i],7),
                        first=d['first'][i],block_alarm=d['start'][i],error_alarm=d['err_start'][i],
                        norm=tr[-1,0,i],half_gap=tr[-1,1,i],final_ratio=tr[-1,2,i],
                        fn=tr[-1,3,i],fp=tr[-1,4,i]))
                for t,vec in enumerate(tr):
                    for k,v in zip(['norm','half_gap','ratio','fn','fp','cum'],vec):
                        trace.append(dict(batch=batch,arm=arm,t=250*t,metric=k,mean=v.mean(),
                                  se=v.std(ddof=1)/np.sqrt(128)))
    df=pd.DataFrame(data)
    assert df.shape[0]==256*(len(digits.ARMS)-1)
    write(df,'digits_runs'); write(pd.DataFrame(trace),'digits_curve')
    summarize(df,['arm'],['fraction','all_states','checks','last','total','norm','half_gap','extra_u','pulls','fn','fp'],'digits_summary')
    print(df.groupby('arm')[['fraction','all_states','checks','last','total','norm','half_gap','extra_u','pulls','fn','fp']].mean().round(5).to_string())
    print(df.groupby('arm')['first'].agg([lambda x:sum(x>=0),lambda x:x[x>=0].median()]))
    for arm,key in [('base','block_alarm'),('base','error_alarm')]:
        z=df.loc[df.arm==arm,key]
        print(key,z.value_counts().head(),(z<0).sum(),((z>=0)&(z<5000)).sum(),z[z>=5000].median())
    old=pd.read_csv(HERE.parent/'checks/checkpoint_pairs.csv')
    old['fraction']=1-old.bad_steps/5001
    summarize(old,['env','arm'],['fraction','last','hold21','hold5001','cum_reward'],'transfer')
    print(old.groupby(['env','arm']).fraction.mean().unstack())
    return df

def contrasts(df,mode,metric,pairs,out):
    pivot=df.pivot(index='run',columns='arm',values=metric).sort_index()
    assert not pivot.isna().any().any()
    for a,b in pairs:
        diff=(pivot[a]-pivot[b]).to_numpy()
        if 'swapped' in [a,b]:diff=diff.reshape(-1,2).mean(axis=1)
        n=len(diff)
        rng=np.random.default_rng(2026122703)
        m=diff[rng.integers(n,size=(20000,n))].mean(1)
        lo,hi=np.quantile(m,[.025,.975])
        out.append(dict(mode=mode,metric=metric,left=a,right=b,units=n,mean=diff.mean(),
                   se=diff.std(ddof=1)/np.sqrt(n),lo=lo,hi=hi,positive=int(sum(diff>0)),negative=int(sum(diff<0)),
                   equal=int(sum(diff==0))))
def compare(j,d):
    out=[]
    pre=[('monitor',k) for k in ('base','release','pause','early','uniform','off','lower','both')]
    if j is not None:
        for mode,p in j.groupby('mode'):
            contrasts(p,mode,'mean',pre+[('monitor','swapped'),('linucb','monitor'),('off','base'),('lower','base'),
                     ('release','base'),('both','release'),('monitor80','base'),('monitor98','base')],out)
    if d is not None:
        for m in ['fraction','total','half_gap','norm']:
            contrasts(d,'digits',m,pre+[('off','uniform'),('off','early'),('error','error_release'),
               ('error','early'),('error','base'),('release','base'),('both','release'),('lower','off')],out)
    frame=pd.DataFrame(out)
    write(frame,'contrasts')
    print(frame[frame.metric.isin(['mean','fraction'])].round(5).to_string(index=False))
if __name__=='__main__':
    import sys
    j=None if 'digits' in sys.argv else jscore()
    d=None if 'jester' in sys.argv else dscore()
    compare(j,d)
