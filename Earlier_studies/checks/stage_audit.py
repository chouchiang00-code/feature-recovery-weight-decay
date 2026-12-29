"""Decompose discrepancies between checkpoint retention and the full window.
All branch training is the unchanged author's implementation. Evaluate its
four greedy decisions after each update and match the earlier rescoring.
Use exact fractions to enumerate all sandbox policies. No training feedback.
"""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from statistics import mean,stdev,median
from math import sqrt
import csv,json,hashlib
from checkpoint_audit import OUT,load,p,np,save

def enumerate_returns():
    rows=[]
    for a,b,c,d in product((0,1),repeat=4):
        s=sum(t*(-F(35,100)+q*d*F(85,100)-(1-q)*c*F(215,100))
              for t,q in [(a,F(1,10)),(b,F(9,10))])/2
        rows.append(dict(first_neg=a,first_pos=b,second_neg=c,second_pos=d,
                         value=float(s),ratio=float(s/F(83,400)),passes=int(s>=F(9,10)*F(83,400))))
    rows.sort(key=lambda r:-r['value'])
    assert rows[0]['value']==.2075 and rows[1]['value']==.1000
    assert sum(r['passes'] for r in rows)==1
    return rows

def trial(job):
    batch,arm=job
    cfg=json.loads(load(batch,'protocol.json').read_text())['environments']['branch']
    n=cfg['n'];w=cfg['width'];length=cfg['window'];end=cfg['duration'] if arm=='early' else length
    tail=cfg['tail']
    seed=np.random.SeedSequence(json.loads(load(batch,'protocol.json').read_text())['seed'],
                                spawn_key=(p.ENVS.index('branch'),))
    r0,r1,r2=map(np.random.default_rng,seed.spawn(3))
    nets=[p.Net(r0,n,w,1,-p.COST),p.Net(r0,n,w,1,p.M)]
    p.train_block(nets,r1,None,0,cfg['commit'],arm,True,cfg)
    assert hashlib.sha256(b''.join(x.tobytes() for net in nets for x in (net.W,net.v,net.b))).hexdigest()==cfg['state_sha256']
    outcomes={k:np.zeros((tail+1,n,4),bool) for k in ('common','withdrawal')}
    x=np.array([[-1.],[1.]])
    def inspect():
        return np.hstack([net.eval_set(x)>0 for net in nets])!=[False,True,False,True]
    def at_common(t):
        outcomes['common'][t-length]=inspect()
    if arm=='early':
        step=nets[-1].update
        count=0
        def second_step(*args):
            nonlocal count
            step(*args);count+=1
            if end<=count<=end+tail:
                outcomes['withdrawal'][count-end]=inspect()
        nets[-1].update=second_step
    p.CHECK=1
    *_,cum,cost,charge=p.train_block(nets,r2,None,0,length+tail,arm,False,cfg,at_common)
    if arm=='late': outcomes['withdrawal']=outcomes['common']
    with (OUT/'checkpoint_pairs.csv').open(encoding='utf-8') as h:
        base={int(r['pair']):r for r in csv.DictReader(h) if r['env']=='branch' and int(r['batch'])==batch and r['arm']==arm}
    data=[]
    for clock,q in outcomes.items():
        for i in range(n):
            ref=base[i+1]
            assert abs(cum[i]-float(ref['cum_reward']))<1e-8
            z=q[:,i,:]
            f=z[:,:2].any(axis=1); s=z[:,2:].any(axis=1)
            bad=f|s
            assert int(not bad.any())==int(ref['hold5001' if clock=='common' else 'success_after_own_end_all'])
            assert int(not bad[::250].any())==int(ref['hold21' if clock=='common' else 'success_after_own_end_21'])
            if clock=='common': assert int(bad.sum())==int(ref['bad_steps'])
            idx=np.flatnonzero(np.diff(np.r_[0,bad.astype(int),0]))
            dur=idx[1::2]-idx[::2]
            data.append(dict(batch=batch,clock=clock,arm=arm,pair=i+1,ok21=int(not bad[::250].any()),
                ok5001=int(not bad.any()),bad=int(bad.sum()),first_only=int((f&~s).sum()),
                second_only=int((s&~f).sum()),both=int((s&f).sum()),
                first_neg=int(z[:,0].sum()),first_pos=int(z[:,1].sum()),
                second_neg=int(z[:,2].sum()),second_pos=int(z[:,3].sum()),
                episodes=len(dur),max_run=int(max(dur,default=0)),first_failure=int(idx[0]) if len(idx) else -1))
    return data

def aggregate(data):
    main=[];paired=[]
    for batch,clock in product([0,1],['common','withdrawal']):
        both={}
        for arm in ['early','late']:
            sub=[r for r in data if (r['batch'],r['clock'],r['arm'])==(batch,clock,arm)]
            assert len(sub)==128
            both[arm]=sub
            for sample in ('all','missed'):
                v=sub if sample=='all' else [r for r in sub if r['ok21'] and not r['ok5001']]
                a=dict(batch=batch,clock=clock,arm=arm,sample=sample,n=len(v))
                for k in ['ok21','ok5001','bad','first_only','second_only','both','first_neg','first_pos','second_neg','second_pos']:
                    a[k]=sum(r[k] for r in v)
                a.update(median_episodes=median(r['episodes'] for r in v),
                         median_longest=median(r['max_run'] for r in v),
                         max_longest=max(r['max_run'] for r in v),
                         mean_fraction=1-a['bad']/len(v)/5001)
                main.append(a)
        for prop in (1,.999,.995,.99,.98,.95,.90,0):
            cutoff=int(5001*(1-prop)+1e-8)
            def numbers(arm):
                return [(1-r['bad']/5001 if prop==0 else int(r['bad']<=cutoff)) for r in both[arm]]
            early=numbers('early');late=numbers('late')
            d=[l-e for e,l in zip(early,late)]
            paired.append(dict(batch=batch,clock=clock,required=prop or 'mean',max_bad=cutoff if prop else '',
                               early=mean(early),late=mean(late),diff=mean(d),paired_se=stdev(d)/sqrt(len(d))))
    save('stage_summary.csv',main)
    save('stage_time_fraction.csv',paired)
if __name__=='__main__':
    save('stage_policies.csv',enumerate_returns())
    with ProcessPoolExecutor(max_workers=4) as pool:
        work=list(pool.map(trial,product([0,1],['early','late'])))
    data=[r for v in work for r in v]
    save('stage_breakdown.csv',data)
    aggregate(data)
    print('Exact policy enumeration, returns, checkpoint and full-window outcomes matched, rows',len(data))
