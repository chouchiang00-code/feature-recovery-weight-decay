"""Offline checks of the revision. Does not download or need the ratings."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd

D=Path(__file__).resolve().parent
def frame(name):return pd.read_csv(D/'results'/f'{name}.csv',keep_default_na=False,na_values=[''])
def same(x,y,tol=1.e-9):np.testing.assert_allclose(x,y,rtol=tol,atol=tol)
def rows(x,arm):return x[x.arm==arm].sort_values('run')
def mean(x,arm,metric):return rows(x,arm)[metric].mean()

ratings=frame('jester_runs')
digits=frame('digits_runs')
fresh=frame('digits_followup')
changes=frame('unknown_runs')
forests=frame('contrasts')
assert len(ratings)==3*128*14 and len(digits)==256*12 and len(changes)==4096*8
assert len(fresh)==2*128*9
for table,keys in [(ratings,['mode','arm','run']),(digits,['arm','run']),
                   (changes,['arm','run']),(fresh,['split','arm','run'])]:
    assert not table.duplicated(keys).any()
assert not (ratings['mean'].abs()>10).any()
assert (ratings.shortfall>=0).all()
loo=[]
for mode,steps,ntrig in [('fixed',19181,116),('shuffle',19181,124),('second',18095,123)]:
    t=ratings[ratings['mode']==mode]
    same(t.shortfall,steps*(t.oracle-t['mean']),1e-8)
    base=rows(t,'monitor').first_alarm.to_numpy()
    assert sum(base>=0)==ntrig
    assert np.all((base==-1)|((base>=256)&(base<=9000)&(base%256==0)))
    for arm,sub in t.groupby('arm'):
        z=sub.sort_values('run')
        assert len(z)==128
        with np.load(D/'actions'/f'{mode}_{arm}.npz',allow_pickle=False) as log:
            act=log['action']
            assert act.shape==(steps,128) and act.min()>=0 and act.max()<8
            if arm not in ['linucb','random']:
                same(log['extra'],z.extra_eps,1e-6)
                same(log['coins'],z.random_draws)
            if arm in ['base','monitor','both','release','pause']:
                same(log['alarm'],base)
            if arm=='swapped':
                same(log['alarm'],base[np.arange(128)^1])
            if arm in ['monitor','both','monitor80','monitor98','swapped']:
                same(z.extra_eps,562.5*(log['alarm']>=0))
    same(rows(t,'monitor').extra_eps.to_numpy().reshape(-1,2).sum(1),
         rows(t,'swapped').extra_eps.to_numpy().reshape(-1,2).sum(1))
    print('PASS',mode,'14 x 128 action logs, costs, alarms, row-oracle identity')
for name,folder,table,bs in [('original','digits',digits,[0,1]),('followup','follow',fresh,[2,3])]:
    for b in bs:
        t=table[table.batch==b] if folder=='digits' else table[table.split==('ordered' if b==2 else 'reversed')]
        for arm in t.arm.unique():
            z=rows(t,arm)
            with np.load(D/folder/f'{b}_{arm}.npz',allow_pickle=False) as log:
                ok=log['ok']
                assert ok.shape==(5001,128)
                same(ok.mean(0),z.fraction)
                same(ok.all(0),z.all_states if b<2 else z.strict)
                same(ok[-1],z['last'])
                same(log['cum'],z.total if b<2 else z.reward)
                same(log['extra'],z.extra_u if b<2 else z.extra)
                if b<2:same(ok[::250].all(0),z.checks)
    print('PASS',name,'digits state masks, strict and final events, costs and rewards')
assert (rows(digits,'base').block_alarm==256).all()
assert sum(np.sum(np.load(D/'digits'/f'{i}_null.npz')['err_start']>=0) for i in range(2))==9
for mode in ['fixed','shuffle','second','digits']:
    x=digits if mode=='digits' else ratings[ratings['mode']==mode]
    v=x.pivot(index='run',columns='arm',values='fraction' if mode=='digits' else 'mean')
    for arm in ['base','release']+([] if mode=='digits' else ['swapped']):
        diff=(v.monitor-v[arm]).to_numpy()
        if arm=='swapped':diff=diff.reshape(-1,2).mean(axis=1)
        n=len(diff)
        loo.append(dict(mode=mode,comparator=arm,units=n,margin=diff.mean(),
            min_omit_one=(diff.sum()-diff.max())/(n-1),max_omit_one=(diff.sum()-diff.min())/(n-1)))
for r in forests.itertuples(index=False):
    x=digits if r.mode=='digits' else ratings[ratings['mode']==r.mode]
    w=x.pivot(index='run',columns='arm',values=r.metric)
    diff=(w[r.left]-w[r.right]).to_numpy()
    if 'swapped' in (r.left,r.right):diff=diff.reshape(-1,2).mean(axis=1)
    n=len(diff); assert n==r.units
    same([diff.mean(),diff.std(ddof=1)/np.sqrt(n)],[r.mean,r.se],1e-7)
    boot=np.random.default_rng(2026122703)
    ci=np.quantile(diff[boot.integers(n,size=(20000,n))].mean(1),[.025,.975])
    same(ci,[r.lo,r.hi],1.e-7)
print('PASS',len(forests),'paired contrasts, standard errors and bootstrap intervals')
b=rows(changes,'base')
assert sum((b.alarm>=0)&(b.alarm<b.onset))==122
assert sum(b.alarm<0)==7 and sum(rows(changes,'null').alarm>=0)==230
same(rows(changes,'error').cost.to_numpy().reshape(-1,2).sum(1),
     rows(changes,'swapped').cost.to_numpy().reshape(-1,2).sum(1))
for r in frame('unknown_contrasts').itertuples(index=False):
    diff=rows(changes,'error')[r.metric].to_numpy()-rows(changes,r.arm)[r.metric].to_numpy()
    if r.arm=='swapped':diff=diff.reshape(-1,2).mean(1)
    same([diff.mean(),diff.std(ddof=1)/np.sqrt(len(diff))],[r.error_minus,r.se],1e-7)
print('PASS hidden-change contrasts and alarms')
for name in ('Alarm','Field','Trajectories'):
    meta=json.loads((D/'results'/f'{name}.json').read_text())
    for key,h in meta['inputs_sha256'].items():
        assert hashlib.sha256((D/'results'/f'{key}.csv').read_bytes()).hexdigest()==h
print('PASS new plot inputs')
print('Leave-one-unit-out ranges for pulse minus comparator')
print(pd.DataFrame(loo).round(6).to_string(index=False))


