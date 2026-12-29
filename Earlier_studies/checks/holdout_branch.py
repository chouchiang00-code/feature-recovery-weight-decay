"""New independent paired histories, separate from the previous streams.
The analysis plan was written after seeing those streams, before drawing these.
"""
from checkpoint_audit import OUT,load,p,np,save
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from hashlib import sha256
from math import sqrt
from statistics import mean,stdev
import json
plan=json.loads((OUT/'holdout_plan.json').read_text(encoding='utf8'))
def trial(job):
    block,arm=job
    cfg=json.loads(load(0,'protocol.json').read_text())['environments']['branch']
    n=cfg['n'];w=cfg['width'];L=cfg['window'];E=cfg['duration'] if arm=='early' else L
    T=cfg['tail'];oracle=cfg['oracle']
    assert (n,L,cfg['duration'],T)==(plan['n_per_block'],plan['window'],plan['duration'],plan['follow'])
    seed=np.random.SeedSequence(plan['seed'],spawn_key=(block,p.ENVS.index('branch')))
    r0,r1,r2=map(np.random.default_rng,seed.spawn(3))
    nets=[p.Net(r0,n,w,1,-p.COST),p.Net(r0,n,w,1,p.M)]
    p.train_block(nets,r1,None,0,cfg['commit'],arm,True,cfg)
    initial=sha256(b''.join(x.tobytes() for net in nets for x in (net.W,net.v,net.b))).hexdigest()
    outcomes={k:np.zeros((T+1,n,4),bool) for k in plan['comparisons']}
    x=np.array([[-1.],[1.]])
    def evaluate():
        a,b,c,d=np.hstack([net.eval_set(x)>0 for net in nets]).T
        score=(a*(-.35+.085*d-1.935*c)+b*(-.35+.765*d-.215*c))/2
        z=np.column_stack((a,~b,c,~d))
        assert np.array_equal((score>=.9*oracle-1.e-12),~z.any(1))
        return z
    def callback(t):outcomes['common'][t-L]=evaluate()
    if arm=='early':
        step=nets[-1].update;count=0
        def second_step(*args):
            nonlocal count
            step(*args);count+=1
            if E<=count<=E+T:outcomes['withdrawal'][count-E]=evaluate()
        nets[-1].update=second_step
    p.CHECK=1
    _,_,cum,cost,charge=p.train_block(nets,r2,None,0,L+T,arm,False,cfg,callback)
    assert abs(charge-3900)<1e-6
    if arm=='late':outcomes['withdrawal']=outcomes['common']
    stream=sha256(json.dumps(r2.bit_generator.state,sort_keys=True).encode()).hexdigest()
    rows=[]
    for clock,q in outcomes.items():
        for i in range(n):
            z=q[:,i,:];bad=z.any(1);f=z[:,:2].any(1);s=z[:,2:].any(1)
            missed=not bad[::250].any() and bad.any()
            rec=dict(block=block,pair=block*n+i+1,clock=clock,arm=arm,
                  ok21=int(not bad[::250].any()),ok5001=int(not bad.any()),ok99=int(bad.sum()<=50),
                  final=int(not bad[-1]),bad=int(bad.sum()),time_fraction=1-bad.mean(),
                  first_only=int((f&~s).sum()),second_only=int((s&~f).sum()),both=int((s&f).sum()),
                  first_neg_only=int((z[:,0]&(~z[:,1:].any(axis=1))).sum()),
                  missed=int(missed),cum_reward=float(cum[i]),visit_cost=float(cost[i]))
            rows.append(rec)
    return initial,stream,rows
if __name__=='__main__':
    jobs=list(product(range(plan['blocks']),plan['arms']))
    with ProcessPoolExecutor(max_workers=4) as pool:out=list(pool.map(trial,jobs))
    for i in range(0,len(out),2):
        assert out[i][:2]==out[i+1][:2]
    assert len({item[0] for item in out})==plan['blocks']
    save('holdout_seeds.csv',[dict(block=i//2,initial_sha256=out[i][0],exogenous_end_sha256=out[i][1]) for i in range(0,len(out),2)])
    rows=[r for _,_,v in out for r in v]
    save('holdout_pairs.csv',rows)
    contrasts=[];failures=[]
    for clock in plan['comparisons']:
        g={a:sorted([r for r in rows if r['arm']==a and r['clock']==clock],key=lambda r:r['pair']) for a in plan['arms']}
        assert [r['pair'] for r in g['early']]==[r['pair'] for r in g['late']]==list(range(1,1025))
        for label in ('ok21','ok5001','ok99','final','time_fraction','cum_reward','visit_cost'):
            if label in ('cum_reward','visit_cost') and clock!='common':continue
            left,right=[[r[label] for r in g[a]] for a in plan['arms']]
            binary=label in ('ok21','ok5001','ok99','final')
            d=[y-x for x,y in zip(left,right)]
            contrasts.append(dict(clock=clock,metric=label,n=len(d),early=sum(left) if binary else '',
                       late=sum(right) if binary else '',early_mean=mean(left),late_mean=mean(right),
                       diff=mean(d),paired_se=stdev(d)/sqrt(len(d)),early_only=d.count(-1) if binary else '',
                       late_only=d.count(1) if binary else ''))
        for arm in plan['arms']:
            v=[r for r in g[arm] if r['missed']]
            failures.append(dict(clock=clock,arm=arm,n=len(v),**{k:sum(r[k] for r in v) for k in ('bad','first_only','second_only','both','first_neg_only')}))
    save('holdout_summary.csv',contrasts);save('holdout_missed.csv',failures)
    print('Complete:',len(rows),'paired arm-by-clock records')
