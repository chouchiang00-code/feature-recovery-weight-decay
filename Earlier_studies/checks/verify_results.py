"""Verify history-level outcomes, stage policies, uncertainty and budget accounting."""
from pathlib import Path
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from math import isclose, sqrt, erf, floor, ceil
from statistics import mean, stdev, median
import csv, json
A = Path(__file__).resolve().parent
R = A.parent
if not __debug__:
    raise RuntimeError('Run Python without -O to enable assertions')
records=[]
def show(line):
    records.append(line)
    print(line)
def get(name):
    return (A/name).read_text(encoding='utf-8-sig')
def read(name, n=None):
    with (A/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        data=list(csv.DictReader(f))
    if n is not None:
        assert len(data)==n,(name,len(data),n)
    return data
def groups(rows, keys):
    z=defaultdict(list)
    for r in rows: z[tuple(r[k] for k in keys.split())].append(r)
    return z
def same(x,y,err=1.e-9):
    assert isclose(float(x),float(y),rel_tol=err,abs_tol=err),(x,y)
def vals(z,k,fn=int):
    return [fn(r[k]) for r in z]
def se(d):
    return stdev(d)/sqrt(len(d))
def wk(r,h,n,fields='low high'):
    p=h/n; t=1.959963984540054; g=1+t*t/n
    m=(p+t*t/(2*n))/g
    e=t/g*sqrt((p*(1-p)+t*t/(4*n))/n)
    a,b=fields.split()
    same(r[a],m-e)
    same(r[b],m+e)
def pct(v):
    return str((Decimal(str(v))*100).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP))+'%'
# Independent summaries of the checkpoint data.
ck=groups(read('checkpoint_pairs',8320),'env batch arm')
def key(r): return r['env'],r['batch'],r['arm']
def total(group,k):return sum(vals(group,k))
assert len(ck)==50
for r in read('checkpoint_summary',50):
    v=ck[key(r)]
    assert len(v)==int(r['n'])==len(set(vals(v,'pair')))
    for k,b in [('hold21','hold21'),('hold5001','hold5001'),('final','last'),('own_end_21','success_after_own_end_21'),('own_end_5001','success_after_own_end_all')]:
        assert total(v,b)==int(r[k])
    for k,b in [('visit_cost','visit_cost_unscaled'),('cumulative_reward','cum_reward')]:same(mean(vals(v,b,float)),r[k])
    assert all(int(z['hold5001'])==(int(z['bad_steps'])==0) and int(z['hold5001'])<=int(z['hold21'])<=int(z['last']) for z in v)
    assert all(int(z['success_after_own_end_all'])<=int(z['success_after_own_end_21']) for z in v)
    assert int(r['hold5001'])<=int(r['hold501'])<=int(r['hold101'])<=int(r['hold21'])
    if key(r) in [('branch','0','early'),('branch','0','late')]:
        assert [int(r[k]) for k in ('hold21','hold101','hold501','hold5001')]==([54,1,0,0] if r['arm']=='early' else [94,49,8,4])
for r in read('intermittency',50):
    v=ck[key(r)]
    lost=[int(t['bad_steps']) for t in v if t['hold21']=='1' and t['hold5001']=='0']
    assert len(lost)==int(r['lost'])
    if lost:same(median(lost),r['median_bad_lost'])
    same(1-mean(vals(v,'bad_steps'))/5001,r['mean_fraction_ok'])
def paired(env,batch,a,b,k):
    x,y=[{t['pair']:float(t[k]) for t in ck[env,batch,arm]} for arm in [a,b]]
    assert set(x)==set(y)
    return [x[i]-y[i] for i in x]
for r in read('contrasts',160):
    d=paired(r['env'],r['batch'],r['arm_a'],r['arm_b'],r['metric'])
    same(mean(d),r['diff'])
    same(se(d),r['se'])
    if r['a_only']:
        same(sum(e>0 for e in d),r['a_only'])
        same(sum(e<0 for e in d),r['b_only'])
for i,expected in enumerate([[54,94,0,4,96,94,6,4,117,108],[39,95,0,6,91,95,2,6,105,111]]):
    assert [total(ck['branch',str(i),arm],k) for k in ['hold21','hold5001','success_after_own_end_21','success_after_own_end_all','last'] for arm in ['early','late']]==expected
    d=paired('branch',str(i),'early','late','cum_reward')
    assert [round(mean(d),2),round(se(d),2)]==[[4694.30,139.92],[4196.14,187.42]][i]
show('PASS  Checkpoints: 8,320 histories by arm, 50 summaries, 160 paired differences and SEs')
dec=groups(read('decay_pairs',2048),'width arm')
for r in read('decay_summary',8):
    v=dec[r['width'],r['arm']]
    assert len(v)==256
    assert total(v,'hold')==int(r['hold'])==(256 if r['arm'] in ['rate_weighted_round','pull_only'] else 0)
    same(mean(vals(v,'total_decay',float)),r['mean_decay']);same(mean(vals(v,'pulls')),r['mean_pulls'])
for (q,),v in groups(read('calibration',36),'p').items():
    rates=[]
    for r in v:
        h,n=int(r['held']),int(r['n'])
        wk(r,h,n,'lo hi')
        same(r['observed'],h/n);same(r['difference'],h/n-float(q))
        rates.append(h/n)
        assert (float(r['lo'])<=float(q)<=float(r['hi']))==(r['contains']=='True')
    nc=sum(r['contains']=='True' for r in v)
    assert nc=={'0.1':7,'0.5':8,'0.9':15}[q]
    show('PASS  Nominal '+q+', cells '+str(len(v))+', range '+pct(min(rates))+' to '+pct(max(rates))+', Wilson coverage count '+str(nc))
ne=groups(read('nested_errors',96),'eta')
assert sum(round(float(t['rate'])*512) for v in ne.values() for t in v if float(t['omega'])==1)==4616
for r in read('nested_reference',3):
    v=ne[r['eta'],]
    assert len(v)==32
    for t in v:
        same(float(t['p']),.5*(1+erf((float(t['z'])-float(t['omega']))/sqrt(2))))
        same(abs(float(t['rate'])-float(t['p'])),t['abs_error'])
    same(mean(vals(v,'abs_error',float)),r['observed_mae']);same(max(vals(v,'abs_error',float)),r['observed_max'])
show('PASS  Decay controls, calibration intervals, nested deadline totals and errors')

for r in read('transverse_scales',4):
    same(float(r['sd'])**2*float(r['gamma'])**2,sum(float(r[k]) for k in ('vb','vs','cross')))
    same(float(r['sd_no_cross'])**2*float(r['gamma'])**2,sum(float(r[k]) for k in ('vb','vs')))
def check_event(firsts,holds,N):
    assert all(t==-1 or 0<=t<=N for t in firsts)
    assert all(x in (0,1) and x<=(t>=0) for x,t in zip(holds,firsts))
    return sum(t>=0 for t in firsts),sum(holds)
def diffcheck(r,holds,base,col):
    dif=[x-y for x,y in zip(holds,base)]
    same(mean(dif),r[col]);same(se(dif),r['paired_se'])
tr=groups(read('transverse_pairs',65536),'case eta p')
assert len(tr)==16

for r in read('transverse_summary',64):
    k=r['case'],r['eta'],r['p']; v=tr[k]; arm=r['arm']
    assert int(r['n'])==len(v)==len(set(vals(v,'pair')))==4096
    N=int(r['window']);K=int(r['steps']);eta=float(r['eta'])
    firsts=vals(v,arm+'_first');holds=vals(v,arm+'_hold')
    e,h=check_event(firsts,holds,N)
    assert (e,h)==(int(r['hit']),int(r['held']))
    same(h/len(v),r['probability'])
    same(float(r['charge_limit']),eta*.09375*K)
    diffcheck(r,holds,vals(v,'fixed_hold'),'difference')
    assert max(vals(v,'wait_steps'))+K<=N
    if arm=='stop_on_entry':
        same(r['charge_mean'],mean(min(K,t) if t>=0 else K for t in firsts)*eta*.09375)
    else: same(r['charge_mean'],r['charge_limit'])
    if arm=='pause_if_ahead':
        assert sum(x>0 for x in vals(v,'wait_steps'))==int(r['paused'])


del tr
show('PASS  Transverse crossing: covariance, 65,536 paired histories, all 64 cells and budgets')
sl=groups(read('slack_paths',16384),'cell')
assert len(sl)==8
slrows=defaultdict(dict)
for r in read('slack_summary',40):
    v=sl[r['cell'],]; arm=r['arm'];eta=float(r['eta'])
    n=len(v)
    assert n==len(set(vals(v,'pair')))==int(r['n'])==2048
    K=int(r['K']);N=int(r['deadline'])
    assert K<N and max(vals(v,'delay'))+K<=N
    same(float(r['omega_x'])/2,r['omega_l'])
    same(.5*(1+erf((float(r['z'])-float(r['omega_x']))/sqrt(2))),r['target'])
    holds=vals(v,arm+'_hold');firsts=vals(v,arm+'_first')
    e,h=check_event(firsts,holds,N)
    assert (e,h)==(int(r['entry']),int(r['hold']))
    same(h/n,r['rate']);wk(r,h,n)
    diffcheck(r,holds,vals(v,'release_hold'),'diff_vs_release')
    charges=vals(v,arm+'_charge',float)
    limit=(N if arm=='higher_budget' else K)
    same(limit*eta*.09375,r['max_charge'])
    assert max(charges)<=float(r['max_charge'])+1.e-8
    same(mean(charges),r['realized_mean_charge'])
    for t,c in zip(firsts,charges):
        duration=min(limit,t+ceil(eta**(-.75))) if t>=0 and arm in ('higher_budget','release') else limit
        same(c,duration*eta*.09375)
    slrows[r['cell']][arm]=r
for cell,arms in slrows.items():
    r=arms['release']
    assert len(arms)==5
    assert abs(int(r['hold'])-int(arms['fixed']['hold']))<=5
del sl
mid=groups(read('midpoint_paths',98304),'cell')
for r in read('midpoint_summary',6):
    v=mid[r['cell'],]
    assert int(r['n'])==len(v)==len(set((z['row'],z['batch']) for z in v))==16384
    N=int(r['deadline']);K=int(r['K'])
    assert K<N
    e,h=check_event(vals(v,'first'),vals(v,'hold'),N)
    assert e==int(r['hit']) and h==int(r['hold']) and int(r['cap_hit'])==sum(0<=t<=K for t in vals(v,'first'))
    same(r['rate'],h/len(v));wk(r,h,len(v))
del mid
show('PASS  Critical window: first passage, hold, pathwise costs, paired SEs, 46 cells and 114,688 histories')
w=json.loads(get('witnesses.json'))
assert w['T1']['tested']==200 and w['T2']['tested']==21 and max(w[k]['max_abs_error'] for k in ('T1','T2'))<3e-11
assert max(vals(read('product_hessian',21),'max_abs_error',float))<3e-11
assert [int(r['admissible_mixture']) for r in read('width_face',8)[:4]]==[1,1,1,0]
assert w['atom']['entry_bound']+w['atom']['envelope_error']<.5
assert w['parity']['risk_witness']<w['parity']['risk_zero'] and w['parity']['qmax']<0
same(100*(w['moving']['Bfixed']/w['moving']['B']-1),w['moving']['percent_over'])
show('PASS  Numerical Hessian checks and witnesses for the equality, moving boundary, parity and first-passage cases')


# An exact test of the two-stage evaluator and both observation clocks.
pol=read('stage_policies',16)
assert len(set(tuple(r[z] for z in ('first_neg','first_pos','second_neg','second_pos')) for r in pol))==16
for r in pol:
    a,b,c,d=(int(r[k]) for k in ('first_neg','first_pos','second_neg','second_pos'))
    # Integer payoff in units of 1/2000.
    raw=a*(-350+85*d-1935*c)+b*(-350+765*d-215*c)
    same(r['value'],raw/2000)
    same(r['ratio'],raw/415)
    assert int(r['passes'])==(raw*10>=415*9)
assert sum(vals(pol,'passes'))==1 and vals(pol,'value',float)[:3]==[.2075,.1,.075]
stage=groups(read('stage_breakdown',1024),'batch clock arm')
assert len(stage)==8
for (i,clock,arm),v in stage.items():
    assert len(v)==128 and set(vals(v,'pair'))==set(range(1,129))
    prev={r['pair']:r for r in ck['branch',i,arm]}
    for r in v:
        ref=prev[r['pair']]
        bad=int(r['bad'])
        assert 0<=int(r['max_run'])<=bad<=5001 and int(r['ok5001'])==(bad==0)
        assert int(r['episodes'])<=bad and int(r['episodes'])*int(r['max_run'])>=bad
        assert bad==sum(int(r[c]) for c in ('first_only','second_only','both'))
        if clock=='common':
            assert bad==int(ref['bad_steps']) and r['ok21']==ref['hold21'] and r['ok5001']==ref['hold5001']
        else:
            assert r['ok21']==ref['success_after_own_end_21'] and r['ok5001']==ref['success_after_own_end_all']
        if (clock=='withdrawal' or arm=='late') and r['ok21']=='1':
            assert int(r['first_neg'])==bad and all(r[k]=='0' for k in ['first_pos','both','second_neg','second_pos'])
for t in read('stage_summary',16):
    i,clock,arm=(t[k] for k in ('batch','clock','arm'))
    v=stage[i,clock,arm]
    if t['sample']=='missed':v=[r for r in v if r['ok21']=='1' and r['ok5001']=='0']
    assert int(t['n'])==len(v)
    for k in ['bad','ok21','ok5001','first_only','second_only','both','first_neg','first_pos','second_neg','second_pos']:
        assert total(v,k)==int(t[k])
    same(median(vals(v,'max_run')),t['median_longest']);same(median(vals(v,'episodes')),t['median_episodes'])
    if clock=='withdrawal' and t['sample']=='missed' and arm=='early':
        assert int(t['bad'])==[3678,3624][int(i)]
for t in read('stage_time_fraction',32):
    key0=t['batch'],t['clock']
    def met(arm):
        data=sorted(stage[(*key0,arm)],key=lambda z:int(z['pair']))
        return [(1-k/5001 if t['required']=='mean' else int(k<=int(t['max_bad']))) for k in vals(data,'bad')]
    early,late=met('early'),met('late')
    d=[l-e for l,e in zip(late,early)]
    same(t['diff'],mean(d));same(t['paired_se'],se(d))
    same(t['early'],mean(early));same(t['late'],mean(late))
    if t['required']=='0.99' and t['clock']=='withdrawal':
        assert (sum(early),sum(late))==[(80,74),(71,79)][int(t['batch'])]
show('PASS  All 16 policies, 512 training histories with two clocks, 16 error summaries, 32 comparisons')


# New, separately seeded paired validation sample.
plan=json.loads(get('holdout_plan.json'))
assert plan['seed']==20261218113 and plan['blocks']*plan['n_per_block']==1024
assert len({r['initial_sha256'] for r in read('holdout_seeds',8)})==8
ho=groups(read('holdout_pairs',4096),'clock arm')
for (clock,arm),v in ho.items():
    assert sorted(vals(v,'pair'))==list(range(1,1025))
    v.sort(key=lambda r:int(r['pair']))
    for r in v:
        b=int(r['bad'])
        assert b==int(r['first_only'])+int(r['second_only'])+int(r['both'])
        assert int(r['ok5001'])==(b==0)
        assert int(r['ok99'])==(b<=50)
        assert int(r['missed'])==(r['ok21']=='1' and b>0)
        same(r['time_fraction'],1-b/5001)
        assert int(r['first_neg_only'])<=int(r['first_only'])
        if arm=='late':
            assert all(r[k]==ho['common','late'][int(r['pair'])-1][k] for k in ('ok21','ok5001','bad','ok99','final'))
for t in read('holdout_summary',12):
    k=t['metric'];clock=t['clock']
    a,b=[vals(ho[clock,x],k,float) for x in ('early','late')]
    d=[x-y for x,y in zip(b,a)]
    same(mean(a),t['early_mean']);same(mean(b),t['late_mean'])
    same(mean(d),t['diff']);same(se(d),t['paired_se'])
    if t['early']:
        same(sum(a),t['early']);same(sum(b),t['late'])
        same(d.count(-1),t['early_only']);same(d.count(1),t['late_only'])
for t in read('holdout_missed',4):
    v=[x for x in ho[t['clock'],t['arm']] if x['missed']=='1']
    assert len(v)==int(t['n'])
    for k in ('bad','first_only','second_only','both','first_neg_only'):
        assert total(v,k)==int(t[k])
    if t['arm']=='late':
        assert total(v,'bad')==26631 and total(v,'first_neg_only')==26386
show('PASS  New branch validation: 1,024 paired runs in eight blocks, 4,096 records, 12 paired summaries and four diagnostics')
