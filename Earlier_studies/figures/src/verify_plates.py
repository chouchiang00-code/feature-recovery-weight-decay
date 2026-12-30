"""Independent consistency tests for the eleven figure layouts and quantitative summaries."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import norm

root=Path(__file__).resolve().parents[2]
der=root/'figures'/'derived'
res=root/'field'/'results'
ctrl=root/'checks'
def csv(folder,name):
    return pd.read_csv(folder/(name+'.csv'), float_precision='round_trip',keep_default_na=False,na_values=[''])
def same(a,b,eps=2e-9):
    np.testing.assert_allclose(a,b,atol=eps,rtol=0)
def wilson(values,counts,lo,hi):
    z=norm.ppf(.975)
    a=z*z/counts
    mid=(values+.5*a)/(1+a)
    radius=z*np.sqrt((values*(1-values)+.25*a)/counts)/(1+a)
    same(mid-radius,lo)
    same(mid+radius,hi)
def layout():
    check=root/'figures'/'review'/'checks'
    files=[check/'Threshold_canvas.json',check/'PulseFlow_canvas.json']+[check/f'Fig{i}_canvas.json' for i in range(1,7)]+[res/f'{n}.json' for n in ('Alarm','Field','Trajectories')]
    value_files=set(); labels=set()
    sources=set()
    for file in files:
        info=json.loads(file.read_text(encoding='utf-8'))
        data=info.get('source_files_sha256',info['inputs_sha256'])
        assert len(data)>=2
        for n,value in data.items():
            assert hashlib.sha256((root/n).read_bytes()).hexdigest()==value,n
            sources.add(n)
        labels.add(info['article'])
        width=160.87 if info['article'] in ('Fig1','Fig3') else 130.74
        assert abs(info['width_mm']-width)<.1
        if info['article'] in ('Fig1','Fig3'):
            assert hashlib.sha256((root/info['source']).read_bytes()).hexdigest()==info['source_sha256']
            assert (root/info['source']).read_bytes()==(root.parent/'Figures'/(info['article']+'.pdf')).read_bytes()
        assert (root/info['source']).read_bytes().startswith(b'%PDF')
        for n,d in info['value_files'].items():
            f=root/n
            assert f.stem.startswith(info['article']+'_') and f not in value_files
            value_files.add(f)
            assert hashlib.sha256(f.read_bytes()).hexdigest()==d['sha256'],n
            assert len(pd.read_csv(f))==d['rows'],n
        assert info['min_text_pt']>=7.99 and not info['spill'] and not info['check_text_pairs'],file
    assert labels=={'Fig'+str(i) for i in range(1,7)} | {'FigS'+str(i) for i in range(1,6)}
    assert value_files==set((root/'figures/data').glob('*.csv')) and len(value_files)==27
    print('PASS 11 layouts, 27 numeric exports and all figure inputs from',len(sources),'files')
def controlled():
    a=csv(ctrl,'calibration')
    assert len(a)==36 and sum(a.p==.9)==16
    same(a.observed,a.held/a.n)
    wilson(a.observed,a.n,a.lo,a.hi)
    m=csv(der,'policy_retention')
    same(m.pulse,m.pulse_n/m.n);same(m.uniform,m.uniform_n/m.n)
    same(m.net_pp,100*(m.pulse-m.uniform))
    same(m.se_pp,100*np.sqrt(((m.only_A+m.only_B)/m.n-(m.net_pp/100)**2)/(m.n-1)))
    wilson(m.pulse,m.n,m.pulse_lo,m.pulse_hi)
    e=csv(der,'entry_ecdf')
    for r in csv(der,'entry_deadlines').itertuples():
        q=e[(e.eta==r.eta)&(e.bias==r.bias)]
        assert len(q)==1024
        same((q.time-r.t_star)/(np.sqrt(r.eta)*r.sd),q.z)
        same(r.pred_q90,r.t_star+norm.ppf(.9)*r.sd*np.sqrt(r.eta))
        times=np.rint(q.time/r.eta)
        assert sum(times<=np.floor(r.pred_q90/r.eta))==r.at90_n
        wilson(r.at90,r.n,r.at90_lo,r.at90_hi)
    m=csv(der,'critical_frequencies')
    assert len(m)==96 and int(m.n.min())==512
    same(m.limit,ndtr(m.z-m.omega))
    same(100*(m.entry_n/m.n-m.limit),m.error_pp)
    wilson(m.entry,m.n,m.entry_lo,m.entry_hi)
    r=csv(ctrl,'midpoint_summary')
    assert len(r)==6 and r.n.sum()==98304
    same(r.hold/r.n,r.rate);wilson(r.rate,r.n,r.low,r.high)
    print('PASS calibration, paired gains, entry times, 96 critical errors and 6 midpoint intervals')
def transfer():
    h=csv(ctrl,'holdout_pairs')
    same(h.time_fraction,1-h.bad/5001)
    same(h.ok99,(h.bad<=50).astype(int))
    s=csv(ctrl,'holdout_summary')
    assert len(h)==4096
    for r in s.itertuples():
        if r.metric not in ('ok5001','ok21','ok99','time_fraction','final'):continue
        x=h[h.clock==r.clock].pivot(index=['block','pair'],columns='arm',values=r.metric)
        assert len(x)==r.n==1024 and not x.isna().any().any()
        diff=x.late-x.early
        same([x.early.mean(),x.late.mean(),diff.mean(),diff.std(ddof=1)/32],
             [r.early_mean,r.late_mean,r.diff,r.paired_se])
    d=csv(res,'digits_runs')
    assert len(d)==3072
    for (batch,arm),a in d.groupby(['batch','arm']):
        a=a.sort_values('run')
        with np.load(root/'field'/'digits'/f'{batch}_{arm}.npz') as data:
            b=data['ok'];raw=data['traces']
            assert b.shape==(5001,128)
            same(b.mean(0),a.fraction)
            same(b.all(0).astype(int),a.all_states)
            same(b[-1].astype(int),a['last'])
            same(raw[-1,5],a.total,2e-7)
            same(raw[-1,4],a.fp);same(raw[-1,1],a.half_gap)
            same(b[::250].astype(int),(raw[48:,2,:]>=.9-1e-12).astype(int))
    assert round(d[d.arm=='early'].fp.mean()*100,2)==5.56
    print('PASS 10 clock and metric contrasts, 3,072 digits histories and 15,363,072 state assessments')
def feedback():
    x=csv(res,'jester_runs')
    curve=csv(res,'jester_curve')
    for mode,group in x.groupby('mode'):
        t=curve[curve['mode']==mode]
        last=int(t.t.max())
        y=t[t.t==last].set_index('arm')
        summary=group.groupby('arm').mean(numeric_only=True)
        same(summary.shortfall,y.loc[summary.index,'mean'],2e-6)
        gain=(summary.shortfall['base']-summary.shortfall)/last
        same(gain,summary['mean']-summary.loc['base','mean'])
    print('PASS rating shortfalls and gains on all three Jester designs')
plot=root/'figures/data'

def printed_values():
    records=root/'paper_v1/data/closed_loop'
    g=csv(plot,'Fig1_growth')
    for k,u in [('maximum',.1),('baseline',.00625)]:
        same(g[k],u*g.factor*(1.5-g.factor**3)-.0085)
    assert abs(g.factor.iloc[np.abs(g.maximum).argmin()]-.05667354)<1e-7
    p=csv(records,'product_runs')
    for r in csv(plot,'Fig1_retention').itertuples():
        w=p[(p['case']==r.case)&(p.arm==r.schedule)]
        assert len(w)==r.trials==512 and int(w.hold.sum())==r.retained
        same(w.cost*.01,r.cost)
        wilson(r.retained/r.trials,512,r.wilson_low,r.wilson_high)
    g=csv(plot,'Fig2_wait')
    same(g.w_gap+g.b_gap,g.score_gap)
    same(g.pulse_time*.09375,g.cost)
    same(g.additional_cost_pct,100*(g.cost/g.cost.iloc[0]-1))
    same(g.to_numpy(),csv(der,'waiting_contact').to_numpy())
    x=csv(plot,'Fig4_calibration')
    same(x.observed_minus_target_pp,100*(x.retained/x.n-x.p))
    wilson(x.rate,x.n,x.lo_pp/100+x.p,x.hi_pp/100+x.p)
    same(x.groupby('p').covered.sum().to_numpy(),[7,8,15])
    same(x.observed_minus_target_pp.abs().groupby(x.p).mean().round(2).to_numpy(),[1.40,1.59,.80])
    x=csv(plot,'FigS2_error')
    same(ndtr(x.z),x.Phi)
    same(100*(x.ecdf-x.Phi),x.difference_pp)
    d=csv(plot,'FigS2_quantiles')
    for q in d.itertuples():
        a=x[(x.bias==q.bias)&(x.step==q.step)]
        same(a.difference_pp.abs().max(),q.D_pp)
        same(q.q90-q.prediction,q.gap)
    print('PASS relative growth and threshold, six matched schedules, 121 waits, 36 calibration errors and 10 entry distributions')
def timing():
    a=csv(res,'unknown_runs')
    t=csv(plot,'Fig5_timing').set_index('arm')
    bins=csv(plot,'Fig5_counts')
    curve=csv(plot,'Fig5_lag')
    for v in csv(plot,'Fig5_outcomes').itertuples():
        x=a[a.arm==v.arm]
        same([x.cost.mean(),100*x.fraction.mean(),100*x.strict.mean()],[v.mean_cost,v.fraction_pct,v.strict_pct])
    for arm in ['error','swapped']:
        x=a[a.arm==arm].sort_values('run')
        good=x[x.alarm>=0]
        lag=(good.alarm-good.onset).to_numpy()
        assert len(good)==4089 and len(x)==4096
        same([(lag<0).sum(),*np.percentile(lag,[25,50,75])],t.loc[arm,['early','q25','median','q75']].to_numpy())
        u=bins[bins.arm==arm]
        counts=np.zeros((24,56),dtype=int)
        ii=((good.onset.to_numpy()-5000)//250).clip(0,23)
        jj=(good.alarm.to_numpy()//250).clip(0,55)
        np.add.at(counts,(ii,jj),1)
        same(counts,u.pivot(index='change_lo',columns='start_lo',values='runs').to_numpy())
        e=curve[curve.arm==arm]
        same(np.sort(lag),e.lag_updates)
        same(e.ecdf_percent,np.arange(1,4090)*100/4089)
    v=a[a.arm.isin(['error','swapped'])].pivot(index='run',columns='arm',values='fraction')
    diff=(v.error-v.swapped).to_numpy().reshape(-1,2).mean(1)*100
    assert len(diff)==2048 and round(diff.mean(),2)==25.99 and round(diff.std(ddof=1)/np.sqrt(2048),2)==.56
    print('PASS exchanged times, heat map bins, conditional lag distributions and 2,048-pair contrast')
def digits_and_ratings():
    j=csv(res,'jester_runs')
    for z in csv(plot,'Fig6_contrasts').itertuples():
        v=j[j['mode']==z.design].pivot(index='run',columns='arm',values='mean')
        diff=(v.monitor-v[z.comparator]).to_numpy()
        if z.comparator=='swapped':diff=diff.reshape(-1,2).mean(1)
        assert len(diff)==z.units
        same(diff.mean(),z.pulse_minus_comparator,1e-7)
        boot=np.random.default_rng(2026122703)
        ci=np.quantile(diff[boot.integers(z.units,size=(20000,z.units))].mean(1),[.025,.975])
        same(ci,[z.low,z.high],1e-7)
    d=csv(plot,'FigS5_profile')
    for arm,v in d.groupby('arm'):
        ok=[]
        for b in [0,1]:
            with np.load(root/'field/digits'/f'{b}_{arm}.npz') as raw:ok.append(raw['ok'])
        valid=np.concatenate(ok,axis=1).sum(0)
        # Convert to counts to avoid comparing rounded exports of the same fraction.
        threshold=np.ceil(5001*v.required_fraction.to_numpy()-1.e-7).astype(int)
        same((valid[None,:]>=threshold[:,None]).sum(1),v['count'])
        same(v['count']/256,v.share)
        wilson(v.share,256,v.wilson_lo,v.wilson_hi)
        same((np.diff(v.required_fraction)*v.share.to_numpy()[1:]).sum(),valid.mean()/5001)
    print('PASS 30 paired rating intervals and duration profiles for all 12 digits policies')
if __name__=='__main__':
    from draw_flow import verify
    verify()
    layout();controlled();transfer();feedback();printed_values();timing();digits_and_ratings()
