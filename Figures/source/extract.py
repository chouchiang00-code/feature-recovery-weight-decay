"""Verify and extract the three layouts' data from an unpacked v1.1.0 release.
The raw input directory is only read. Use --bootstrap for a full replay of the
published sampling order in a temporary copy of the trusted release code.
"""
from pathlib import Path
import sys, tempfile, hashlib, shutil, subprocess, os, json, argparse
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtri

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def export(root,dest,replay=False):
    dest.mkdir(parents=True,exist_ok=True)
    early=root/'Earlier_studies'
    closed=early/'paper_v1/data/closed_loop'
    charts=early/'figures'
    exp=root/'Experiments'
    src={}
    def record(p):
        src[p.relative_to(root).as_posix()]=sha(p)
        return p
    def rd(p):
        return pd.read_csv(record(p),float_precision='round_trip')
    def save(df,name):
        df.to_csv(dest/name,index=False,lineterminator='\n',float_format='%.16g')
    info=json.loads(record(closed/'product_protocol.json').read_text(encoding='utf-8-sig'))
    g=rd(charts/'data/Fig1_growth.csv')
    ret=rd(charts/'data/Fig1_retention.csv')
    raw=rd(closed/'product_runs.csv')
    cert=rd(closed/'product_certificates.csv').set_index('case')
    keep=rd(closed/'product_summary.csv')
    assert info['histories']==512 and info['tail']==5000
    assert len(ret)==6 and not ret.duplicated(['case','schedule']).any()
    for case,start in [('d3_small',.04),('d3',.12)]:
        d=next(c for c in info['cases'] if c['tag']==case)
        assert d['factors']==[start]*3 and d['g']==1.5 and d['lam']==.0085
        assert d['cap']==.1 and d['base']==.00625
        growth=lambda s,u: u*s*(d['g']-s**3)-d['lam']
        boundary=brentq(lambda s:growth(s,d['cap']),0,.15)
        assert abs(cert.loc[case].seed_floor-boundary)<1e-10
        for col,arm in [('maximum','cap'),('baseline','base')]:
            assert np.allclose(g[col],growth(g.factor,d[arm]),atol=1e-14,rtol=0)
        for arm in ('early','late','uniform'):
            a=raw[(raw.case==case)&(raw.arm==arm)]
            s=keep[(keep.case==case)&(keep.arm==arm)].iloc[0]
            r=ret[(ret.case==case)&(ret.schedule==arm)].iloc[0]
            assert r.start==start and len(a)==a.pair.nunique()==r.trials==512
            assert set(a.pair)==set(range(1,513)) and a.hold.isin([0,1]).all()
            assert a.hold.sum()==s.hold_n==r.retained
            assert (a.window==17474).all() and (a.horizon==22474).all()
            assert (a.duration==8737).all() and r.steps==17474
            assert np.allclose(a.cost*info['eta'],r.cost,atol=1e-9,rtol=0)
            assert abs(r.cost-8737*info['eta']*(d['cap']-d['base']))<1e-10
    assert g.factor.is_monotonic_increasing and np.isclose(g.factor.min(),0) and np.isclose(g.factor.max(),.15)
    save(g,'growth.csv')
    save(ret,'retention.csv')
    model={'threshold':boundary,'baseline':d['base'],'cap':d['cap'],'gain':d['g'],'decay':d['lam'],'duration':8737,'tail':info['tail']}
    (dest/'model.json').write_text(json.dumps(model,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(f'Fig. 1   threshold {boundary:.10f}   {len(g)} rows, {g.factor.nunique()} distinct abscissae   6 x 512 schedule-histories')
    pulse=rd(charts/'flow/pulse_values.csv')
    assert (charts/'flow/pulse_values.csv').read_bytes()==record(charts/'data/Fig3_pulse.csv').read_bytes()
    runs=rd(closed/'frontier_runs.csv')
    rec=rd(closed/'frontier_summary.csv')
    record(closed/'frontier_protocol.json')
    assert len(pulse)==3
    for r in pulse.itertuples():
        a=runs[(runs.case=='d2')&(runs.arm=='early')&(runs.eta==.01)&(runs.p==r.p)]
        s=rec[(rec.case=='d2')&(rec.arm=='early')&(rec.eta==.01)&(rec.p==r.p)].iloc[0]
        assert a.pair.nunique()==len(a)==r.n==768 and set(a.pair)==set(range(1,769))
        assert (a.follow==500).all() and (a.window==2705).all() and r.checks==501
        assert a.hold.sum()==r.retained==s.hold_n and abs(r.retained_percent-r.retained*100/r.n)<1e-12
        t=r.t_star+np.sqrt(r.eta)*r.s_tau*ndtri(r.p)
        assert abs(t-r.adjusted_time)<2e-12
        assert (a.pulse==int(t/r.eta)).all() and int(t/r.eta)==r.pulse_steps
    save(pulse,'pulse.csv')
    print('Fig. 3   calibrated pulse lengths and matched retention totals',list(zip(pulse.pulse_steps,pulse.retained)))
    pools=rd(exp/'tables/E2_pooled.csv')
    paired=rd(exp/'tables/E2_contrasts.csv')
    x=rd(exp/'raw/E2_dense.csv.gz')
    with np.load(record(exp/'raw/E2_checks.npz')) as f:
        y=f['traces'][:,:,0]
        assert np.isfinite(y).all() and y.shape==(15360,51)
        assert np.all(np.diff(f['steps'])==100)
        x['raw_value']=(y>=.9-1e-12).mean(1)
        assert np.allclose(x.raw_value,x.value90,atol=2.e-14,rtol=0)
    rows=[]
    for (pre,act,dep),chunk in x.groupby(['pre','activation','hidden'],sort=True):
        ref=pools[(pools.pre==pre)&(pools.activation==act)&(pools.hidden==dep)].set_index('arm')
        k=paired[(paired.pre==pre)&(paired.activation==act)&(paired.hidden==dep)&(paired.left=='early')&(paired.right=='uniform')]
        assert len(k)==1
        k=k.iloc[0]
        rates=chunk.pivot(index=['split','seed'],columns='arm',values='raw_value')
        assert rates.shape==(256,5) and not rates.isna().any().any()
        assert (rates.groupby(level=0).size().values==128).all()
        means=rates.groupby(level=0).mean().mean()
        assert np.allclose(means,ref.loc[means.index,'value90_mean'],atol=2e-14,rtol=0)
        diff=rates.early-rates.uniform
        assert abs(diff.mean()-k['mean'])<2e-14 and k.n==256
        assert (diff==0).sum()==k.zero and ((diff==0).all()==bool(k.degenerate))
        assert k.low<=k['mean']<=k.high
        rows.append(dict(pre=pre,act=act,layers=dep,**means.to_dict(),diff=k['mean'],lo=k.low,hi=k.high,equal=int(k.degenerate),n=int(k.n)))
    assert len(rows)==12 and sum(v['equal'] for v in rows)==3
    save(pd.DataFrame(rows),'networks.csv')
    print(f'Fig. 8   {y.size:,} checks   60 means   12 contrasts   3 cells with 256 exact paired ties')
    if replay:
        with tempfile.TemporaryDirectory(prefix='redraw-') as temp:
            tmp=Path(temp)
            flow=record(charts/'flow/check_flow.py')
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',NUMBA_CACHE_DIR=str(tmp/'cache'))
            subprocess.run([sys.executable,'-B',str(flow),str(early),str(tmp/'calc.csv')],check=True,cwd=tmp,env=env)
            assert (tmp/'calc.csv').read_bytes()==(charts/'flow/pulse_values.csv').read_bytes()
            for p in exp.glob('*.py'): shutil.copyfile(record(p),tmp/p.name)
            (tmp/'raw').mkdir()
            for p in (exp/'raw').glob('E[12]_*'):shutil.copyfile(record(p),tmp/'raw'/p.name)
            subprocess.run([sys.executable,'-B','-c','import analyse as a; a.unknown(); a.dense()'],cwd=tmp,env=env,check=True)
            for name in ['E2_pooled.csv','E2_contrasts.csv','E2_checks.csv','E2_splits.csv']:
                assert sha(tmp/'tables'/name)==sha(record(exp/'tables'/name)),name
            print('Replayed the covariance ODE and 4,000 stratified bootstrap resamples. Timing table and four E2 tables are byte-identical.')
    (dest/'inputs.json').write_text(json.dumps(dict(version='v1.1.0',replay=replay,sha256=src),indent=2,sort_keys=True)+'\n',encoding='utf-8',newline='\n')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run Python with assertions enabled.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('release',type=Path)
    p.add_argument('destination',type=Path)
    p.add_argument('--bootstrap',action='store_true')
    a=p.parse_args()
    export(a.release.resolve(),a.destination.resolve(),a.bootstrap)
