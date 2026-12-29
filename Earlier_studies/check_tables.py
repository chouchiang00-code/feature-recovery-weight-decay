"""Audit the 15 earlier article and supplement tables. Pass the paths to main.tex and supplement.tex."""
from pathlib import Path
import math,re,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'field'))
import check_paper
C=ROOT/'checks'
P=ROOT/'paper_v1/data/closed_loop'
F=ROOT/'field/results'
def load(name,folder=P):
    return pd.read_csv(folder/(name+'.csv'),float_precision='round_trip',keep_default_na=False,na_values=[''])
def texrows(src,key):
    table=src.split(r'\label{tab:'+key+'}',1)[1].split(r'\bottomrule',1)[0].split(r'\midrule',1)[1]
    return [[s.strip() for s in line.strip().removesuffix(r'\\').split('&')] for line in table.splitlines() if '&' in line]
def number(s):
    s=s.replace(r'\,',' ').replace(r'\ ',' ').replace(',',' ' if '[' in s else '').replace('$','')
    return [float(x) for x in re.findall(r'(?<!-)-?(?:\d+(?:\.\d+)?|\.\d+)',s)]
def verify(src):
    keys=re.findall(r'\\label\{tab:([^}]+)\}',src)
    new={'notation','roadmap','clock','pilotcost','sdepth','sfitted','spilot','scheck','sallow','smlp'}
    if set(keys)&new:
        assert set(keys)>=new and len(keys)==len(set(keys))==25
        keys=[k for k in keys if k not in new]
    assert len(keys)==len(set(keys))==15,keys
    check_paper.validate(src)
    tables=set(check_paper.compute())
    count=0
    def compare(key,expected,skip=0):
        nonlocal count
        actual=texrows(src,key)
        assert len(actual)==len(expected),(key,len(actual),len(expected))
        for i,(cells,target) in enumerate(zip(actual,expected)):
            observed=[x for cell in cells[skip:] for x in number(cell)]
            assert len(observed)==len(target),(key,i,observed,target)
            for z,t in zip(observed,target):
                if isinstance(t,tuple):t,dec=t
                else:dec=10
                assert abs(z-t)<=0.50000001*10**(-dec)+1e-11,(key,i,z,t,dec)
                count+=1
        tables.add(key)
        print('Checked',key,len(expected),'rows')
    # Contact from separate certificates, followed by the three matched schedules.
    x=load('product_certificates').set_index('case')
    a=load('product_summary').set_index(['case','arm'])
    out=[]
    for k in ['d2','d2_unequal','d3','d3_small','d4']:
        v=x.loc[k];row=[v.d,(v.w0**(1/v.d),3),v.lam]
        if v.reached:row.extend([(v.t_star,3),(v.w_star,4),(v.cost,3)])
        else:assert r'\infty' in texrows(src,'contact')[len(out)][3]
        row.extend(a.loc[(k,t),'hold_n'] for t in ['early','late','uniform'])
        assert a.loc[(k,'baseline'),'hold_n']==0
        out.append(row)
    compare('contact',out)
    # Outward rounding of the finite-time bracket only.
    out=[]
    a=load('passage_summary').sort_values(['bias','eta'],ascending=[False,False])
    for r in a.itertuples():
        line=texrows(src,'ptime')[len(out)]
        row=[r.bias,r.eta] if r.eta==.02 else [r.eta]
        if r.valid:
            row.append(math.floor(r.time_lo*1000+1.e-8)/1000)
            if math.isfinite(r.time_hi):row.append(math.ceil(r.time_hi*1000-1.e-8)/1000)
            else:assert r'\cdot' in line[2]
        else:assert line[2]=='---'
        out.append(row+[(z,3) for z in [r.q50,r.q90,r.pred_q90]])
    compare('ptime',out)
    # Two groups of three targets, ordered as printed.
    a=pd.concat([load('frontier_summary'),load('tanh_summary')])
    a=a.set_index(['case','eta','arm','p'])
    out=[]
    for k in ['d2','d2_unequal','d3','d4','tanh16','tanh32']:
        steps=[.01,.001,.0001] if k=='d2' else ([.01,.001] if k.startswith('tanh') else [.001])
        for eta in steps:
            row=[int(re.findall(r'\d+',k)[0]),eta,(a.loc[(k,eta,'early',.1),'sd_time'],3)]
            row.extend(a.loc[(k,eta,t,p),'hold_n'] for t in ['early','uniform'] for p in [.1,.5,.9])
            out.append(row)
    compare('allp',out)
    x=load('asymmetric_cap').set_index('rho')
    a=load('asymmetric_summary').set_index(['rho','eta','arm'])
    out=[]
    for r in [.05,1.,4.]:
        row=[r,(x.loc[r,'t_star'],3),(x.loc[r,'sd_time'],3)]
        row.extend(a.loc[(r,eta,t),'hold_n'] for eta in [.01,.001] for t in ['full','equal_proxy','uniform'])
        out.append(row)
    compare('distinct',out)
    a=load('transverse_summary',C).set_index(['case','eta','p','arm'])
    compare('adaptive',[[d]+[a.loc[(k,.001,.9,t),'held'] for t in ['fixed','spread','pause_if_ahead','stop_on_entry']]
                        for d,k in [(2,'d2'),(2,'moving'),(3,'d3'),(4,'d4')]])
    a=load('slack_summary',C).set_index(['d','eta','target','arm'])
    compare('slack',[[d,eta,p]+[a.loc[(d,eta,p,t),'hold'] for t in ['release','fixed','spread','state_delay','higher_budget']]
                     for p in [.5,.9] for eta in [.01,.0025] for d in [3,4]])
    a=load('midpoint_summary',C).sort_values(['eta','d'],ascending=[False,True])
    compare('midpoint',[[v.d,v.eta,v.hit,v.hold,(v.rate*100,2),(v.low*100,2),(v.high*100,2)] for v in a.itertuples()])
    a=load('checkpoint_summary',C).set_index(['env','batch','arm'])
    out=[]
    for k in ['bit','majority','parity','digits','branch']:
        for batch in [0,1]:
            row=[] if batch else [a.loc[(k,0,'early'),'n']]
            row.extend(a.loc[(k,batch,t),col] for col in ['hold21','hold5001'] for t in ['early','late','uniform','no_decay'])
            out.append(row)
    compare('repeat',out,skip=2)
    # Reconstruct the duration profiles from independent 5,001 by 128 Boolean arrays.
    out=[]
    for k in ['base','early','late','uniform','off','lower','monitor','pause','release','both','error','error_release']:
        masks=[]
        for b in [0,1]:
            with np.load(ROOT/'field/digits'/f'{b}_{k}.npz') as z:masks.append(z['ok'])
        fractions=np.concatenate(masks,axis=1).mean(axis=0)
        assert len(fractions)==256
        out.append([(v*100,2) for v in np.quantile(fractions,[.25,.5,.75])]+
                   [int((fractions>=p).sum()) for p in [.5,.9,.99,1.]])
    compare('profile',out,skip=1)
    assert tables==set(keys)
    print('PASS',count,'additional entries in 9 tables. All 15 tables checked.')
if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('Usage: python check_tables.py PATH_TO_MAIN_TEX PATH_TO_SUPPLEMENT_TEX')
    verify('\n'.join(Path(x).read_text(encoding='utf8') for x in sys.argv[1:]))
