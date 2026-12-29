"""Compute the six policy figures from the 18 Dec experiment records.

These functions never import fixed-threshold data or the exploratory controls.
t is rescaled time, tau is a discrete update index. All event definitions and
the sampling unit are local to the relevant experimental protocol.
"""
from __future__ import annotations
import sys
import math
from statistics import NormalDist
from pathlib import Path
import subprocess
import pandas as pd
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
from scipy.special import ndtr
from paths import ROOT,P,MAIN,CHECK,DER,write_json,save_frame,get
sys.path.insert(0,str(P/'code'))
from closed_loop_theory import CASES, blind_rhs, active_rhs, max_switch, w2
from critical_scaling import DEEP, constants, seed

def checks():
    """Run read-only checks against the frozen experiment records, in the archive layout."""
    for program in ('verify_closed_loop','check_two_step_example','exploration_budget'):
        cmd=[sys.executable,'-B',str(P/'code'/(program+'.py'))]
        if program=='exploration_budget': cmd+=['--test']
        r=subprocess.run(cmd,check=True,stdout=subprocess.PIPE,encoding='utf8')
        (CHECK/(program+'.txt')).write_text(r.stdout,encoding='utf8')
        print(program,r.stdout.splitlines()[-1],flush=True)

def data(key):
    return get(MAIN/(key+'.csv'))

def one(df,**columns):
    z=df
    for k,v in columns.items(): z=z.loc[z[k].eq(v)]
    assert len(z)==1,columns
    return z.iloc[0]

def close(x,y,atol=2e-10):
    np.testing.assert_allclose(x,y,rtol=2e-10,atol=atol)

def wi(k,n):
    z=NormalDist().inv_cdf(.975)
    p=k/n
    avg=(p+z*z/(2*n))/(1+z*z/n)
    radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(avg-radius,0),min(avg+radius,1)

def binomial(vals,stored,key):
    a=np.asarray(vals,dtype=int)
    assert np.isin(a,[0,1]).all() and len(a)==stored['n']
    n=len(a)
    k=int(a.sum())
    lower,upper=wi(k,n)
    close([k,k/n,lower,upper],[stored[key+suffix] for suffix in ('_n','','_lo','_hi')])
    return {key+'_n':k,key:k/n,key+'_lo':lower,key+'_hi':upper}

def trajectories():
    """Figure 1. Numerical dynamics and an independent moving-boundary solution."""
    p=CASES[0]
    assert (p.tag,p.m,p.g,p.b0,p.lam,p.base,p.cap)==('d2',-.65,1.5,-.25,.01,.00625,.1)
    cert=one(data('product_certificates'),case=p.tag)
    cap=max_switch(p)
    start,contact=cap.y[:,0],cap.y[:,-1]
    tc=brentq(lambda t:p.bias(t)+w2(p,t),0,40,xtol=1e-13)
    tf=brentq(lambda t:w2(p,t)-p.M,0,40,xtol=1e-13)
    close([tc,tc,tf,w2(p,tc),tc*(p.cap-p.base)],
          [cert.t_star,cap.t[-1],cert.time_fixed_target,cert.w_star,cert.cost])
    assert abs(sum([contact[0],np.prod(contact[1:])]))<1e-10 and tc<tf
    bfin,wfin=p.informative()
    close([bfin,wfin],[cert.informed_bias,cert.informed_weight])
    phases=[]
    for name,f,duration,at,ts in [
        ('baseline',blind_rhs(p,p.base),3600,start,np.r_[0,np.geomspace(.01,3600,540)]),
        ('cap',blind_rhs(p,p.cap),tc,start,np.linspace(0,tc,501)),
        ('active_limit',active_rhs(p,p.base),1800,contact,np.r_[0,np.geomspace(.0001,1800,690)])]:
        sol=solve_ivp(f,(0,duration),at,t_eval=ts,rtol=1e-11,atol=1e-14,method='DOP853',max_step=1.)
        assert sol.success
        b,z,a=sol.y
        w=z*a
        if name=='active_limit':
            assert (w[1:]>np.abs(b[1:])).all()
            close([b[-1],w[-1]],[bfin,wfin],atol=.0001)
        else:
            assert (b[:-1]+w[:-1]<0).all()
        phases.append(pd.DataFrame(dict(path=name,t_since_start=ts+(tc if name=='active_limit' else 0),
              t_in_phase=ts,b=b,w=w,qplus=b+w,qminus=b-w)))
    save_frame(pd.concat(phases,ignore_index=True),'policy_trajectories.csv')
    times=np.unique(np.r_[np.linspace(0,21,661),tc,tf])
    # The continuation beyond t* is explicitly marked as a counterfactual extension.
    save_frame(pd.DataFrame(dict(t=times,moving_boundary=[-p.bias(x) for x in times],
               coefficient=w2(p,times),counterfactual=times>tc)),'policy_contact.csv')
    return dict(t_star=tc,w_star=float(w2(p,tc)),fixed_time=tf,
         overestimate_pct=100*(tf/tc-1),cost=tc*(p.cap-p.base),active_b=bfin,active_w=wfin)

def widths():
    """Figure 2. Solve the scalar stationarity relation independently at each integer width."""
    cand=data('width_candidates')
    runs=data('width_runs')
    sums=data('width_summary')
    def kappa(a): return np.sqrt(a/np.tanh(a))*np.cosh(a)
    out=[]
    for r in cand.itertuples():
        width=r.width
        a=brentq(lambda a: .0125*kappa(a)-.012421875*(1.5-width*kappa(a)*np.tanh(a)**2),1.e-12,1.)
        w=width*kappa(a)*np.tanh(a)**2
        b=-.65+.9875*(1.5-w)
        margin=w-abs(b)
        close([w,b,margin,b-w],[r.w,r.b,r.margin,r.qminus])
        assert (width>=4)==(margin>0)
        for eta in (.01,.0025):
            g=runs.query('width==@width and eta==@eta and arm=="pulse"').sort_values('run')
            s=one(sums,width=width,eta=eta,arm='pulse')
            assert g.run.tolist()==list(range(1,257))
            h=binomial(g.min_margin>0,s,'hold')
            t=binomial(g.final_w>g.final_b.abs(),s,'final')
            assert (g.hold<=g.final).all() and (g.hold.eq(g.share.eq(1))).all()
            out.append(dict(width=width,eta=eta,stationary_margin=margin,qminus=b-w,n=len(g),**h,**t))
    frame=pd.DataFrame(out)
    row=one(frame,width=4,eta=.01)
    assert row.final_n==256 and row.hold_n==114
    save_frame(frame,'width_policy.csv')
    return dict(first_admissible=4,width4_eta01_final=int(row.final_n),width4_eta01_hold=int(row.hold_n))

def first_entry():
    """Figure 3. Use all 10,240 first entries. Never infer event times from a summary."""
    runs=data('passage_runs')
    frame=data('passage_summary')
    all_rows=[]; curves=[]
    for _,s in frame.iterrows():
        eta=s.eta
        g=runs[(runs.eta==eta)&(runs.bias==s.bias)].sort_values('run')
        assert len(g)==1024 and g.run.tolist()==list(range(1,1025))
        idx=np.sort(g['first'].to_numpy())
        assert (idx>0).all() and (idx<=s.horizon).all() and g.strict.eq(1).all()
        x=eta*idx
        q90=x[math.ceil(.90*len(x))-1]
        z=(x-s.t_star)/(np.sqrt(eta)*s.sd_time)
        prediction=s.t_star+np.sqrt(eta)*s.sd_time*NormalDist().inv_cdf(.90)
        close([q90,prediction],[s.q90,s.pred_q90])
        rates=binomial(idx<=math.floor(prediction/eta),s,'at90')
        all_rows.append(dict(bias=s.bias,eta=eta,n=len(idx),t_star=s.t_star,sd=s.sd_time,
                  q90=q90,pred_q90=prediction,gap=q90-prediction,**rates))
        curves.append(pd.DataFrame(dict(bias=s.bias,eta=eta,rank=np.arange(1,len(z)+1),
                            time=x,z=z,ecdf=np.arange(1,len(z)+1)/len(z))))
    f=pd.DataFrame(all_rows)
    save_frame(f,'entry_deadlines.csv')
    save_frame(pd.concat(curves,ignore_index=True),'entry_ecdf.csv')
    return dict(observations=len(runs),censored=0,gap_coarse=one(f,bias=-.25,eta=.02).gap,
                gap_fine=one(f,bias=-.25,eta=.0000625).gap)

def difference(a,b):
    diff=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    return dict(net_pp=diff.mean()*100,se_pp=diff.std(ddof=1)/math.sqrt(len(diff))*100,
                only_A=int((diff>0).sum()),only_B=int((diff<0).sum()))

def retention():
    """Figure 4. A common pair ID exists within, never between, rows."""
    out=[]
    for prefix in ['frontier','tanh','asymmetric']:
        distinct=prefix=='asymmetric'
        runs=data(prefix+'_runs')
        sums=data(prefix+'_summary')
        if not distinct:
            runs=runs[runs.p==.9]
            sums=sums[sums.p==.9]
        key='rho' if distinct else 'case'
        for (case,eta),g in runs.groupby([key,'eta'],sort=False):
            arms=['full' if distinct else 'early','uniform']
            rr=[]
            row=dict(family=prefix,model=str(case),eta=eta)
            for a,column in zip(arms,('pulse','uniform')):
                arr=g[g.arm==a].sort_values('pair')
                s=one(sums,**{key:case,'eta':eta,'arm':a})
                assert arr.pair.tolist()==list(range(1,len(arr)+1))
                assert len(arr)==(512 if distinct else 768)
                assert (arr.hold<=arr.final).all() and s.follow==math.ceil(5/eta)
                rr.append(arr.hold.to_numpy())
                row.update({k.replace('hold',column):v for k,v in binomial(rr[-1],s,'hold').items()})
                if column=='pulse':
                    row.update(n=len(arr),charge=s.B,window=s.window,follow=s.follow,
                               burst_steps=s.charged_steps if distinct else s.pulse)
                else:
                    close(row['charge'],s.B)
                    assert row['window']==s.window
            row.update(difference(*rr))
            out.append(row)
    f=pd.DataFrame(out)
    assert len(f)==16 and f.n.value_counts().to_dict()=={768:10,512:6}
    assert f.pulse.min()==673/768 and f.pulse.max()==702/768
    assert one(f,model='d3',eta=.001).uniform_n==0
    assert one(f,model='4.0',eta=.001).net_pp==54/512*100
    save_frame(f,'policy_retention.csv')
    return dict(cells=len(f),min_pct=f.pulse.min()*100,max_pct=f.pulse.max()*100,
                uniform_pulse_equal_charge=True)

def critical():
    """Figure 5. Controlled trajectories, four nested deadlines within each history."""
    stored=data('critical_constants')
    q=data('critical_quadrature')
    p=CASES[0]
    t=np.linspace(0,100,401)
    w=p.w0*np.exp(-2*p.lam*t)/(1+p.base*p.w0/p.lam*(-np.expm1(-2*p.lam*t)))
    a=p.cap*p.g-p.lam
    cost=(p.cap-p.base)/(2*a)*np.log(p.M*(a-p.cap*w)/(w*(a-p.cap*p.M)))
    paths=[pd.DataFrame(dict(depth=2,prior_time=t,charge=cost,cutoff=np.inf))]
    cuts=[]
    for p in DEEP:
        c=constants(p)
        for k,v in c.items():
            if k!='case': close(v,one(stored,case=p.tag)[k])
        d=p.depth
        charge=np.linspace(0,88,2201)
        def backwards(_,s):
            return -(p.cap*(p.g-s**d)*s**(d-1)-p.lam*s)/(p.cap-p.base)
        sol=solve_ivp(backwards,(0,charge[-1]),[c['upper']],method='DOP853',t_eval=charge,
                      rtol=1e-12,atol=1e-14,max_step=.1)
        assert sol.success
        m=2*d-2
        rate=p.base/p.lam
        prior=np.log((sol.y[0]**(-m)+rate)/(p.factors[0]**(-m)+rate))/(m*p.lam)
        assert np.all(np.diff(prior)>0) and prior[-1]<c['t_cut']
        C0=one(q,case=p.tag,fraction=1.).cost
        assert abs(np.interp(0,prior,charge)-C0)<.001
        mask=prior>0
        u,v=np.r_[0,prior[mask]],np.r_[C0,charge[mask]]
        # Cross-check the inverse curve by adaptive quadrature at 3 interior points.
        for idx in (0,len(u)//4,len(u)//2):
            qv=quad(lambda x:(p.cap-p.base)/(p.cap*(p.g-x**d)*x**(d-1)-p.lam*x),
                    seed(p,u[idx]),c['upper'],epsabs=1.e-9,epsrel=1.e-10)[0]
            close(qv,v[idx],atol=3e-6)
        paths.append(pd.DataFrame(dict(depth=d,prior_time=u,charge=v,cutoff=c['t_cut'])))
        cuts.append(c['t_cut'])
    save_frame(pd.concat(paths,ignore_index=True),'critical_cost.csv')
    runs=data('critical_runs')
    summaries=data('critical_summary')
    frequencies=[]
    for (case,eta,z),group in runs.groupby(['case','eta','z']):
        group=group.sort_values('run')
        assert group.run.tolist()==list(range(1,513))
        c=one(stored,case=case)
        prev=0
        for h in (2.,1.,.5,.25):
            s=one(summaries,case=case,eta=eta,z=z,h=h)
            deadline=math.floor((math.log(1/eta)/2+math.log(c.psi/(c.sigma*h)))/(c.kappa*eta))
            assert deadline==s.cut
            result=binomial((group['first']>0)&(group['first']<=deadline),s,'entry')
            assert result['entry_n']>=prev
            prev=result['entry_n']
            prob=float(ndtr(z-h))
            close(prob,s.limit)
            frequencies.append(dict(case=case,eta=eta,z=z,omega=h,cutoff=deadline,n=len(group),
                            **result,limit=prob,error_pp=100*(result['entry']-prob)))
    f=pd.DataFrame(frequencies)
    assert len(f)==96
    save_frame(f,'critical_frequencies.csv')
    errors=f.error_pp.abs().groupby(f.eta).agg(['mean','max']).reset_index()
    save_frame(errors,'critical_errors.csv')
    enter=int(f.loc[f.omega==1,'entry_n'].sum())
    kept=int(runs.hold.sum())
    assert (enter,kept)==(4616,4614)
    return dict(cutoff=cuts,histories=len(runs),frequencies=len(f),entry_omega1=enter,
                retained_omega1=kept,largest_absolute_error_pp=errors['max'].max())

def transfer():
    """Figure 6. Re-derive the two success criteria from the 21 stored checkpoint bits."""
    records=[]; pairs=[]
    for stem,batch in (('neural','main'),('neural_replication','replication')):
        runs=data(stem+'_runs')
        sums=data(stem+'_summary')
        histories={}
        environments=['bit','majority','parity','digits','branch']
        for env in environments:
            for arm in ('baseline','early','late','uniform','no_decay'):
                r=runs[(runs.env==env)&(runs.arm==arm)].sort_values('pair')
                n=128 if env in ('digits','branch') else 192
                assert r.pair.tolist()==list(range(1,n+1))
                bits=r.success_bits.astype(str).str.zfill(21)
                assert bits.str.fullmatch('[01]{21}').all()
                assert (bits.str[0].astype(int)==r.withdraw).all()
                assert (bits.str[-1].astype(int)==r.final).all()
                assert (bits.eq('1'*21)==r.hold).all()
                s=one(sums,env=env,arm=arm)
                if arm=='baseline':
                    assert r.hold.sum()==r.final.sum()==0
                histories[arm]=r
                records.append(dict(batch=batch,env=env,arm=arm,n=n,**binomial(bits.eq('1'*21),s,'hold'),
                                    **binomial(bits.str[-1].astype(int),s,'final')))
            for a,b in [('late','early'),('early','uniform'),('late','uniform')]:
                for key in ['hold','final']:
                    pairs.append(dict(batch=batch,env=env,arm_A=a,arm_B=b,event=key,n=n,
                           **difference(histories[a][key],histories[b][key])))
    f=pd.DataFrame(records)
    g=pd.DataFrame(pairs)
    save_frame(f,'transfer_checkpoints.csv')
    save_frame(g,'transfer_contrasts.csv')
    count=lambda batch,arm,metric: int(one(f,batch=batch,env='branch',arm=arm)[metric+'_n'])
    fin=[count('main',s,'final') for s in ('early','late')]
    held=[count('main',s,'hold') for s in ('early','late')]
    rep=[count('replication',s,'hold') for s in ('early','late')]
    assert fin==[117,108] and held==[54,94] and rep==[39,95]
    row=one(g,batch='main',env='branch',arm_A='late',arm_B='early',event='hold')
    return dict(two_stage_final_early_late=fin,two_stage_hold_early_late=held,
               independent_repeat_early_late=rep,late_minus_early_pp=row.net_pp,paired_se_pp=row.se_pp)

def run():
    checks()
    stats={f'Fig{i}':func() for i,func in enumerate(
        [trajectories,widths,first_entry,retention,critical,transfer],1)}
    write_json(CHECK/'policy_numerics.json',stats)
    print('Base policy tables checked. Revised Figure 6 reads the full checkpoint and two-stage tables in checks/.',flush=True)
if __name__=='__main__':
    run()
