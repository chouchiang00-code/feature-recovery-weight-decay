"""Rebuild plot-ready data from the evidence. Fail closed on any inconsistency."""
import math
from fractions import Fraction
import numpy as np
import pandas as pd
from scipy.integrate import quad, simpson
from scipy.stats import binom
from model import budget, events, first_check, grid, wilson, branch, bounds, coexist, theory_steps, policy, drift
from paths import DATA, D, REPLAY, NEW, DER, CHECK, get, read_json, write_json, save_frame
from itertools import product

def near(x,y,tol=1e-11,atol=0):
    np.testing.assert_allclose(x,y,rtol=tol,atol=atol,equal_nan=True)

def verify_model():
    e=np.array([.008,.010,.012,1/75,.016])
    assert coexist(e,.01).tolist()==[False,False,True,False,False]
    # Guard against roundoff right on both equality boundaries.
    F=Fraction
    for eps,expected in zip([F(8,1000),F(1,100),F(12,1000),F(1,75),F(16,1000)],
                              [False,False,True,False,False]):
        assert (eps*F(3,4)<F(1,100)<min(1-eps/2,eps))==expected
    wh,bh,ok=branch(.012)
    near([wh,bh],[.66164,.32830],atol=5e-6)
    near(drift(0,[bh,np.sqrt(wh),np.sqrt(wh)]),[0,0,0],atol=2e-15)
    w,b,v=branch(e)
    near(b[0]-w[0],.5,atol=1e-15)
    assert v.tolist()==[False,False,True,True,True]
    z=pd.DataFrame(dict(epsilon=e,lam=.01,lower=bounds(e)[0],upper=bounds(e)[1],
            w_candidate=w,b_candidate=b,q_plus=b+w,q_minus=b-w,admissible=v,
            blind_exponentially_stable=e*1.5/2<.01,coexistence=coexist(e,.01)))
    save_frame(z,'equilibria.csv')
    for a,t in zip([(.5,.5),(.5,-.5),(.6,.7),(.6,0)],[(0,1),(0,0),(1,0),(1,1)]):
        assert events(*a)==t
    assert events(.35,0,.35)==(0,1) and events(.36,0,.35)==(1,1)
    assert policy(.5,.5,.008,-1)==.004 and policy(-.5,.5,.008)==.004
    assert not first_check(-1,1000) and not first_check(np.nan,1000) and first_check(20,20)
    for s,decay,hi in [(0,.01,.1),(-.01,.01,.1),(.8,.01,.1),(.02,.006,.1),(.1,.1,.1),(.02,.01,5)]:
        try: budget(s,decay,hi=hi)
        except ValueError: continue
        raise AssertionError('Invalid benchmark accepted')
    near(budget(.05,.02),106.7,atol=.05)
    near(budget(.1,.01,wc=.25)*.02,1.1686,atol=.00005)
    near(budget(.1*np.exp(-1),.01),108.9,atol=.05)
    assert [len(grid(k,30000-k)) for k in (781,1562,3125)]==[1499,1499,1499]
    assert math.isclose(.4*(1.5-.5)/.01,40) and math.isclose(.4*1.5/.01,60)

def schedules():
    t=get(DATA/'table4_schedules.csv')
    rows=get(REPLAY/'schedule_runs.csv')
    match=read_json(REPLAY/'exp4.json')
    assert match['match']=='exact' and match['series_fields']==10818
    assert len(rows)==1800 and not rows.duplicated(['budget','schedule','replicate']).any()
    W,D0=events(rows.w,rows.b)
    rows['W']=W.astype(int)
    rows['D']=D0.astype(int)
    rows['ever']=first_check(rows.first_check,30000).astype(int)
    rows['joint']=np.select([W&D0,W&~D0,~W&D0],['both','coefficient only','decision only'],default='neither')
    stats=[]
    for r in t.itertuples():
        arm,rB=r.schedule_type,r.nominal_B
        z=rows[(rows.budget==rB)&(rows.schedule==arm)].sort_values('replicate')
        assert len(z)==300 and (z.n_off==r.burst_steps).all()
        if arm=='burst':
            off=round(rB/.096)
            assert r.burst_steps==off
            assert r.eps_sched==.2
            ticks=grid(off,30000-off)
            times=grid(off,30000-off,every=100)
        else:
            ticks=grid(30000)
            times=grid(30000,every=100)
            near(r.eps_sched,.008+2*rB/30000)
        np.testing.assert_array_equal(np.r_[0,times],D['exp4_schedules']['time_series'][f'B{rB}_{arm}']['steps'])
        assert np.isin(z.first_check,np.r_[-1,ticks]).all()
        near([z.ever.mean(),z.W.mean()],[r.ever_crossed_rate,r.final_rec_rate])
        near(wilson(z.W.sum(),300),[r.final_rec_ci95_low,r.final_rec_ci95_high],atol=1e-14)
        near(np.percentile(z.w,[25,50,75]),[r.final_w_q25,r.final_w_median,r.final_w_q75])
        costs=dict(actual_extra_pulls_win=z.window_pulls-.004*z.n_off,
                   actual_total_pulls=z.total_pulls,cumulative_regret=z.regret)
        for k,x in costs.items():
            near([np.mean(x),np.std(x,ddof=1)],[getattr(r,k+'_mean'),getattr(r,k+'_std')])
        entry=dict(B=rB,arm=arm,n=len(z),n_off=r.burst_steps,grid_last=ticks[-1],
                   regret=r.cumulative_regret_mean,sd=r.cumulative_regret_std,
                   window_extra=r.actual_extra_pulls_win_mean,pulls=r.actual_total_pulls_mean)
        for k in ['ever','W','D']:
            entry[k]=int(z[k].sum())
            entry[k+'_lo'],entry[k+'_hi']=wilson(entry[k],len(z))
        for k in ('both','coefficient only','decision only','neither'):
            entry[k.replace(' ','_')]=int((z.joint==k).sum())
        assert sum(entry[k] for k in ('both','coefficient_only','decision_only','neither'))==len(z)
        stats.append(entry)
    f=pd.DataFrame(stats)
    assert f.ever.tolist()==[16,0,300,17,300,300] and f.W.tolist()==[13,0,246,17,242,300]
    assert f.regret.round().tolist()[-2:]==[1108,7955]
    save_frame(f,'schedules.csv')
    save_frame(rows,'joint_states_replay.csv')
    return f

def calibration():
    runs=get(DATA/'exp9_first_passage.csv')
    cut=get(DATA/'table9_budget_calibration.csv')
    q=get(DATA/'table9_budget_summary.csv')
    follow=get(DATA/'table9_budget_followup.csv')
    assert len(runs)==9216 and len(cut)==81 and len(q)==9 and len(follow)==27
    assert not runs.duplicated(['s0','lambda','replicate']).any()
    rows,ps=[],[]
    for s,la in product([.02,.05,.15],[.0075,.02,.06]):
        def cell(df):
            return df[(df.s0==s)&(df['lambda']==la)]
        d=cell(runs)
        den=len(d)
        assert den==1024 and d.replicate.nunique()==den
        cap=float(budget(s,la))
        z=cell(q).iloc[0]
        near(cap,z.b_star)
        assert z.max_steps==math.floor(2*cap/.096) and (d.max_steps==z.max_steps).all()
        times=d.first_cross_step.to_numpy()
        ever=first_check(times,d.max_steps.to_numpy())
        assert (~ever).sum()==z.n_censored
        observed=np.sort(times[ever])*.096
        def order(rank):
            return observed[rank-1] if rank<=len(observed) else np.nan
        lower=int(binom.ppf(.025,den,.5))
        upper=int(binom.ppf(.975,den,.5))+1
        assert (lower,upper)==(481,544)
        stat={'b'+str(k):order(math.ceil(k*den/100)) for k in [10,50,90]}
        stat.update(b50_lo=order(lower),b50_hi=order(upper))
        for k,v in stat.items():
            near(v,z[k])
        # Missing observations would still contribute to the denominator.
        assert z.n_censored==0, 'Reassess the caption and quantiles before plotting any censored setting'
        c=cell(cut).sort_values('ratio')
        near(c.ratio,[.5,.65,.8,.9,1,1.1,1.25,1.5,2])
        counts=[]
        for r in c.itertuples():
            last=math.floor(r.ratio*cap/.096)
            count=int(first_check(times,last).sum())
            assert last==r.cutoff_steps and count==r.crossed and den==r.n
            low,high=wilson(count,den)
            near([count/den,low,high,last*.096],[r.p_cross,r.ci_low,r.ci_high,r.nominal_budget],atol=1e-14)
            counts.append(count)
            ps.append(dict(s0=s,lam=la,r=r.ratio,steps=last,achieved_ratio=last*.096/cap,
                       n=den,crossed=count,rate=count/den,lo=low,hi=high))
        assert np.all(np.diff(counts)>=0)
        rows.append(dict(s0=s,lam=la,Bstar=cap,n=den,**stat,at_one=counts[4]/den,
                         q50=stat['b50']/cap,q90=stat['b90']/cap,
                         q50lo=stat['b50_lo']/cap,q50hi=stat['b50_hi']/cap))
    df=pd.DataFrame(rows)
    near(df.Bstar.values.reshape(3,3).round(1),[[127.4,140.6,211.8],[96.5,106.7,162.8],[59.2,65.9,103.6]])
    assert sum(df.q50hi<1)==7 and np.all(df.q50<1)
    near((1-df.q50).mean()*100,2.38,atol=.005)
    for r in follow.itertuples():
        assert r.n==512 and r.horizon==30000 and r.seed==2026120902
        assert r.horizon_count-r.burst_count==r.late_only_count>=0
        assert r.horizon_count>=r.final_count
        assert math.floor(r.ratio*budget(r.s0,r.lam)/.096)==r.burst_steps
        for kind in ['burst','horizon','final']:
            k=getattr(r,kind+'_count')
            near([k/r.n,*wilson(k,r.n)], [getattr(r,kind+'_'+att) for att in ['p','lo','hi']],atol=1e-14)
    f=follow[follow.ratio==1].copy()
    assert f[(f.s0==.05)&(f.lam==.02)].iloc[0][['burst_count','horizon_count','final_count','late_only_count']].tolist()==[286,306,171,20]
    save_frame(pd.DataFrame(ps),'cutoffs.csv')
    save_frame(df,'quantiles.csv')
    save_frame(f,'followup_r1.csv')
    return df

def multi():
    d=get(DATA/'equal_budget_control_runs.csv')
    z=get(DATA/'equal_budget_control.csv')
    assert len(d)==3200 and not d.duplicated(['position','schedule','pair']).any()
    assert (z.n==200).all() and (z.expected_forced_pulls==1200).all() and (z.horizon==15000).all()
    c=(.01-.9*.008/16*1.5)/(.1*1.5-.01)
    weights=(1+c)**np.arange(8)
    lengths=np.diff(np.rint(1200*np.cumsum(weights)/weights.sum()).astype(int)*10,prepend=0)
    assert lengths.tolist()==[1180,1270,1340,1440,1530,1640,1740,1860] and lengths.sum()==12000
    rows=[]
    for pos in range(1,9):
        ans=dict(position=pos)
        matched={}
        for arm in ('fixed','geometric'):
            zz=z[(z.position==pos)&(z.schedule==arm)].iloc[0]
            duration=lengths[pos-1] if arm=='geometric' else 1500
            end=lengths[:pos].sum() if arm=='geometric' else 1500*pos
            assert zz.block_steps==duration and zz.block_end==end
            a=d[(d.position==pos)&(d.schedule==arm)].sort_values('pair')
            np.testing.assert_array_equal(a.pair,np.arange(1,201))
            t=a.first_check.to_numpy()
            assert np.all((t==-1)|((t>0)&(t<=15000)&(t%10==0)))
            final=a.final_weight.to_numpy()>.5
            events_=dict(by_block=first_check(t,end),in_block=first_check(t,end)&(t>end-duration),
                         by_horizon=first_check(t,15000),final=final)
            assert (events_['by_horizon']|~final).all()
            matched[arm]=events_
            ans[arm+'_end']=end
            near(a.total_risky_pulls.mean(),zz.mean_total_risky_pulls)
            for k,v in events_.items():
                assert v.sum()==zz[k+'_n']
                near(v.mean(),zz[k+'_rate'])
                ans[arm+'_'+k]=int(v.sum())
        for k in matched['fixed']:
            dif=matched['geometric'][k].astype(int)-matched['fixed'][k].astype(int)
            ans[k+'_gain_n']=int((dif==1).sum())
            ans[k+'_loss_n']=int((dif==-1).sum())
            ans[k+'_net_pp']=100*dif.mean()
            ans[k+'_mcse_pp']=100*dif.std(ddof=1)/np.sqrt(200)
        rows.append(ans)
    positions=pd.DataFrame(rows)
    assert positions[positions.by_block_net_pp<0].position.tolist()==[1,2,3]
    totals=[]
    for k,f,g,se in [('by_block',844,1013,1.45),('by_horizon',871,1045,1.46),('final',547,687,1.62)]:
        assert (positions['fixed_'+k].sum(),positions['geometric_'+k].sum())==(f,g)
        se_raw=np.sqrt((positions[k+'_mcse_pp']**2).sum())/8
        near(se_raw,se,atol=.005)
        net=positions[k+'_net_pp'].mean()
        near(net,100*(g-f)/1600)
        totals.append(dict(event=k,n_pairs=1600,fixed_n=f,geometric_n=g,fixed_pct=f/16,
            geometric_pct=g/16,net_pp=net,mcse_pp=se_raw))
    save_frame(positions,'positions.csv')
    save_frame(pd.DataFrame(totals),'paired_totals.csv')
    f=get(DATA/'table6a_parallel_fixed_u.csv')
    rep=get(REPLAY/'parallel_runs.csv')
    counts=[]
    for r in f.itertuples():
        z=rep[rep.K==r.K]
        assert z.replicate.nunique()==len(z)==200
        ever=first_check(z.first_check,50000)
        counts.append(int(ever.sum()))
        near(ever.mean(),r.crossed_rate)
        near(np.percentile(z.first_check[ever],[25,50,75]),
             [r.crossing_time_q25,r.crossing_time_median,r.crossing_time_q75])
        if r.K<40:
            near(theory_steps(r.K),r.mf_crossing_steps)
        else:
            assert math.isnan(r.mf_crossing_steps)
    assert counts[-3:]==[187,29,2]
    f['success_n']=counts
    f['lo'],f['hi']=wilson(counts,200)
    save_frame(f,'parallel.csv')
    return totals

def gates():
    a=get(DATA/'paired_gate_control.csv')
    assert len(a)==a.pair.nunique()==300
    near(a.weight_at_switch,a.learned_theta_at_switch*a.learned_rho_at_switch)
    assert ((a.bias_at_switch+abs(a.weight_at_switch))<=0).all()
    w1=a.learned_final_w>.5
    w2=a.fixed_final_w>.5
    np.testing.assert_array_equal(w1,a.learned_final_recovery)
    np.testing.assert_array_equal(w2,a.fixed_final_recovery)
    assert first_check(a.fixed_first_check_above,300000).sum()==300
    assert not first_check(a.learned_first_check_above,300000).any()
    mat=np.array([[(~w1&~w2).sum(),(~w1&w2).sum()],[(w1&~w2).sum(),(w1&w2).sum()]])
    assert mat.tolist()==[[6,294],[0,0]]
    save_frame(pd.DataFrame(dict(learned=['below_or_equal','above'],fixed_fail=mat[:,0],fixed_pass=mat[:,1])),
               'gate_pairs.csv')
    b=get(DATA/'table2_ablation.csv')
    assert b[b.config=='fixed_policy'].recovered_count.iloc[0]==296
    th=get(DATA/'table1_threshold.csv')
    re=get(REPLAY/'threshold_runs.csv')
    for r in th.itertuples():
        z=re[re.eps==r.eps]
        ever=first_check(z.first_check,300000)
        assert len(z)==r.n_runs==300 and (z.w>.5).sum()==r.recovered_count
        near(ever.mean(),r.ever_crossed_rate)
        near(wilson(r.recovered_count,r.n_runs),[r.recovered_ci95_low,r.recovered_ci95_high],atol=1e-14)
        near(np.percentile(z.w,[25,50,75]),[r.final_w_q25,r.final_w_median,r.final_w_q75])
        if r.eps==.014:
            assert (ever.sum(),r.recovered_count)==(48,47)
    diag=D['exp2_ablation']['fixed_gate_diagnostic']
    zs=pd.DataFrame({'w':diag['trigger_w_sample'],'b':diag['trigger_theta0_sample']})
    assert len(zs)==300 and (zs.w+zs.b>0).all() and (zs.w<.5).sum()==288
    save_frame(zs,'first_preaction_trigger.csv')
    co=get(DATA/'table3_commitment.csv')
    assert (co.crossed_rate==1).all()
    good=co.T0>=5000
    m,inter=np.polyfit(co.T0[good],co.recovery_time_median[good],1)
    near([m,inter],[D['exp3_commitment']['ols_slope_T0_ge_5000'],D['exp3_commitment']['ols_intercept_T0_ge_5000']])
    near(.01/(.025*1.5-.01),D['exp3_commitment']['theoretical_slope'])
    return mat.tolist()

def integral():
    f=get(DATA/'table7_ode_check.csv')
    rows=[]
    for r in f.itertuples():
        u=r.u_bar
        if np.isinf(u):
            lim=math.log(.25*(1.5-.01)/(.01*(1.5-.25)))/3.
            near(lim,r.closed_budget)
            continue
        # Experiment 7 uses s_c=0.5 (w=0.25). u>1 is only a formal extension.
        def integrand(s):
            return (u-.004)/(s*(u*(1.5-s*s)-.01))
        integ,err=quad(integrand,.1,.5,epsabs=1e-12,epsrel=1e-12)
        x=np.linspace(.1,.5,100001)
        simp=simpson(integrand(x),x=x)
        near([integ,simp],[r.closed_budget,r.ode_budget],tol=1e-12)
        if u<=1:
            near(budget(.1,.01,hi=u,wc=.25,eta=1),r.closed_budget)
        rows.append(dict(u=u,feasible=(u<=1),archive_closed=r.closed_budget,archive_Simpson=r.ode_budget,
                         quad=integ,independent_Simpson=simp,delta=abs(integ-r.closed_budget)))
    save_frame(pd.DataFrame(rows),'quadrature.csv')
    return max(z['delta'] for z in rows)

def extra():
    a=get(NEW/'aligned_runs.csv')
    stats=get(NEW/'aligned_summary.csv')
    assert len(a)==1800 and len(stats)==6
    for r in stats.itertuples():
        z=a[(a.B==r.B)&(a.schedule==r.schedule)]
        assert len(z)==r.n==300 and (z.end-z.off==5000).all()
        near(z.n_correct/5000,z.fraction)
        np.testing.assert_array_equal(z.n_correct==5000,z.all_correct)
        W,D0=events(z.w_end,z.b_end)
        np.testing.assert_array_equal(W,z.W_end)
        np.testing.assert_array_equal(D0,z.D_end)
        assert int(z.D_off.sum())==r.off_D and int(z.D_end.sum())==r.end_D
        assert int(z.all_correct.sum())==r.all_D
    b=get(NEW/'init_runs.csv')
    assert len(b)==600 and not b.duplicated(['group','pair']).any()
    W,D0=events(b.w_T,b.b_T)
    np.testing.assert_array_equal(W,b.W_T)
    np.testing.assert_array_equal(D0,b.D_T)

def archive_consistency():
    """Compare the author's JSON tables with all ten archived CSV exports.
    The archived JSON has already been compared with the re-executed algorithms.
    """
    import io,csv,hashlib
    inventory={}
    for i in range(1,9):
        r=read_json(REPLAY/f'exp{i}.json')
        assert r['match']=='exact' and r['experiment']==i and not r['roundoff_only']
        a=D[next(k for k in D if k.startswith('exp'+str(i)+'_'))]
        names=['parallel_fixed_U','sequential_matched','relaxed_init_comparison'] if i==6 else ['rows']
        files=sorted(DATA.glob('table'+str(i)+'*.csv'))
        assert len(names)==len(files)
        for key,path in zip(names,files):
            x=io.StringIO()
            w=csv.DictWriter(x,fieldnames=a[key][0].keys(),lineterminator='\n')
            w.writeheader()
            w.writerows(a[key])
            raw=path.read_text(encoding='utf-8')
            assert raw==x.getvalue(),path
            inventory[path.name]=dict(experiment=i,section=key,rows=len(a[key]),
                sha256_LF=hashlib.sha256(raw.encode('utf-8')).hexdigest(),match='exact (LF-normalized)')
    controls=read_json(REPLAY/'controls.json')['tables']
    for filename,result in controls.items():
        actual=(DATA/filename).read_bytes().replace(b'\r\n',b'\n')
        assert hashlib.sha256(actual).hexdigest()==result['sha256_LF']
        inventory[filename]=result
    assert len(inventory)==17
    write_json(CHECK/'archived_csv.json',inventory)

def run():
    archive_consistency()
    verify_model()
    stats=schedules()
    q=calibration()
    totals=multi()
    gate=gates()
    err=integral()
    extra()
    report=dict(original_replications=[read_json(REPLAY/f'exp{i}.json')['match'] for i in range(1,9)],
                gate_2x2=gate,paired_totals=totals,calibration_p_min=float(q.at_one.min()),
                calibration_p_max=float(q.at_one.max()),q90min=float(q.q90.min()),q90max=float(q.q90.max()),
                quantile_mean_abs_relative_deviation=float((1-q.q50).abs().mean()),max_quad_gap=float(err),
                source='Read raw and archived records. Replays never increase n.',
                controls=read_json(REPLAY/'controls.json')['tables'])
    write_json(CHECK/'numerical.json',report)
    print('Numerical checks passed. Independent quadrature max absolute difference',err)
if __name__=='__main__':
    run()
