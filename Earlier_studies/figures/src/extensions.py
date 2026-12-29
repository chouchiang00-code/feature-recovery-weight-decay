"""New and independently verified controls, kept out of archived cohorts."""
from __future__ import annotations
from pathlib import Path
import argparse
import copy
import json
import numpy as np
from scipy.integrate import solve_ivp
from model import branch, drift, events, policy, wilson
from replay import ROOT, sim, csvfile, putjson

SEED_INITIAL, SEED_UNIFORM, SEED_BOOT = 2026121712, 2026121750, 2026121751
LENGTH, N = 5000, 300
def load_schedule(src):
    import csv
    with (src/'schedule_runs.csv').open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

def simulate(rng, b, th, rho, steps, eps, save=0):
    """Independent implementation of update (3) on H1, matching the 2,000-step RNG blocks.

    Store every post-update decision for the first 'save' steps. At withdrawal
    the window is [off+1, off+save], never including the state at off.
    """
    trace = np.empty((save,N), bool)
    first = np.full(N,-1, dtype=int)
    for offset in range(0, steps, 2000):
        size = (min(steps-offset, 2000), N)
        X = np.where(rng.random(size)<.5, 1., -1.)
        U = rng.random(size)
        Z = rng.standard_normal(size)*.5
        for j, (x,u,z) in enumerate(zip(X,U,Z)):
            n = offset + j + 1
            w = th*rho
            action = u < policy(b, w, eps, x)
            error = (-.5+1.5*x+z) - (b+w*x)
            b = np.where(action, b+.02*error, b)
            th,rho = (th+.02*(np.where(action,error*rho*x,0.)-.01*th),
                      rho+.02*(np.where(action,error*th*x,0.)-.01*rho))
            if n<=save:
                _,trace[n-1]=events(th*rho,b)
                if n==save:
                    end = (b.copy(),(th*rho).copy())
            if n%20==0:
                first = np.where((first<0)&(th*rho>.5),n,first)
    return b, th*rho, first, trace, (end if save else None)

def original_check(state,b,th,rho,steps,eps):
    rng = np.random.default_rng(0)
    rng.bit_generator.state=state
    return sim.simulate_single_feature(rng, (N,), steps, 1.5, eps, .02, .01, -.5, .5,
               b, th, rho, w_rec=.5, check_every=20)

def retention(src, out):
    schedules = load_schedule(src)
    seeds = json.loads((src/'burst_rng.json').read_text())
    rows, stats, courses = [], [], []
    unif_seeds = np.random.SeedSequence(SEED_UNIFORM).spawn(3)
    boot = np.random.default_rng(SEED_BOOT)
    for ci,B in enumerate((75,150,300)):
        for arm in ('burst','uniform'):
            dd = [r for r in schedules if int(r['budget'])==B and r['schedule']==arm]
            assert len(dd)==N and [int(r['replicate']) for r in dd]==list(range(1,N+1))
            def v(k):
                return np.array([float(r[k]) for r in dd], dtype=np.float64)
            off = int(dd[0]['n_off'])
            b, th, rho = map(v, ('b_off','theta_off','rho_off'))
            assert np.array_equal(th*rho, v('w_off'))
            _,before = events(th*rho,b)
            rng = np.random.default_rng(unif_seeds[ci])
            if arm == 'burst':
                rng.bit_generator.state=seeds[str(B)]
            state=copy.deepcopy(rng.bit_generator.state)
            steps = (30000-off) if arm=='burst' else LENGTH
            final_b,final_w,first,d,(bL,wL)=simulate(rng,b,th,rho,steps,.008,LENGTH)
            if arm=='burst':
                # This window is a prefix of the same post-burst steps, NOT a new trajectory.
                np.testing.assert_array_equal(final_b,v('b'))
                np.testing.assert_array_equal(final_w,v('w'))
                late = (v('first_check')>off)|(v('first_check')<0)
                np.testing.assert_array_equal(first[late],np.where(v('first_check')[late]>0,
                        v('first_check')[late]-off,-1))
            else:
                ref=original_check(state,b,th,rho,steps,.008)
                np.testing.assert_array_equal(final_b,ref['theta0'])
                np.testing.assert_array_equal(final_w,ref['w'])
                np.testing.assert_array_equal(first,ref['first_cross_step'])
            w_event,d_end=events(wL,bL)
            np.testing.assert_array_equal(d[-1],d_end)
            d_frac=d.mean(axis=0)
            all_d=d.all(axis=0)
            for i in range(N):
                rows.append(dict(B=B,schedule=arm,replicate=i+1,off=off,end=off+LENGTH,
                        D_off=int(before[i]),b_end=bL[i],w_end=wL[i],W_end=int(w_event[i]),
                        D_end=int(d_end[i]),n_correct=int(d[:,i].sum()),fraction=d_frac[i],
                        all_correct=int(all_d[i])))
            for j in np.r_[0,1,np.arange(50,LENGTH+1,50)]:
                done=(d[j-1] if j else before)
                courses.append(dict(B=B,schedule=arm,offset=j,correct=int(done.sum()),n=N))
            row=dict(B=B,schedule=arm,off=off,end=off+LENGTH,n=N,window=LENGTH)
            for name,y in [('off_D',before),('end_D',d_end),('all_D',all_d),('end_W',w_event)]:
                row[name]=int(y.sum())
                row[name+'_lo'],row[name+'_hi']=wilson(row[name],N)
            # One sampling unit is an entire run, never a time point.
            means = d_frac[boot.integers(0,N,size=(10000,N))].mean(axis=1)
            row['fraction'] = d_frac.mean()
            row['frac_lo'],row['frac_hi'] = np.quantile(means,[.025,.975])
            stats.append(row)
            print(B,arm,off,'D at off, end, all, share:',int(before.sum()),int(d_end.sum()),
                  int(all_d.sum()),round(d_frac.mean(),5),flush=True)
    csvfile(out/'aligned_runs.csv',rows)
    csvfile(out/'aligned_summary.csv',stats)
    csvfile(out/'aligned_path.csv',courses)

def double_initial(out):
    eps=.012
    w,b,valid=branch(eps)
    assert valid and np.linalg.norm(drift(0,(b,np.sqrt(w),np.sqrt(w)))) < 1e-14
    rng = np.random.default_rng(SEED_INITIAL)
    seed=copy.deepcopy(rng.bit_generator.state)
    obs, paths, summary = [], [], []
    for name,b0,w0 in [('low',-.5,.0013),('high',float(b),float(w))]:
        initial = (np.full(N,b0),np.full(N,np.sqrt(w0)),np.full(N,np.sqrt(w0)))
        ref=original_check(seed,*initial,30000,eps)
        rng.bit_generator.state=seed
        bT,wT,first,_,_=simulate(rng,*initial,30000,eps)
        for y,k in [(bT,'theta0'),(wT,'w'),(first,'first_cross_step')]:
            np.testing.assert_array_equal(y,ref[k])
        W,D=events(wT,bT)
        for i in range(N):
            obs.append(dict(group=name,pair=i+1,b0=b0,w0=w0,b_T=bT[i],w_T=wT[i],
                            W_T=int(W[i]),D_T=int(D[i]),first_check=int(first[i])))
        summary.append(dict(group=name,n=N,b0=b0,w0=w0,W_T=int(W.sum()),D_T=int(D.sum()),
                            w_median=float(np.median(wT)),w_min=wT.min(),w_max=wT.max()))
        print(name,'W_T,D_T',W.sum(),D.sum(),'of',N,flush=True)
        # Only the deterministic illustration starts with a small displacement.
        bd,wd = (b0,w0) if name=='low' else (b0+.075,w0-.105)
        t=np.unique(np.r_[0,np.geomspace(.01,600,450),1,10,100,600])
        y0=[bd,np.sqrt(wd),np.sqrt(wd)]
        flow=solve_ivp(drift,[0,600],y0,t_eval=t,method='DOP853',rtol=1e-11,atol=1e-13)
        check=solve_ivp(drift,[0,600],y0,t_eval=t,method='RK45',rtol=1e-10,atol=1e-12)
        assert flow.success and check.success
        np.testing.assert_allclose(flow.y,check.y,atol=1e-8,rtol=1e-8)
        bs,ts,rs=flow.y
        ws=ts*rs
        assert np.all(bs-ws<0) and np.all((bs+ws>0) if name=='high' else (bs+ws<0))
        for j,z in enumerate(t):
            paths.append(dict(group=name,steps=z/.02,t=z,b=bs[j],w=ws[j],
                    q_plus=bs[j]+ws[j],q_minus=bs[j]-ws[j]))
    csvfile(out/'init_runs.csv',obs)
    csvfile(out/'init_summary.csv',summary)
    csvfile(out/'init_drift.csv',paths)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'validation/replay')
    p.add_argument('--out',type=Path,default=ROOT/'validation/additional')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    retention(args.source,args.out)
    double_initial(args.out)
    putjson(args.out/'protocol.json',dict(
        scope='New validation only. No pooling with author cohorts.', N=N, eta=.02, g=1.5,
        m=-.5, sigma=.5, lam=.01, initialization={'seeds':SEED_INITIAL,'n_steps':30000,
        'epsilon':.012,'H0':False,'common_random_numbers':True,'check_every':20,
        'SGD':'Exact equilibrium for high. b=-0.5,w=0.0013 for low. Equal positive factors.',
        'ODE':'Eq. (4). High-only perturbation db=+0.075, dw=-0.105. DOP853 checked by RK45.'},
        after_withdrawal={'post_update':True,'length':LENGTH,'epsilon':.008,
        'burst':'Original replay RNG at start of phase 2. Full end state rechecked.',
        'uniform_seeds':SEED_UNIFORM,'spawn_order':[75,150,300],'bootstrap_seed':SEED_BOOT,
        'resampling':'10000 within-arm whole-run resamples, percentile 95% interval for the average share.',
        'independent_arms':True,'D_end':'b+w>0 and b-w<=0','all_correct':'D true for all 5000 updates',
        'archive_comparison':'Separate cohorts. Matching time since withdrawal does not match time since switch.'}))
if __name__=='__main__':
    main()
