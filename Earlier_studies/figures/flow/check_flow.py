"""Audit the balanced two-factor example against the paper and its saved histories.

Run with Python 3.12, NumPy and SciPy. The argument is an extracted ESM_2 folder,
or this directory containing the included example inputs. No stochastic run is
added. The full covariance is integrated independently of the stored summaries.
"""
from pathlib import Path
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.stats import norm
import numpy as np
import csv,json,sys,math

def solve(data):
    def rows(s):
        with (data/s).open(encoding='utf-8-sig',newline='') as stream:
            return [a for a in csv.DictReader(stream) if a['case']=='d2'
                    and float(a['eta'])==.01 and a['arm']=='early']
    args=json.loads((data/'frontier_protocol.json').read_text(encoding='utf-8-sig'))
    model,=[a for a in args['settings'] if a['tag']=='d2' and a['eta']==.01]
    m,g,u0,u,lam,sigma,b0,eta=[model[k] for k in ['m','g','base','cap','lam','sigma','b0','eta']]
    r1,r2=model['factors']
    assert (m,g,u0,u,lam,sigma,b0,eta,r1,r2)==(-.65,1.5,.00625,.1,.01,.5,-.25,.01,.08,.08)
    def drift(x):
        b,a,c=x
        s=u*(g-a*c)
        return np.array([u*(m-b),s*c-lam*a,s*a-lam*c])
    def system(_,x):
        b,a,c=x[:3]
        J=np.array([[-u,0,0],[0,-lam-u*c*c,u*(g-2*a*c)],[0,u*(g-2*a*c),-lam-u*a*a]])
        # Conditional on each context and a pull; integrate over reward noise.
        mu=u*np.array([m-b,(g-a*c)*c,(g-a*c)*a])
        V=-np.outer(mu,mu)
        for sign in (-1,1):
            v=np.array([1,sign*c,sign*a])
            e=m-b+sign*(g-a*c)
            V+=(u/2)*(e*e+sigma*sigma)*np.outer(v,v)
        P=x[3:].reshape(3,3)
        return np.r_[drift(x[:3]),(J@P+P@J.T+V).reshape(-1)]
    def crossing(t,x):return x[0]+x[1]*x[2]
    crossing.terminal=True
    crossing.direction=1
    solution=solve_ivp(system,(0,40),np.r_[b0,r1,r2,np.zeros(9)],method='DOP853',events=crossing,
                       rtol=2e-12,atol=1e-14,max_step=.2)
    assert solution.success
    t=float(solution.t_events[0][0]); x=solution.y_events[0][0]
    b,a,c=x[:3];n=np.array([1,c,a]);w=float(a*c)
    P=x[3:].reshape(3,3);gamma=float(n@drift(x[:3]))
    sd=math.sqrt(float(n@P@n))/gamma
    chi=lam-u0*g
    L=.50;M=-m
    h=2*u0*(1-u0);k=1-2*u0
    assert r1>0 and r2>0 and 0<r1*r2<-b0<=M and chi>0
    assert 0<L<=w<=M and m+(1-2*u)*g>=0 and m+k*(g-L)<L and h*(g-M)>lam
    assert gamma>0 and sigma>0 and np.linalg.eigvalsh(P).min()>-1.e-10
    # Additional check using the closed-form cap path in Section 5.
    A=u*g-lam
    def closed(y):
        h0=np.exp(-2*A*y)
        return m+(b0-m)*np.exp(-u*y)+1/(h0/(r1*r2)+u*(1-h0)/A)
    assert abs(brentq(closed,0,40)-t)<1.e-10
    H=5.;T=1.5*t;N=math.ceil(T/eta);R=math.ceil(H/eta)
    assert (N,R)==(2705,500) and T>t
    raw=rows('frontier_runs.csv');summaries=rows('frontier_summary.csv')
    assert len(raw)==2304 and len(summaries)==3
    report=[]
    paired_ids=set(range(1,769))
    assert args["n"]==768 and args["target_p"]==[.1,.5,.9]
    for p in [.1,.5,.9]:
        decision=[r for r in raw if float(r['p'])==p]
        s,=[r for r in summaries if float(r['p'])==p]
        assert len(decision)==len({int(r['pair']) for r in decision})==int(s['n'])==768
        assert {int(r['pair']) for r in decision}==paired_ids
        assert all(int(r['hold']) in (0,1) and int(r['n'])==768 for r in decision)
        assert all(int(r['hold'])<=int(r['final']) for r in decision)
        shift=float(np.sqrt(eta)*sd*norm.ppf(p))
        candidate=t+shift
        pulse=math.floor(candidate/eta)
        assert 0<=pulse<=N
        q=int(s['hold_n'])
        for r in [s]+decision:
            assert (int(r['window']),int(r['follow']),int(r['pulse']))==(N,R,pulse)
            assert abs(t-float(r['t_star']))<5.e-9 and abs(sd-float(r['sd_time']))<5.e-8
            assert abs((u-u0)*t-float(r['Bstar']))<1.e-9
            assert abs((u-u0)*eta*pulse-float(r['B']))<1.e-11
        assert q==sum(int(r['hold']) for r in decision)
        assert abs(q/768-float(s['hold']))<1.e-11
        report.append(dict(p=p,t_star=t,s_tau=sd,eta=eta,correction=shift,adjusted_time=candidate,
                   unrounded_updates=candidate/eta,pulse_steps=pulse,deadline=N,follow_steps=R,end=N+R,
                   checks=R+1,retained=q,n=768,retained_percent=100*q/768,cost=(u-u0)*eta*pulse))
    assert [f"{r['retained_percent']:.2f}" for r in report]==['9.38','49.74','89.06']
    assert [(r['pulse_steps'],r['retained']) for r in report]==[(1578,72),(1803,382),(2027,684)]
    print('Independent covariance ODE and analytic contact passed')
    print('gamma, contact time, timing scale, slope at contact',gamma,t,sd,w)
    print('baseline contraction margin, post-pulse margin',chi,h*(g-M)-lam)
    print('Pass counts',[(r['p'],r['pulse_steps'],r['retained'],r['retained_percent']) for r in report])
    return report

if __name__=='__main__':
    src=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
    data=src/'paper_v1/data/closed_loop' if (src/'paper_v1').exists() else src/'inputs'
    records=solve(data)
    out=Path(sys.argv[2]) if len(sys.argv)>2 else Path('pulse_values.csv')
    with out.open('w',encoding='utf-8',newline='') as io:
        w=csv.DictWriter(io,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader();w.writerows(records)
