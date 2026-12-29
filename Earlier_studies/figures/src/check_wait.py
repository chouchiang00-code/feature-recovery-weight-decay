"""Check Fig. 2 against independent integration of the three-dimensional ODE."""
import numpy as np
from scipy.integrate import solve_ivp
import pandas as pd
from pathlib import Path
d=pd.read_csv(Path(__file__).resolve().parents[1]/'derived'/'waiting_contact.csv')
def solve(initial,rate,T):
    def rhs(t,x):
        b,z1,z2=x
        g=rate*(1.5-z1*z2)
        return [rate*(-.65-b),g*z2-.01*z1,g*z1-.01*z2]
    def ev(t,x):return x[0]+x[1]*x[2]
    return solve_ivp(rhs,(0,T),initial,method='DOP853',events=ev,atol=1e-14,rtol=1e-12,dense_output=True)
u0=[-.25,.08,.08]
base=solve(u0,.00625,120)
assert not len(base.t_events[0])
orig=solve(u0,.1,20)
t0=orig.t_events[0][0]
e=[]
for row in d.itertuples():
    c=solve(base.sol(row.wait),.1,20)
    assert len(c.t_events[0])==1
    t=c.t_events[0][0]
    x=c.sol(t0)
    e.append([abs(t-row.pulse_time),abs(row.cost-.09375*t),abs(row.score_gap+x[0]+x[1]*x[2]),abs(row.w_gap-np.prod(orig.sol(t0)[1:])+np.prod(x[1:])),abs(row.b_gap-orig.sol(t0)[0]+x[0])])
er=np.max(e,0)
print('Waiting ODE check',len(d),'cases, maximum absolute errors time, cost, gap, slope, intercept:',er)
assert er.max()<5.e-10

