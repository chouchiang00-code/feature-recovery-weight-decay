"""Numerically check the hypotheses of the transverse limit at all six E1 designs."""
from pathlib import Path
import csv,math
from scipy.integrate import solve_ivp

def main():
    path=Path(__file__).resolve().parent/'raw/E1_informed.csv'
    rows=list(csv.DictReader(path.open(encoding='utf8')))
    assert len(rows)==6
    print('d,world,contraction_margin,contact_slope,crossing_speed,intercept_margin,capture_margin,contact_time')
    for row in rows:
        d=int(row['d'])
        m,g,sd=map(float,(row['m'],row['g'],row['sd']))
        L=.5
        M=-m
        cap=.1
        lo=1/160
        b0=-.25
        s0,lam,T=(.08,.01,35.) if d==2 else (.12,.0085,130.)
        w0=s0**d
        def F(w):return (g-w)*w**(1.-2./d)
        def field(t,y):
            b,w=y
            return cap*(m-b),d*w*(cap*F(w)-lam)
        def hit(t,y):return y[0]+y[1]
        hit.direction=1
        hit.terminal=True
        O=solve_ivp(field,[0,T],[b0,w0],events=hit,method='DOP853',atol=2e-14,rtol=3e-13,max_step=.1)
        assert O.success and len(O.t_events[0])==1
        t=O.t_events[0][0]
        b,W=O.y_events[0][0]
        gamma=sum(field(t,[b,W]))
        assert abs(t-float(row['tstar']))<1e-6 and abs(W-M+(b0-m)*math.exp(-cap*t))<1e-10
        # F is unimodal for d>2 and decreasing for d=2.
        at_peak=(d-2)*g/(2*d-2)
        chi=lam-lo*F(min(M,at_peak))
        c=2*lo*(1-lo)*min(F(L),F(M))-lam
        intercept=L-m-(1-2*lo)*(g-L)
        assert 0<w0<-b0<=M and g>M>0 and sd>0 and 8<t<T and 0<L<=W<=M
        assert (m+(1-2*cap)*g)>=0 and chi>0 and c>0 and intercept>0 and gamma>0
        print(str(d)+','+chr(65+int(row['world']))+','+','.join(f'{v:.10f}' for v in (chi,W,gamma,intercept,c,t)))
if __name__=='__main__': main()
