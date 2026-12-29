"""Analytic witnesses and numerical checks independent of the manuscript code."""
from pathlib import Path
from math import exp,log,sqrt,cosh,tanh,sinh,pi,ceil
import csv,itertools,json,os
for k in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np
from scipy.integrate import quad,solve_ivp
from scipy.optimize import brentq
OUT=Path(__file__).resolve().parent
u,cap,g,M=.00625,.10,1.5,.65
p=1-u
k=1-2*u
h=2*u*p
def save(name,rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def root(f,a,b):
    return brentq(f,a,b,xtol=1e-14,rtol=1e-14)
def hessian_checks():
    rng=np.random.default_rng(2026121801)
    checks=[]
    for i in range(100):
        n,q=9,5
        G=rng.normal(size=n);G-=G.mean()
        J=rng.normal(size=(n,q))+rng.normal(size=q)
        J-=np.outer(G,(G@J)/(G@G))
        H=rng.normal(size=(n,q,q));H=(H+H.transpose(0,2,1))/2
        H+=3*G[:,None,None]*np.eye(q)[None,:,:]
        K=(G[:,None,None]*H).mean(axis=0)-np.cov(J,rowvar=False,bias=True)
        v=np.linalg.eigvalsh(K).max()
        for lam in (u*v*.8,u*v*1.2) if v>0 else (.01,):
            def grad(t):
                b,z=t[0],t[1:]
                HZ=H@z
                res=(b+M)+J@z+.5*(HZ@z)-G
                return np.r_[u*res.mean(),lam*z+u*(res@(J+HZ))/n]
            e=1.e-5
            y=np.r_[-M,np.zeros(q)]
            assert np.linalg.norm(grad(y))<1.e-12
            full=np.column_stack([(grad(y+e*dx)-grad(y-e*dx))/(2*e) for dx in np.eye(q+1)])
            S=full[1:,1:]-np.outer(full[1:,0],full[0,1:])/full[0,0]
            check=np.max(abs(S-lam*np.eye(q)+u*K))
            assert check<1e-8 and (np.linalg.eigvalsh(full).min()>0)==(lam>u*v)
            checks.append(check)
    return dict(tested=len(checks),max_abs_error=float(max(checks)))
def products():
    rows=[]
    for d in range(2,13):
        for w in ([.7] if d==2 else [.08,1.25]):
            z=w**(1/d)*np.ones(d)
            z[:2]*=-1
            lam=h*(g-w)*w**(1-2/d)
            deriv=(1-2/d)*(g-w)*w**(-2/d)-w**(1-2/d)
            target=sorted([2*lam]*(d-1)+[-d*h*w*deriv])
            def grad(a):
                prod=np.prod(a)
                return lam*a-h*(g-prod)*prod/a
            assert np.linalg.norm(grad(z))<1e-12
            e=1.e-6
            H=np.column_stack([(grad(z+e*dx)-grad(z-e*dx))/(2*e) for dx in np.eye(d)])
            err=np.max(abs(np.linalg.eigvalsh(H)-target))
            assert err<2e-8
            rows.append(dict(d=d,w=w,lam=lam,sign_consistent=int(abs(-M+k*(g-w))<w),
                        radial=-d*h*w*deriv,transverse=2*lam,max_abs_error=err))
    save("product_hessian.csv",rows)
    return dict(tested=len(rows),max_abs_error=float(max(x["max_abs_error"] for x in rows)))
def width():
    lam=.0125
    rows=[]
    kap=lambda t:cosh(t)*sqrt(t/tanh(t))
    for r in (1,2,3,4,5,8,16,32):
        w=lambda x:r*kap(x)*tanh(x)**2
        a=root(lambda x:lam*kap(x)-h*(g-w(x)),1e-9,2.)
        qminus=-M-g+lam*kap(a)/u
        # Solve for b-w=0 and the pull probability on the policy face.
        t=root(lambda x:2*w(x)+lam*kap(x)/p-(g-M),1e-9,2.)
        neg=lam*kap(t)/(M+g)
        grad2=r*(tanh(t)**2+(kap(t)*tanh(t)/cosh(t)**2)**2)
        qI=.5*(neg-u)*(M+g)*(1+grad2)
        qA=.5*(neg-p)*(M+g)*(1+grad2)
        rows.append(dict(width=r,interior_candidate=w(a),qminus=qminus,face_w=w(t),
           implied_pull=neg,mix=(neg-u)/(1-2*u),dot_qminus_I=qI,dot_qminus_all=qA,
           admissible_mixture=int(u<neg<p)))
        assert (u<neg<p)==(r<4)==(qminus>0)
    save("width_face.csv",rows)
def moving():
    lam=.01; b0=-.25; W=.44; L=.43
    K=g-lam/cap; A=cap*g-lam
    t=-log((M-W)/(M+b0))/cap
    w0=K/(1+(K/W-1)*exp(2*A*t))
    tf=log(M*(K-w0)/(w0*(K-M)))/(2*A)
    gamma=-cap*(M-W)+2*W*(cap*(g-W)-lam)
    assert 0<w0<-b0 and L<W<M<K/2 and h*(g-M)>lam and -M+k*(g-L)<L
    assert lam>u*g and gamma>0 and -M+(1-2*cap)*g>0
    # Negative q(0), q''>0 before contact, and q(t)=0 make this the first zero.
    assert abs(-M+(M+b0)*exp(-cap*t)+K/(1+(K/w0-1)*exp(-2*A*t)))<1e-13
    return dict(W=W,b0=b0,w0=w0,L=L,gamma=gamma,contact=t,fixed=tf,
                B=(cap-u)*t,Bfixed=(cap-u)*tf,percent_over=100*(tf/t-1))
def aligned():
    # A genuinely common parameter set across all three products.
    G=2.;m=-.8;D=-m;w0=.01;lam=.013
    rows=[]
    for d in range(2,5):
        init=w0**(1/d);sb=D**(1/d)
        F=lambda w:(G-w)*w**(1-2/d) if d>2 else G-w
        peak=G*(d-2)/(2*d-2)
        chi=lam-u*F(min(D,peak))
        suff=min(h,cap)*F(D)-lam
        assert min(chi,suff,m+(1-2*cap)*G,D-m-k*(G-D))>0
        low=0. if d==2 else root(lambda s:cap*(G-s**d)*s**(d-2)-lam,0.,sb)
        assert init>low
        nu=2*d-2
        tc=log((low**(-nu)+u/lam)/(init**(-nu)+u/lam))/(nu*lam) if d>2 else float("inf")
        for t0 in (0.,10.,20.,30.,60.,90.):
            s=((init**(-nu)+u/lam)*exp(nu*lam*t0)-u/lam)**(-1/nu)
            time=quad(lambda a:1/(a*(cap*F(a**d)-lam)),s,sb,epsabs=1.e-11,epsrel=1.e-11)[0] if s>low else float("inf")
            assert (t0<tc)==np.isfinite(time)
            rows.append(dict(d=d,init=init,w0=w0,lam=lam,g=G,m=m,baseline=u,cap=cap,
                chi=chi,end_slack=suff,s_dagger=low,Tc=tc,T0=t0,time=time,B=(cap-u)*time))
    save("matched_depth.csv",rows)
def equality():
    lam=u*g
    return dict(lam=lam,wI=g-lam/h,qplus=g-M-lam/p,qminus=-M-g+lam/u)
def parity():
    xs=np.array(list(itertools.product([-1.,1.],repeat=3)))
    target=xs.prod(axis=1)
    ww=xs[xs[:,0]>0]; t=.65; amp=.60
    read=amp*ww.prod(axis=1)/(tanh(3*t)-3*tanh(t))
    pred=np.tanh(xs@(t*ww).T)@read
    norm=((t*ww)**2).sum()+(read**2).sum()
    assert np.max(abs(pred-amp*target))<1e-12 and -M+np.max(pred)<0
    return dict(t=t,amp=amp,normsq=norm,qmax=-M+np.max(pred),u=cap,lam=.01,
      D_lower=(2*g*amp-amp**2)/norm,risk_zero=cap*g*g/2,
      risk_witness=(cap*(g-amp)**2+.01*norm)/2)
def atom():
    # Explicit conservative all-safe prefix for the extended hitting-time argument.
    d=3;eta=.01;lam=.0085;sig=.5;sinit=.12;L=3.
    r=1-eta*lam/2
    C0=2*(M+g+L+1)
    C=C0+2/(np.e*(1-r**(d-2)))
    cutoff=min(1,(lam/(2*C))**(1/(d-2)),
            (sqrt(2*pi)*eta*sig*(1-r**d)/(8*r**d))**(1/d))
    K=ceil(log(cutoff/sinit)/log(1-eta*lam))+1
    a=sinit*(1-eta*lam)**K
    tail_bound=2*exp(-L**2/(2*sig**2))/(1-exp(-L/sig**2))
    entry_bound=2*a**d*r**d/(sqrt(2*pi)*eta*sig*(1-r**d))
    assert tail_bound<.25 and entry_bound<.25 and a**(d-2)*C<lam/2
    return dict(K=K,a=a,C=C,envelope_error=tail_bound,entry_bound=entry_bound,
           log10_conservative_lower_bound=(K*log(1-cap)+log(.5))/log(10))
if __name__=="__main__":
    out=dict(equality=equality(),moving=moving(),parity=parity(),atom=atom(),
             T1=hessian_checks(),T2=products())
    aligned(); width()
    s=json.dumps(out,indent=2,ensure_ascii=False)
    (OUT/"witnesses.json").write_text(s,encoding="utf-8")
    print(s)
