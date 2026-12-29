"""Experiment 15. A width threshold for tanh networks and a clock ablation."""
from __future__ import annotations
from closed_loop_common import np, csv_out, log_protocol, numeric_summary, binary_summary, paired
from concurrent.futures import ProcessPoolExecutor
from math import sqrt, tanh, cosh, sinh
from scipy.optimize import brentq
import argparse

SEED = 2026121715
WIDTHS = (1, 2, 3, 4, 5, 8, 16, 32)
ETA = (.01, .0025)
M, G, SIG, BASE, CAP, LAM, N = -.65, 1.5, .5, .00625, .10, .0125, 256
K, H = 1-2*BASE, 2*BASE*(1-BASE)


def candidate(width):
    def kappa(t):
        return cosh(t)*sqrt(t/tanh(t))

    t = brentq(lambda x: (LAM + H*width*tanh(x)**2)*kappa(x) - H*G, 1e-10, 2.,
               xtol=1e-14)
    c = kappa(t)
    a = np.full(width, t)
    v = c*np.tanh(a)
    w = v @ np.tanh(a)
    b = M+K*(G-w)
    # Independent derivative check using the fixed informative probabilities.
    def drift(par):
        b = par[0]
        v, a = np.split(par[1:], 2)
        out = -LAM*par.copy()
        out[0] = 0.
        for x, p in ((1., 1-BASE), (-1., BASE)):
            hidden = np.tanh(x*a)
            residual = M+G*x-b-v@hidden
            out += .5*p*residual*np.r_[1.,hidden,v*(1-hidden**2)*x]
        return out
    z = np.r_[b, v, a]
    eps = 1.e-5
    hess = np.column_stack([(drift(z-eps*d)-drift(z+eps*d))/(2*eps)
                             for d in np.eye(z.size)])
    jacw = np.r_[np.tanh(a), v*(1-np.tanh(a)**2)]
    mixed = np.diag(1-np.tanh(a)**2)
    hww = np.block([[np.zeros_like(mixed), mixed],
                    [mixed, -2*np.diag(v*np.tanh(a))@mixed]])
    Hprof = LAM*(np.eye(2*width)-c*hww)+H*np.outer(jacw,jacw)
    Hnum = hess[1:,1:]-np.outer(hess[1:,0],hess[0,1:])/hess[0,0]
    assert np.linalg.norm(drift(z)) < 1.e-10
    np.testing.assert_allclose(Hnum, Hprof, atol=1.e-8, rtol=0.)
    assert np.linalg.eigvalsh(hess).min() > 0
    return dict(width=width, a=t, kappa=c, v=v[0], w=w, b=b, qplus=b+w, qminus=b-w,
                margin=min(b+w, w-b), admissible=int(b+w>0>b-w),
                det_block=1+2*t*tanh(t)-2*t/sinh(2*t),
                min_eigenvalue=np.linalg.eigvalsh(hess).min(),
                grad_norm=np.linalg.norm(drift(z)), hessian_error=np.abs(Hnum-Hprof).max())


def run(job):
    i, width, eta, arm = job
    rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(i,)))
    a = rng.normal(size=(N,width))
    a *= .08/np.linalg.norm(a,axis=1,keepdims=True)
    ha = np.tanh(a)
    v = .0064*ha/np.square(ha).sum(axis=1,keepdims=True)
    b = np.full(N,-.25)
    w = np.einsum("ij,ij->i",v,ha)
    np.testing.assert_allclose(w, .0064)
    pulse, steps, follow = [round(t/eta) for t in (30.,530.,50.)]
    pulls = np.zeros(N,int)
    bypulse = np.zeros(N,bool)
    good_steps = np.zeros(N,int)
    worst = np.full(N,np.inf)
    for block in range(0, steps, 256):
        size = min(steps-block,256)
        context = np.where(rng.random((size,N))<.5,1.,-1.)
        noise = SIG*rng.standard_normal((size,N))
        uni = rng.random((size,N))
        for j in range(size):
            k = block+j
            u = CAP if arm=="pulse" and k<pulse else BASE
            q = b+w*context[j]
            pull = uni[j] < np.where(q>0.,1.-u,u)
            pulls += pull
            err = eta*pull*(M+G*context[j]+noise[j]-q)
            # tanh(ax) = x tanh(a) on the binary input space.
            grad = (err*context[j])[:,None]
            decay = (1-eta*LAM*pull[:,None]) if arm=="pull_only" else 1-eta*LAM
            b += err
            a = decay*a + grad*v*(1.-ha*ha)
            v = decay*v + grad*ha
            np.tanh(a,out=ha)
            w = np.einsum("ij,ij->i",v,ha)
            if k<pulse:
                bypulse |= w>np.abs(b)
            if k+1>=steps-follow:
                margin = w-np.abs(b)
                good_steps += margin>0
                np.minimum(worst,margin,out=worst)
    assert np.isfinite(worst).all() and np.isfinite(w).all() and np.isfinite(b).all()
    common = dict(width=width,eta=eta,arm=arm)
    results = dict(by_pulse=bypulse,hold=worst>0,final=w>np.abs(b),share=good_steps/(follow+1),
                   min_margin=worst,final_w=w,final_b=b,pulls=pulls)
    records = [dict(**common,run=r+1,**{k:int(z[r]) if z.dtype==bool else z[r]
                                       for k,z in results.items()}) for r in range(N)]
    agg = dict(**common,n=N)
    for key, vec in results.items():
        agg.update((binary_summary if vec.dtype==bool else numeric_summary)(vec,key))
    return records,agg,results["hold"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=6)
    args = ap.parse_args()
    cc = [candidate(w) for w in WIDTHS]
    assert all(x["admissible"]==int(x["width"]>=4) for x in cc)
    csv_out("width_candidates.csv",cc)
    tasks = [(i*len(WIDTHS)+j,w,eta,arm) for i,eta in enumerate(ETA) for j,w in enumerate(WIDTHS)
             for arm in (("pulse","baseline","pull_only") if w in (4,16) and i==0 else ("pulse",))]
    log_protocol("width_protocol.json",seed=SEED,tasks=tasks,n=N,base=BASE,cap=CAP,lam=LAM,
                 charge="rate increment per round (30/eta pulse steps only)",noise=SIG,
                 pulse=30,terminal=530,last=50,m=M,g=G,initial_w=.0064,bias=-.25,input_norm=.08)
    trials,summary,groups = [],[],{}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for (i,w,eta,arm),(rows,s,h) in zip(tasks,ex.map(run,tasks)):
            trials.extend(rows)
            summary.append(s)
            groups[w,eta,arm]=h
            print(w,eta,arm,s["hold_n"],s["final_n"],flush=True)
    csv_out("width_runs.csv",trials)
    csv_out("width_summary.csv",summary)
    csv_out("width_paired.csv",[dict(width=w,eta=.01,n=N,a=a,b=b,
        **paired(groups[w,.01,a],groups[w,.01,b],"hold")) for w in (4,16)
        for a,b in (("pulse","baseline"),("pull_only","baseline"),("pulse","pull_only"))])


if __name__=="__main__":
    main()
