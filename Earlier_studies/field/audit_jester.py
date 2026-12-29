"""Check all choices and scalar training replays independently from archived decisions."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
from get_jester import load, HERE
from pathlib import Path
import numpy as np
import csv
from jester import ARMS,design,T,N,LOG
def verify(mode):
    table=load(mode=='second')
    T=len(table)
    stats={(r['arm'],int(r['run'])):float(r['mean']) for r in
           csv.DictReader((HERE/'results/jester_runs.csv').open(encoding='utf-8')) if r['mode']==mode}
    r,c,u,chosen,w,v=design(mode)
    idx=np.arange(N)
    with np.load(LOG/f'{mode}_base.npz') as base:
        pred=base['greedy'][:35*256].reshape(35,256,N)
        counts=np.maximum.reduce([(pred==a).sum(1) for a in range(8)])
        def calc(q):
            hit=counts>=q*256
            return np.where(hit.any(0),256*(hit.argmax(0)+1),-1)
    for policy in ARMS:
        with np.load(LOG/f'{mode}_{policy}.npz') as saved:
            a=saved['action']
            scores=table[r,c[idx,32+a]]
            assert np.allclose(scores.mean(0),[stats[policy,i] for i in idx],atol=2e-10,rtol=0.)
            if policy=='random':
                assert np.array_equal(a,chosen)
                continue
            if policy=='linucb':
                # Direct normal equations instead of the rank-one inverse update.
                M=np.repeat(np.eye(33)[None],8,axis=0);rhs=np.zeros((8,33))
                for t in range(768):
                    x=np.r_[table[r[t,0],c[0,:32]]/10,1.]
                    scores_lin=[]
                    for j in range(8):
                        theta=np.linalg.solve(M[j],rhs[j])
                        sd=np.sqrt(x@np.linalg.solve(M[j],x))
                        scores_lin.append(theta@x+sd)
                    k=np.argmax(scores_lin)
                    assert k==a[t,0],(mode,policy,t,k,a[t,0])
                    M[k]+=np.outer(x,x);rhs[k]+=x*(scores[t,0]/10)
                continue
            t0=calc({'monitor80':.80,'monitor98':.98}.get(policy,.9))
            if policy=='swapped':t0=t0[idx^1]
            if policy in ('monitor','monitor80','monitor98','release','pause','both','swapped'):
                assert np.array_equal(t0,saved['alarm'])
            at=np.arange(T)[:,None]
            active=(t0>=0)&(at>=t0)
            pulsing=active&(at<t0+3000)
            eps=.0125
            if policy in ('monitor','monitor80','monitor98','swapped','both'):eps=np.where(pulsing,.2,.0125)
            if policy=='early':eps=np.where(at<3000,.20,.0125)
            if policy=='uniform':eps=np.where(at<12000,.059375,.0125)
            assert np.array_equal(a,np.where(u<eps,chosen,saved['greedy']))
            # Recalculate full selected paths, with matrix-vector operations.
            if policy in ('monitor','release','both','uniform','off'):
                i=0
                W=w[i].copy();V=v[i].copy();b=np.zeros(8)
                g=saved['greedy'][:,i]
                for t,act in enumerate(a[:,i]):
                    x=table[r[t,i],c[i,:32]]/10
                    h=np.tanh(W@x)
                    q=V@h+b
                    assert q.argmax()==g[t],(mode,policy,t)
                    lam=.01
                    if policy=='off':lam=0.
                    if policy in ('both','release') and active[t,i]:lam=.001
                    residual=scores[t,i]/10-q[act]
                    grad=np.outer(V[act]*(1-h**2),x)
                    W+=.02*(grad*residual-lam*W)
                    V-=.02*lam*V
                    V[act]+=.02*residual*h
                    b[act]+=.02*residual
    print(mode,'PASS every path re-scored, neural action masks, alarm timing, scalar runs and LinUCB prefix',flush=True)
if __name__=='__main__':
    for mode in ('fixed','shuffle','second'):verify(mode)
