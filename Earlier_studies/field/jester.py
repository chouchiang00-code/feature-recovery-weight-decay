"""Prequential evaluation on observed ratings. Every action is archived for re-scoring."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[var]='1'
from pathlib import Path
import argparse, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from rule import Alarm, rates
from get_jester import HERE,load

ARMS='base monitor release pause lower off early uniform both monitor80 monitor98 swapped random linucb'.split()
N,T=128,19181
LOG=HERE/'actions'
def design(mode,n=N):
    # Per-run substreams make prefixes invariant to the number of runs requested.
    T=18095 if mode=='second' else 19181
    base=2026122707 if mode=='second' else 2026122701+int(mode=='shuffle')
    gen=[np.random.default_rng(s) for s in np.random.SeedSequence(base).spawn(n)]
    rows=np.array([g.permutation(T) for g in gen],np.int32).T.copy()
    cols=np.array([g.permutation(40) if mode=='shuffle' else np.arange(40) for g in gen])
    U=np.array([g.random(T) for g in gen]).T.copy()
    A=np.array([g.integers(8,size=T,dtype='u1') for g in gen]).T.copy()
    W=np.array([g.normal(0,.075,(16,32)) for g in gen])
    V=np.array([g.normal(0,.075,(8,16)) for g in gen])
    return rows,cols,U,A,W,V

def evaluate(arg):
    mode,arm,n,steps,save=arg
    now=time.monotonic()
    table=load(mode=='second')
    rows,cols,U,A,W,V=design(mode,n)
    B=np.zeros((n,8))
    I=np.arange(n)
    alarm=Alarm(n,8,dict(monitor80=.80,monitor98=.98).get(arm,.90))
    yoke=None
    if arm=='swapped':
        with np.load(LOG/f'{mode}_base.npz') as dat:
            yoke=dat['alarm'][I^1]
    if arm=='linucb':
        inv=np.broadcast_to(np.eye(33),(n,8,33,33)).copy()
        coeff=np.zeros((n,8,33))
    actions=np.empty((steps,n),'u1')
    greedy=np.zeros_like(actions)
    eps_sum=np.zeros(n)
    random_count=np.zeros(n,int)
    for t in range(steps):
        r=rows[t]
        x=table[r[:,None],cols[:,:32]]*.1
        if arm=='linucb':
            x=np.column_stack([x,np.ones(n)])
            ix=np.einsum('naij,nj->nai',inv,x)
            var=np.einsum('nai,ni->na',ix,x)
            pred=np.einsum('nai,ni->na',coeff,x)
            act=(pred+np.sqrt(np.maximum(var,0))).argmax(1)
            greedy[t]=pred.argmax(1)
        elif arm=='random':
            act=A[t]
        else:
            h=np.tanh(np.einsum('nkd,nd->nk',W,x))
            pred=B+np.einsum('nak,nk->na',V,h)
            greedy[t]=pred.argmax(1)
            eps,decay=rates(arm,t,alarm.start if yoke is None else yoke)
            eps_sum+=eps
            random_count+=U[t]<eps
            act=np.where(U[t]<eps,A[t],greedy[t])
            alarm.add(t+1,greedy[t])
        actions[t]=act
        # Single observed number. No other candidate rating is read for training.
        if arm=='random': continue
        y=table[r,cols[I,32+act]]*.1
        err=y-pred[I,act]
        if arm=='linucb':
            vec=ix[I,act]
            gain=vec/(1+var[I,act,None])
            inv[I,act]-=gain[:,:,None]*vec[:,None,:]
            coeff[I,act]+=gain*err[:,None]
        else:
            step=.02*err
            d=(step[:,None]*V[I,act])*(1-h*h)
            shrink=1-.02*np.asarray(decay)
            if shrink.ndim: shrink=shrink[:,None,None]
            W*=shrink
            V*=shrink
            V[I,act]+=step[:,None]*h
            B[I,act]+=step
            W+=d[:,:,None]*x[:,None,:]
    for v in (B,V,W): assert np.isfinite(v).all()
    if arm=='linucb': assert np.isfinite(coeff).all()
    record=dict(action=actions,greedy=greedy,alarm=alarm.start if yoke is None else yoke,
        extra=eps_sum-.0125*steps,coins=random_count,
        norm=np.sqrt((W*W).sum((1,2))+(V*V).sum((1,2))))
    if save:
        np.savez_compressed(LOG/f'{mode}_{arm}.npz',**record)
        print(mode,arm,round(time.monotonic()-now,1),flush=True)
    return record if not save else None

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--second',action='store_true')
    o=ap.parse_args()
    modes=['second'] if o.second else ['fixed','shuffle']
    length=18095 if o.second else T
    LOG.mkdir(exist_ok=True)
    with ProcessPoolExecutor(o.workers) as pool:
        list(pool.map(evaluate,[(m,k,N,length,True) for m in modes for k in ['base']]))
        list(pool.map(evaluate,[(m,k,N,length,True) for k in ARMS[1:] for m in modes]))

