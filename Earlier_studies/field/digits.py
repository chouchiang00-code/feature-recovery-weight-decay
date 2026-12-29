"""Reproduce the two digits streams and add alarm and penalty interventions."""
import sys, time, json, hashlib, os, argparse, csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
from rule import Alarm,ErrorAlarm,rates
import numpy as np
DIR=Path(__file__).resolve().parent
ROOT=DIR.parent
sys.path.insert(0,str(ROOT/'paper_v1/code'))
import run_policy_transfer as p
LOG=DIR/'digits'
N=128
ARMS='base early late uniform off lower monitor release pause both error error_release null'.split()
def sim(job):
    batch,arm=job
    follow=batch>=2
    output=DIR/'follow' if follow else LOG
    then=time.monotonic()
    fname='neural_'+('replication_' if batch else '')+'protocol.json'
    prot=json.loads((ROOT/'paper_v1/data/closed_loop'/fname).read_text())
    if follow: prot['seed']=2026122703+batch
    config=prot['environments']['digits']
    ss=np.random.SeedSequence(prot['seed'],spawn_key=(p.ENVS.index('digits'),))
    r0,r1,r2=map(np.random.default_rng,ss.spawn(3))
    train,test,weights,meta=p.feature_sets('digits')
    assert config['data_sha256']==meta['data_sha256']
    if batch==3:
        from sklearn.datasets import load_digits
        raw,labels=load_digits(return_X_y=True)
        groups=[raw[labels==i][::-1] for i in [0,1]]
        tx=[x[:-53] for x in groups]
        center=.5*sum(x.mean(0) for x in tx)
        scale=np.sqrt(.5*sum(np.square(x-center).sum(1).mean() for x in tx)/3)
        train=(np.vstack(tx)-center)/scale
        test=(np.vstack([x[-53:] for x in groups])-center)/scale
        assert [len(x) for x in tx]==meta['training_class_counts']
    n0=meta['training_class_counts'][0]
    net=p.Net(r0,N,config['width'],train.shape[1],p.M)
    observe=Alarm(N,2)
    err=ErrorAlarm(N)
    total=np.zeros(N)
    extra=np.zeros(N)
    took=np.zeros(N,int)
    ok=np.zeros((5001,N),bool)
    first=np.full(N,-1,int)
    traced=[]
    def assess(t):
        Q=net.eval_set(test)
        ratio=((Q>0)@weights)/config['oracle']
        good=ratio>=.9-1.e-12
        if t>=12000: ok[t-12000]=good
        if t%250==0:
            first[(first<0)&good]=t
            norm=np.sqrt((net.W**2).sum((1,2))+(net.v**2).sum(1))
            gap=.5*(Q[:,53:].mean(1)-Q[:,:53].mean(1))
            false_neg=(Q[:,53:]<=0).mean(1)
            false_pos=(Q[:,:53]>0).mean(1)
            traced.append(np.stack([norm,gap,ratio,false_neg,false_pos,total.copy()]))
    for rng,steps,pre in ((r1,5000,True),(r2,17000,False)):
        for start in range(0,steps,128):
            size=min(128,steps-start)
            xclass=rng.random((size,N))<.5
            indices=rng.random((size,N))
            uniforms=rng.random((size,N))
            noise=rng.standard_normal((size,N))*p.SIG
            for j in range(size):
                t=start+j
                elapsed=t if pre else 5000+t
                if arm.startswith('error'):
                    eps,decay=rates(arm,elapsed,err.start)
                elif pre or arm=='null': eps,decay=.0125,.01
                elif arm in ('early_low','uniform_low'):
                    eps=rates(arm.split('_')[0],t,observe.start)[0]
                    decay=.001
                else: eps,decay=rates(arm,t,observe.start)
                c=xclass[j]
                row=np.where(c,indices[j]*(len(train)-n0)+n0,indices[j]*n0).astype(np.int64)
                x=train[row]
                q,h=net.forward(x)
                take=uniforms[j]<np.where(q>0,1-eps/2,eps/2)
                mu=p.M+(0. if pre or arm=='null' else p.G)*(2.*c-1)
                residual=mu+noise[j]-q
                err.add(elapsed+1,take,residual)
                if not pre:
                    observe.add(t+1,(q>0).astype(int))
                    total+=mu*take
                    took+=take
                extra+=(eps-.0125)/2
                if np.ndim(decay):
                    # The original network accepts scalar decay. Apply the vector
                    # version here using old parameters for both gradients.
                    ix=np.flatnonzero(take)
                    a=p.ET*residual[ix,None]
                    d=a*net.v[ix]*(1-h[ix]*h[ix])
                    net.W*=(1-p.ET*decay[:,None,None])
                    net.v*=(1-p.ET*decay[:,None])
                    net.b[ix]+=a[:,0]
                    net.W[ix]+=d[:,:,None]*x[ix,None,:]
                    net.v[ix]+=a*h[ix]
                else: net.update(x,h,residual,take,p.ET,decay)
                if not pre and arm!='null' and (t+1>=12000 or (t+1)%250==0): assess(t+1)
        net.check()
        if pre and not follow and not arm.startswith('error'):
            assert hashlib.sha256(b''.join(v.tobytes() for v in (net.W,net.v,net.b))).hexdigest()==config['state_sha256']
        if pre and arm!='null': assess(0)
        if arm=='null' and not pre: break
    if not follow and arm in ('base','off','early','late','uniform'):
        want=dict(base='baseline',off='no_decay').get(arm,arm)
        with (ROOT/'checks/checkpoint_pairs.csv').open(encoding='utf8') as stream:
            orig=[r for r in csv.DictReader(stream) if int(r['batch'])==batch and r['env']=='digits' and r['arm']==want]
        assert len(orig)==N
        for i,r in enumerate(orig):
            assert int(r['pair'])==i+1 and int(r['bad_steps'])==5001-int(ok[:,i].sum())
            assert int(r['hold21'])==int(ok[::250,i].all()) and abs(float(r['cum_reward'])-total[i])<1e-8
    if arm=='null':
        np.savez_compressed(output/f'{batch}_null.npz',err_start=err.start)
    else:
        np.savez_compressed(output/f'{batch}_{arm}.npz',ok=ok,traces=np.array(traced),start=observe.start,
                             err_start=err.start,cum=total,pulls=took,extra=extra,first=first)
    print(batch,arm,'seconds',round(time.monotonic()-then,1),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=4)
    opts=ap.parse_args()
    LOG.mkdir(exist_ok=True)
    with ProcessPoolExecutor(opts.workers) as pool:
        list(pool.map(sim,[(i,a) for a in ARMS for i in [0,1]]))
