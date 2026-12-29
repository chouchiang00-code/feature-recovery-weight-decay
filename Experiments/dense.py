"""E2: independent fully connected networks with hidden biases.
Seed IDs map to independent MT19937 streams inside Numba. No test observation enters training.
The padded matrix slots are never read by a layer. Evaluation uses the fixed balanced test set.
"""
from common import *
import math, time, sklearn
from sklearn.datasets import load_digits
W=16
P=64
N=12000
BURST=3000
STEP=100
TESTN=53
REPS=128
MASTER=2026122902
COLS='value90 all51 last90 fraction_positive_at_shift initial_gap gap_at_shift gap_at_end conditional_reward pulls cost endpoint_ratio b_end realized_reward norm_at_shift norm_at_end'.split()

def split_data(split):
    raw,y=load_digits(return_X_y=True)
    rng=np.random.default_rng(np.random.SeedSequence(MASTER,spawn_key=(split,)))
    ids=[rng.permutation(np.flatnonzero(y==i)) for i in (0,1)]
    te=np.concatenate([a[:TESTN] for a in ids])
    tr=np.concatenate([a[TESTN:] for a in ids])
    n0=len(ids[0])-TESTN
    assert not np.intersect1d(tr,te).size and len(np.unique(np.r_[tr,te]))==len(raw[y<2])
    mean=.5*(raw[tr[:n0]].mean(0)+raw[tr[n0:]].mean(0))
    var=.5*sum(np.square(raw[ix]-mean).sum(1).mean() for ix in (tr[:n0],tr[n0:]))
    X=(raw-mean)/np.sqrt(var/3.)
    return np.ascontiguousarray(X[tr]),np.ascontiguousarray(X[te]),n0,dict(train=tr.tolist(),test=te.tolist(),raw_sha256=digest(raw),label_sha256=digest(y),center=mean.tolist(),scale=float(np.sqrt(var/3.)))

@nb.njit(cache=True)
def init(L):
    A=np.zeros((L,W,P))
    bias=np.zeros((L,W))
    for ell in range(L):
        fan=P if ell==0 else W
        h=math.sqrt(6./(W+fan))
        for i in range(W):
            for j in range(fan):
                A[ell,i,j]=np.random.uniform(-h,h)
    c=math.sqrt(6./(W+1))
    v=np.random.uniform(-c,c,W)
    return A,bias,v,M

@nb.njit(cache=True)
def evaluate(x,A,bias,v,b,H,relu):
    L=A.shape[0]
    for j in range(P):
        H[0,j]=x[j]
    for ell in range(L):
        fan=P if ell==0 else W
        for i in range(W):
            a=bias[ell,i]
            for j in range(fan):
                a+=A[ell,i,j]*H[ell,j]
            H[ell+1,i]=max(a,0.) if relu else math.tanh(a)
    q=b
    for j in range(W):
        q+=v[j]*H[L,j]
    return q

@nb.njit(cache=True)
def change(A,bias,v,b,H,relu,err,decay,delta):
    # err is zero if unpulled. The old output weights feed back before mutation.
    L=A.shape[0]
    keep=1.-ETA*decay
    if err==0.:
        for i in range(W):
            v[i]*=keep
        for ell in range(L):
            fan=P if ell==0 else W
            for i in range(W):
                for j in range(fan):
                    A[ell,i,j]*=keep
        return b
    for i in range(W):
        delta[L-1,i]=v[i]*err
        v[i]=keep*v[i]+ETA*err*H[L,i]
    for ell in range(L-1,-1,-1):
        fan=P if ell==0 else W
        if ell>0:
            for j in range(W):
                delta[ell-1,j]=0.
        for i in range(W):
            a=H[ell+1,i]
            grad=delta[ell,i]*((1. if a>0 else 0.) if relu else (1.-a*a))
            bias[ell,i]+=ETA*grad
            if ell>0:
                for j in range(W):
                    delta[ell-1,j]+=A[ell,i,j]*grad
            for j in range(fan):
                A[ell,i,j]=keep*A[ell,i,j]+ETA*grad*H[ell,j]
    return b+ETA*err

@nb.njit(cache=True)
def test(X,A,bias,v,b,H,relu):
    pos=0.
    mean=0.
    val=0.
    for i in range(2*TESTN):
        sign=-1 if i<TESTN else 1
        q=evaluate(X[i],A,bias,v,b,H,relu)
        mean+=q*sign
        if q>0.:
            val+=M+sign*G
            pos+=1
    return val/(TESTN*(M+G)),mean/(2*TESTN),pos/(2*TESTN)

@nb.njit(cache=True)
def stream(seed,train,Y,n0,pre,L,relu):
    np.random.seed(seed)
    A0,h0,v0,b0=init(L)
    H=np.zeros((L+1,P))
    delta=np.zeros((L,W))
    _,gap0,_=test(Y,A0,h0,v0,b0,H,relu)
    size=pre+N+FOLLOW
    xs=np.empty(size,np.int64)
    sides=np.empty(size)
    coins=np.random.random(size)
    noises=np.random.standard_normal(size)
    for j in range(size):
        plus=np.random.random()<.5
        sides[j]=1. if plus else -1.
        xs[j]=np.random.randint(n0,train.shape[0]) if plus else np.random.randint(n0)
    for t in range(pre):
        q=evaluate(train[xs[t]],A0,h0,v0,b0,H,relu)
        pull=coins[t]<(1.-LO if q>0. else LO)
        err=(M+SIG*noises[t]-q) if pull else 0.
        b0=change(A0,h0,v0,b0,H,relu,err,.01,delta)
    _,shiftgap,fp=test(Y,A0,h0,v0,b0,H,relu)
    norm0=math.sqrt(np.sum(A0*A0)+np.sum(v0*v0))
    out=np.empty((5,15))
    trace=np.empty((5,1+FOLLOW//STEP,2))
    for arm in range(5):
        A,h,v,b=A0.copy(),h0.copy(),v0.copy(),b0
        value,earned,pulls,cost,npass=0.,0.,0.,0.,0
        for j in range(N+FOLLOW):
            t=j+pre
            u=LO
            if (arm==1 and j<BURST) or (arm==2 and N-BURST<=j<N):
                u=HI
            if arm==3 and j<N:
                u=LO+GAP*BURST/N
            cost+=ETA*(u-LO)
            lam=.001 if arm==4 else .01
            q=evaluate(train[xs[t]],A,h,v,b,H,relu)
            take=coins[t]<(1.-u if q>0. else u)
            mu=M+G*sides[t]
            err=0.
            if take:
                pulls+=1.
                value+=mu
                earned+=mu+SIG*noises[t]
                err=mu+SIG*noises[t]-q
            b=change(A,h,v,b,H,relu,err,lam,delta)
            k=j+1-N
            if k>=0 and k%STEP==0:
                ratio,gap,_=test(Y,A,h,v,b,H,relu)
                trace[arm,k//STEP,0]=ratio
                trace[arm,k//STEP,1]=gap
                npass+=int(ratio>=.90-1e-12)
        last=trace[arm,-1,0]
        norm=math.sqrt(np.sum(A*A)+np.sum(v*v))
        total=1+FOLLOW//STEP
        out[arm,:]=np.array([npass/total,(1.0 if npass==total else 0.0),(1.0 if last>=.90-1e-12 else 0.0),fp,gap0,shiftgap,trace[arm,-1,1],value,pulls,cost,last,b,earned,norm0,norm])
    return out,trace

@nb.njit(cache=True,parallel=True)
def simulate(seeds,X,Y,n0,pre,L,relu):
    out=np.empty((len(seeds),5,15))
    tr=np.empty((len(seeds),5,1+FOLLOW//STEP,2))
    for i in nb.prange(len(seeds)):
        out[i],tr[i]=stream(seeds[i],X,Y,n0,pre,L,relu)
    return out,tr

def gradcheck():
    # Independent vectorized forward pass and central differences, including biases.
    rng=np.random.default_rng(28191)
    for relu in (False,True):
        for L in (1,2,3):
            A=rng.normal(0,.14,(L,W,P))
            c=rng.normal(0,.1,(L,W))
            v=rng.normal(size=W)*.15
            x=rng.normal(size=P)
            H=np.zeros((L+1,P))
            def check():
                z=x
                for j in range(L):
                    z=A[j,:,:len(z)]@z+c[j]
                    z=np.maximum(z,0.) if relu else np.tanh(z)
                return M+v@z
            q=evaluate(x,A,c,v,M,H,relu)
            assert abs(q-check())<1e-12
            a,h,w=A.copy(),c.copy(),v.copy()
            b=change(a,h,w,M,H,relu,.63,.01,np.zeros((L,W)))
            assert abs(b-M-.63*ETA)<1e-14
            for orig,new,dec in ((A,a,.01),(v,w,.01),(c,h,0.)):
                for j in np.ndindex(orig.shape):
                    if orig is A and j[0]>0 and j[2]>=W:
                        continue
                    old=orig[j]
                    orig[j]=old+1.e-6
                    qp=check()
                    orig[j]=old-1.e-6
                    qm=check()
                    orig[j]=old
                    assert abs((new[j]-old)/ETA+dec*old-.63*(qp-qm)/2.e-6)<2.e-8
    print('All dense-network finite-difference checks passed.',flush=True)

def main():
    gradcheck()
    parts=[]
    tracks=[]
    data=[]
    start=time.monotonic()
    for split in (0,1):
        X,Y,n0,desc=split_data(split)
        data.append(desc)
        for pre in (5000,15000):
            for L in (1,2,3):
                for a in ('tanh','relu'):
                    base=MASTER+100000*split+pre+1000*L+int(a=='relu')*200
                    seeds=np.arange(base,base+REPS,dtype=np.int64)
                    o,tr=simulate(seeds,X,Y,n0,pre,L,a=='relu')
                    assert np.isfinite(o).all() and np.isfinite(tr).all()
                    df=pd.DataFrame(o.reshape(-1,len(COLS)),columns=COLS)
                    df.insert(0,'arm',np.tile(NAMES,REPS))
                    df.insert(0,'seed',np.repeat(seeds,5))
                    df.insert(0,'activation',a)
                    df.insert(0,'hidden',L)
                    df.insert(0,'pre',pre)
                    df.insert(0,'split',split)
                    parts.append(df)
                    tracks.append(tr.reshape(-1,1+FOLLOW//STEP,2))
                    print(split,pre,L,a,'pass fraction',np.round(o[:,:,0].mean(0),3),'time',round(time.monotonic()-start,1),flush=True)
    df=table(pd.concat(parts,ignore_index=True),RAW/'E2_dense.csv.gz')
    np.savez_compressed(RAW/'E2_checks.npz',traces=np.concatenate(tracks),steps=np.arange(N,N+FOLLOW+1,STEP))
    meta(RAW/'E2_design.json',master=MASTER,sklearn=sklearn.__version__,splits=data,trace_order='rows of E2_dense, checkpoint, [value / optimum, half score gap]',eta=ETA,baseline=LO,cap=HI,m=M,g=G,sigma=SIG,window=N,follow=FOLLOW,width=W,arms=NAMES,reps=REPS)
    assert df.seed.nunique()==24*REPS

if __name__=='__main__': main()
