"""Paired sensitivity test using the width-study seed and new shrinkage clocks.
The schedule remains baseline. The two archive arms are reimplemented and
checked, then matched in conditional mean decay, conditional on the old state.
All outputs stay in this review folder.
"""
from pathlib import Path
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import csv
ROOT=Path(__file__).resolve().parent
D=ROOT.parent/"paper_v1"/"data"/"closed_loop"
ARMS=("baseline","pull_only","normalized_pull","rate_weighted_round")
def run(job):
    width,spawn_key,arm=job
    n=256; eta=.01; lam=.0125; u=.00625
    draws=np.random.default_rng(np.random.SeedSequence(2026121715,spawn_key=(spawn_key,)))
    a=draws.normal(size=(n,width))
    a*=.08/np.linalg.norm(a,axis=1,keepdims=True)
    act=np.tanh(a); v=.0064*act/np.square(act).sum(axis=1,keepdims=True)
    b=np.full(n,-.25)
    w=np.einsum("ij,ij->i",v,act)
    worst=np.full(n,np.inf); pull_count=np.zeros(n,int)
    first=np.full(n,-1,int); decay_sum=np.zeros(n,float)
    steps=53000;follow=5000
    for lo in range(0,steps,256):
        block=(min(256,steps-lo),n)
        x=np.where(draws.random(block)<.5,1.,-1.)
        noise=.5*draws.standard_normal(block)
        coins=draws.random(block)
        for j,t in enumerate(x):
            i=lo+j+1
            prob=.5*(np.where(b+w>0,1-u,u)+np.where(b-w>0,1-u,u))
            q=b+t*w
            take=coins[j]<np.where(q>0,1-u,u)
            pull_count+=take
            if arm=="baseline": coeff=lam
            if arm=="pull_only": coeff=lam*take
            if arm=="normalized_pull": coeff=(lam/prob)*take
            if arm=="rate_weighted_round": coeff=lam*prob
            decay_sum+=eta*coeff
            shrink=(1.-eta*coeff) if np.ndim(coeff)==0 else (1.-eta*coeff)[:,None]
            de=eta*take*(-.65+1.5*t+noise[j]-q)
            dx=(de*t)[:,None]
            b+=de
            a=shrink*a+dx*v*(1.-act*act)
            v=shrink*v+dx*act
            np.tanh(a,out=act)
            w=np.einsum("ij,ij->i",v,act)
            margin=w-np.abs(b)
            first[(first<0)&(margin>0)]=i
            if i>=steps-follow:
                np.minimum(worst,margin,out=worst)
    assert np.isfinite(worst).all()
    if arm in ("baseline","pull_only"):
        with (D/"width_runs.csv").open("r",encoding="utf-8") as f:
            ref=[r for r in csv.DictReader(f) if int(r["width"])==width and r["arm"]==arm and float(r["eta"])==eta]
        assert len(ref)==n
        assert np.array_equal([int(r["pulls"]) for r in ref],pull_count)
        assert np.array_equal([int(r["hold"]) for r in ref],worst>0)
        assert np.allclose([float(r["final_w"]) for r in ref],w,rtol=0.,atol=1e-12)
    head=dict(width=width,arm=arm,n=n)
    data=[dict(**head,pair=i+1,first=first[i],hold=int(worst[i]>0),minimum=worst[i],
               final_w=w[i],final_b=b[i],pulls=pull_count[i],total_decay=decay_sum[i]) for i in range(n)]
    summ=dict(**head,ever=int((first>0).sum()),hold=int((worst>0).sum()),final=int((w>abs(b)).sum()),
              mean_decay=decay_sum.mean(),mean_pulls=pull_count.mean())
    print(summ,flush=True)
    return summ,data

def save(name,rows):
    with (ROOT/name).open("w",newline="",encoding="utf-8") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        out=list(pool.map(run,[(wid,i,a) for wid,i in [(4,3),(16,6)] for a in ARMS]))
    save("decay_summary.csv",[r for r,_ in out])
    save("decay_pairs.csv",[t for _,g in out for t in g])
