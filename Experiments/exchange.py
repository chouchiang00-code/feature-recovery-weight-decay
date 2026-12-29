"""Exploratory E1 diagnostic. Recreate full observed paths for own and exchanged durations."""
from common import *
from unknown import WORLDS
from analyse import wilson
import time
@nb.njit(cache=True,parallel=True)
def replay(seeds,d,m,g,sd,eta,lengths):
    N=round((35. if d==2 else 130.)/eta)
    H=round(50./eta)
    keep=1.-eta*(.01 if d==2 else .0085)
    obs=np.empty((len(seeds),lengths.shape[1],4))
    for j in nb.prange(len(seeds)):
        np.random.seed(seeds[j])
        signs=np.random.random(N+H)
        coins=np.random.random(N+H)
        noise=np.random.standard_normal(N+H)
        for r in range(lengths.shape[1]):
            s=.08 if d==2 else .12
            b=-.25
            pulls=0
            checks=0
            for t in range(N+H):
                u=HI if t<lengths[j,r] else LO
                x=1. if signs[t]<.5 else -1.
                grad=s if d==2 else s*s
                score=b+grad*s*x
                s*=keep
                if coins[t]<(1.-u if score>0. else u):
                    pulls+=1
                    err=m+g*x+noise[t]*sd-score
                    b+=eta*err
                    s+=eta*grad*x*err
                if t+1>=N and (s*s if d==2 else s*s*s)>abs(b):
                    checks+=1
            obs[j,r,0]=1. if checks==H+1 else 0.
            obs[j,r,1]=checks/(H+1)
            obs[j,r,2]=pulls
            obs[j,r,3]=s
    return obs
def main():
    df=pd.read_csv(RAW/'E1_validation.csv.gz')
    rng=np.random.default_rng(2071200021)
    pairs=[]
    controls=[]
    for (d,j,eta),g in df.groupby(['d','world','eta']):
        schedules=g.pivot(index='seed',columns=['a','rule'],values='cap_steps').sort_index()
        seeds=schedules.index.to_numpy()
        n=len(seeds)
        assert n==2048
        own=schedules.to_numpy(dtype=np.int64)
        other=own[np.arange(n)^1]
        assert (own.reshape(-1,2,4).sum(1)==other.reshape(-1,2,4).sum(1)).all()
        rates=np.ascontiguousarray(np.c_[own,other])
        obs=replay(seeds,int(d),*WORLDS[j],eta,rates)
        for col,(a,rule) in enumerate(schedules.columns):
            z=g[(g.a==a)&(g.rule==rule)].sort_values('seed').copy()
            assert (z.seed.to_numpy()==seeds).all()
            assert np.allclose(obs[:,col,:],z[['retained','fraction','pulls','s_end']].to_numpy(),rtol=1e-12,atol=1e-12)
            z['exchanged_steps']=other[:,col]
            z['exchange_hold']=obs[:,col+4,0]
            z['exchange_fraction']=obs[:,col+4,1]
            z['exchange_pulls']=obs[:,col+4,2]
            diff=(z.retained-z.exchange_hold).to_numpy().reshape(-1,2).mean(1)
            # Exact resampling distribution for the empirical five-point pair contrasts, evaluated by simulation.
            values,counts=np.unique(diff,return_counts=True)
            draws=rng.multinomial(len(diff),counts/len(diff),size=4000)@values/len(diff)
            ci=np.percentile(draws,[2.5,97.5])
            pairs.append([d,j,eta,a,rule,len(diff),z.cost.mean(),z.retained.mean(),z.exchange_hold.mean(),diff.mean(),diff.std(ddof=1)/np.sqrt(len(diff)),ci[0],ci[1]])
            controls.append(z[['d','world','eta','seed','a','rule','cap_steps','retained','exchanged_steps','exchange_hold','exchange_fraction','exchange_pulls']])
        print('Duration replays passed:',d,j,eta,flush=True)
    table(pd.concat(controls),RAW/'E1_exchange.csv.gz')
    table(pairs,TAB/'E1_exchange.csv','d world eta a rule pairs mean_cost own exchange diff se lo hi'.split())
if __name__=='__main__':main()
