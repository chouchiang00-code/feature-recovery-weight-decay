"""Secondary E1 control. Equalize only the additional allowance. See ALLOWANCE.md."""
from common import *
from exchange import replay
from followup import sim
from unknown import WORLDS

def share(direct, adjusted, deadline):
    # Rows are independent runs paired in their natural seed order, columns are pilot lengths.
    assert len(direct)%2==0 and (direct<=adjusted).all() and (adjusted<=deadline).all()
    direct2=direct.reshape(len(direct)//2,2,-1)
    increments=(adjusted-direct).reshape(direct2.shape)
    total=increments.sum(1)
    room=deadline-direct2
    left=total-room[:,1]
    first=np.clip(total//2, np.maximum(left,0),room[:,0])
    shared=(direct2+np.stack([first,total-first],axis=1)).reshape(direct.shape)
    assert ((direct<=shared)&(shared<=deadline)).all()
    assert np.array_equal((shared-direct).reshape(direct2.shape).sum(1),total)
    return shared

def contrast(x,y,rng):
    delta=(x-y).reshape(-1,2).mean(1)
    vals,cnt=np.unique(delta,return_counts=True)
    sampled=rng.multinomial(len(delta),cnt/len(delta),size=4000)@vals/len(delta)
    ci=np.percentile(sampled,[2.5,97.5])
    return [delta.mean(),delta.std(ddof=1)/np.sqrt(len(delta)),ci[0],ci[1]]

def main():
    records=[]
    outcomes=[]
    rng=np.random.default_rng(2081088121)
    def cell(kind,d,w,eta,seeds,aa,direct,adj,hd,ha):
        T=round((35 if d==2 else 130)/eta)
        shared=share(direct,adj,T)
        assert (direct>=np.rint(np.asarray(aa)/eta)).all()
        ho=replay(seeds,int(d),*WORLDS[w],eta,np.ascontiguousarray(shared))[:,:,0]
        for i,a in enumerate(aa):
            n,paid,same=direct[:,i],adj[:,i],shared[:,i]
            x,y,z=hd[:,i],ha[:,i],ho[:,i]
            df=pd.DataFrame(dict(batch=kind,d=d,world=w,eta=eta,a=a,seed=seeds,
                 pair=np.arange(len(n))//2,direct=n,adjusted=paid,equal=same,
                 hold_direct=x,hold_adjusted=y,hold_equal=z))
            assert np.array_equal((paid-same).reshape(-1,2).sum(1),np.zeros(len(n)//2))
            # Independent discrete optimum check. The larger allocation can differ by
            # more than one only when the smaller allocation has exhausted its room.
            u=(same-n)[::2]; v=(same-n)[1::2]
            assert ( (np.abs(u-v)<=1) | ((u<v)&(same[::2]==T)) | ((v<u)&(same[1::2]==T)) ).all()
            records.append(df)
            outcomes.append([kind,d,w,eta,a,len(n)//2,n.mean()*eta*GAP,paid.mean()*eta*GAP,
                int(x.sum()),int(y.sum()),int(z.sum()),int((paid!=same).sum()),int(((y==1)&(z==0)).sum()),
                int(((y==0)&(z==1)).sum())]+contrast(y,z,rng)+contrast(z,x,rng))
            print(kind,d,w,eta,a,len(n),int(x.sum()),int(y.sum()),int(z.sum()),flush=True)
    df=pd.read_csv(RAW/'E1_validation.csv.gz')
    for (d,w,eta),g in df.groupby(['d','world','eta']):
        def take(column,rule):
            return g[g.rule==rule].pivot(index='seed',columns='a',values=column).sort_index().sort_index(axis=1)
        base=take('cap_steps','plain')
        assert all(base.index.equals(take('cap_steps',r).index) for r in ['adjusted'])
        assert base.shape==(2048,2)
        a,b=[take('cap_steps',r).to_numpy(dtype=np.int64) for r in ['plain','adjusted']]
        x,y=[take('retained',r).to_numpy() for r in ['plain','adjusted']]
        cell('validation',d,w,eta,base.index.to_numpy(),list(base.columns),a,b,x,y)
    seeds=np.arange(2081000000,2081004096,dtype=np.int64)
    assert not np.isin(seeds,df.seed).any()
    stats,obs=sim(seeds,3,*WORLDS[1],.01)
    assert np.isfinite(obs).all()
    a,b=[np.ascontiguousarray(obs[:,i,10:11],dtype=np.int64) for i in (0,1)]
    assert np.array_equal(a[:,0],stats[:,0,12]+200)
    assert np.array_equal(b[:,0],stats[:,0,13]+200)
    x,y=obs[:,0,3:4],obs[:,1,3:4]
    cell('new',3,1,.01,seeds,[2],a,b,x,y)
    table(pd.concat(records),RAW/'E1_allowance.csv.gz')
    table(outcomes,TAB/'E1_allowance.csv',('batch d world eta a pairs cost_direct cost_shared hold_direct '
        'hold_adjusted hold_equal changed_steps only_adjusted only_equal diff_adj_equal se lo hi '
        'diff_equal_direct se_ed lo_ed hi_ed').split())

if __name__=='__main__':
    main()
