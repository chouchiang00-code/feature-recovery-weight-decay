"""Recalculate rates, paired differences, and nested-deadline variability.
Uses only recorded runs and the checkpoint_audit outputs. No use of manuscript
summary routines or random streams for the Monte Carlo reference distribution.
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import binom
OUT=Path(__file__).resolve().parent
DATA=OUT.parent/"paper_v1"/"data"/"closed_loop"
SEED=2026121803
def read(name):
    return pd.read_csv(DATA/(name+".csv"),keep_default_na=False)
def save(df,name):
    df.to_csv(OUT/(name+".csv"),index=False)
def wilson(m,n):
    z=1.959963984540054
    pp=m/n
    t=1+z*z/n
    c=(pp+z*z/(2*n))/t
    r=z*math.sqrt(pp*(1-pp)/n+z*z/(4*n*n))/t
    return max(0,c-r),min(1,c+r)
def paired(x,y):
    d=np.asarray(x,float)-np.asarray(y,float)
    se=d.std(ddof=1)/math.sqrt(d.size)
    return dict(diff=d.mean(),se=se,
                a_only=int((d>0).sum()),b_only=int((d<0).sum()))
def nominal():
    df=[]
    for data in ("frontier","tanh","asymmetric"):
        a=read(data+"_runs")
        if data=="asymmetric":
            a["case"]="rho_"+a.rho.map(str)
            a["p"]=.9
        arm="full" if data=="asymmetric" else "early"
        for (model,eta,p),v in a.groupby(["case","eta","p"]):
            w=v.pivot(index="pair",columns="arm",values="hold")
            m=w[arm].sum()
            n=len(w)
            assert n==v.n.iloc[0] and not w.isna().any().any()
            lo,hi=wilson(m,n)
            out=dict(protocol=data,model=model,eta=eta,p=p,n=n,held=m,
                     observed=m/n,difference=m/n-p,lo=lo,hi=hi,contains=lo<=p<=hi)
            out.update(paired(w[arm],w["uniform"]))
            df.append(out)
    df=pd.DataFrame(df)
    save(df,"calibration")
    for p,t in df.groupby("p"):
        print("target",p,"cells",len(t),"min/max",t.observed.min(),t.observed.max(),
              "in interval",t.contains.sum(),"mean signed,abs",t.difference.mean(),t.difference.abs().mean())
    print("Outside intervals:\n",df.loc[~df.contains,["model","eta","p","observed","lo","hi"]].to_string(index=False))
def nested():
    base=read("critical_runs")
    cc=read("critical_constants").set_index("case")
    rows=[]
    checks=[]
    h=np.array([2.,1.,.5,.25])
    for (d,e,z),g in base.groupby(["case","eta","z"]):
        c=cc.loc[d]; m=len(g)
        limits=ndtr(z-h)
        orig=g["first"].to_numpy()
        assert len(set(g.run))==m==512
        times=(np.log(c.psi/(h*c.sigma*np.sqrt(e)))/c.kappa)
        for om,t,p in zip(h,times,limits):
            stop=math.floor(t/e)
            event=(orig>0)&(orig<=stop)
            if om==1:
                assert stop==g.deadline.iloc[0] and np.all(event|(~g.hold.astype(bool)))
                checks.append((event.sum(),g.hold.sum()))
            f=event.mean()
            rows.append(dict(depth=d,eta=e,z=z,omega=om,n=m,deadline=stop,
                             p=p,rate=f,error=f-p,abs_error=abs(f-p)))
    df=pd.DataFrame(rows)
    assert len(df)==96
    save(df,"nested_errors")
    print("Critical hit/hold",np.sum(checks,axis=0))
    # The four time indicators are cumulative counts, not independent Bernoulli samples.
    # Null benchmark alone: assume each finite-step CDF equals its limiting prediction.
    # The marginals are binomial, joint increments across deadlines are multinomial.
    J=100000
    rng=np.random.default_rng(SEED)
    mae=np.zeros(J);maximum=np.zeros(J)
    exact=0.
    for d in [3,4]:
        for z in [-1,0,1,2]:
            ps=ndtr(z-h)
            inc=np.diff(np.r_[0.,ps,1.])
            counts=np.cumsum(rng.multinomial(512,inc,size=J)[:,:4],axis=1)
            err=abs(counts/512-ps)
            mae+=err.sum(axis=1)/32
            maximum=np.maximum(maximum,err.max(axis=1))
            values=np.arange(513)
            exact+=sum(np.sum(binom.pmf(values,512,p)*abs(values/512-p)) for p in ps)/32
    ref=[]
    for e,grp in df.groupby("eta"):
        a=grp.abs_error.mean();mx=grp.abs_error.max()
        ref.append(dict(eta=e,observed_mae=a,observed_max=mx,exact_mean_abs=exact,
               sim_mean_abs=mae.mean(),mae_q025=np.quantile(mae,.025),mae_q975=np.quantile(mae,.975),
               max_q025=np.quantile(maximum,.025),max_q975=np.quantile(maximum,.975),
               reference_fraction_mae_above=(mae>=a).mean(),
               reference_fraction_max_above=(maximum>=mx).mean()))
    save(pd.DataFrame(ref),"nested_reference")
    print(pd.DataFrame(ref).round(6).to_string(index=False))
def score():
    records=[]
    contrast=[]
    q=pd.read_csv(OUT/"checkpoint_pairs.csv")
    for (env,batch,arm),grp in q.groupby(["env","batch","arm"]):
        short=grp[(grp.hold21==1)&(grp.hold5001==0)]
        h=grp[grp.hold21==1]
        records.append(dict(env=env,batch=batch,arm=arm,total=len(grp),
             held21=grp.hold21.sum(),held5001=grp.hold5001.sum(),
             lost=len(short),median_bad_lost=short.bad_steps.median(),max_bad_lost=short.bad_steps.max(),
             mean_fraction_ok=1-grp.bad_steps.mean()/5001,
             fraction_ok_if_held21=1-h.bad_steps.mean()/5001,
             own_end_21=grp.success_after_own_end_21.sum(),own_end_5001=grp.success_after_own_end_all.sum(),
             mean_visit_cost=grp.visit_cost_unscaled.mean(),mean_reward=grp.cum_reward.mean()))
    for (env,batch),v in q.groupby(["env","batch"]):
        for a,b in [("late","early"),("early","uniform")]:
            for col in ("hold21","hold5001","success_after_own_end_21","success_after_own_end_all",
                        "last","cum_reward","bad_steps","visit_cost_unscaled"):
                w=v.pivot(index="pair",columns="arm",values=col)
                item=dict(env=env,batch=batch,metric=col,arm_a=a,arm_b=b,
                        mean_a=w[a].mean(),mean_b=w[b].mean(),**paired(w[a],w[b]))
                if col in ("cum_reward","bad_steps","visit_cost_unscaled"):
                    item["a_only"]=None;item["b_only"]=None
                contrast.append(item)
    score=pd.DataFrame(records)
    save(score,"intermittency")
    save(pd.DataFrame(contrast),"contrasts")
    print(score[(score.env.isin(["branch","majority","digits"]))&(score.arm.isin(["early","late","uniform"]))].round(5).to_string(index=False))
if __name__=="__main__":
    nominal(); nested(); score()
