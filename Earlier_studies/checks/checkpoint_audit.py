"""Rescore neural experiments at every update using the archived RNG streams.
The manuscript training function and weights are reused. Only evaluation
changes, in memory. No manuscript file is edited. Excess checkpoint hits
are counted at exactly the paper's threshold, with alternative thresholds
reported for sensitivity. Also evaluate relative to the actual pulse end.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os,sys,csv,json,math,argparse
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT/"paper_v1"/"code"))
import run_policy_transfer as p
import numpy as np
DATA=ROOT/"paper_v1"/"data"/"closed_loop"
def load(batch,kind):
    return DATA/("neural_"+("replication_" if batch else "")+kind)

def one(job):
    batch,env,arm=job
    protocol=json.loads(load(batch,"protocol.json").read_text())
    config=protocol["environments"][env]
    seed=np.random.SeedSequence(protocol["seed"],spawn_key=(p.ENVS.index(env),))
    r0,r1,r2=map(np.random.default_rng,seed.spawn(3))
    train,test,reward,meta=p.feature_sets(env)
    branch=env=="branch"
    n,width=config["n"],config["width"]
    n0=0 if branch else meta["training_class_counts"][0]
    nets=([p.Net(r0,n,width,1,-p.COST),p.Net(r0,n,width,1,p.M)]
             if branch else [p.Net(r0,n,width,train.shape[1],p.M)])
    p.train_block(nets,r1,train,n0,config["commit"],arm,True,config)
    assert p.hashlib.sha256(b"".join(x.tobytes() for net in nets for x in
                             (net.W,net.v,net.b))).hexdigest()==config["state_sha256"]
    window,tail,duration=[config[f] for f in ("window","tail","duration")]
    evals=np.zeros((tail+1,n))
    pulse_evals=np.zeros_like(evals)
    oracle=config["oracle"]
    def score():
        if branch:
            # Exact enumerated return for the two-stage policy.
            x=np.array([[-1.],[1.]])
            first,second=(net.eval_set(x)>0 for net in nets)
            plus=np.array([[.1,.9]])
            returns=(-.35+plus*second[:,1:]*.85-(1-plus)*second[:,:1]*2.15)
            return (returns*first).mean(axis=1)/oracle
        return (nets[0].eval_set(test)>0)@reward/oracle
    # Observe the same states after a common end of intervention.
    # For an early pulse, also record the interval after its last paid step.
    p.CHECK=1
    def evaluate(t):
        evals[t-window]=score()
    if arm=="early":
        update=nets[-1].update
        count=[0]
        def last_update(*args):
            update(*args)
            count[0]+=1
            t=count[0]
            if duration<=t<=duration+tail:
                pulse_evals[t-duration]=score()
        nets[-1].update=last_update
    _,_,cum,cost,total=p.train_block(nets,r2,train,n0,window+tail,arm,False,config,evaluate)
    if arm!="early":
        pulse_evals[:]=evals
    with load(batch,"runs.csv").open(encoding="utf-8") as f:
        original=[r for r in csv.DictReader(f) if r["env"]==env and r["arm"]==arm]
    assert len(original)==n
    ok=evals>=.9-1e-12
    earlyok=pulse_evals>=.9-1e-12
    rows=[]
    for i,ref in enumerate(original):
        assert int(ref["pair"])==i+1
        assert ref["success_bits"]=="".join("1" if x else "0" for x in ok[::250,i])
        assert abs(float(ref["cum_reward"])-cum[i])<1e-9
        assert abs(float(ref["value_final"])-evals[-1,i])<1e-12
        rows.append(dict(batch=batch,env=env,arm=arm,pair=i+1,hold21=int(ok[::250,i].all()),
             hold5001=int(ok[:,i].all()),bad_steps=tail+1-int(ok[:,i].sum()),
             min_ratio=float(evals[:,i].min()),last=int(ok[-1,i]),
             success_after_own_end_21=int(earlyok[::250,i].all()),
             success_after_own_end_all=int(earlyok[:,i].all()),
             visit_cost_unscaled=float(cost[i]),cum_reward=float(cum[i])))
    result=dict(batch=batch,env=env,arm=arm,n=n,final=int(ok[-1].sum()),
        hold21=int(ok[::250].all(axis=0).sum()),hold101=int(ok[::50].all(axis=0).sum()),
        hold501=int(ok[::10].all(axis=0).sum()),hold5001=int(ok.all(axis=0).sum()),
        all_80=int((evals>=.8-1e-12).all(axis=0).sum()),all_95=int((evals>=.95-1e-12).all(axis=0).sum()),
        own_end_21=int(earlyok[::250].all(axis=0).sum()),own_end_5001=int(earlyok.all(axis=0).sum()),
        visit_cost=float(cost.mean()),cumulative_reward=float(cum.mean()))
    print(batch,env,arm,result["hold21"],result["hold5001"],result["own_end_5001"],flush=True)
    return result,rows

def save(name,rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=4)
    opts=ap.parse_args()
    # An all-step success implies every-check success. A group with no successes
    # under the original every-250 score cannot gain any. We include all arms.
    jobs=[(i,env,arm) for env in ("digits","branch","majority","bit","parity")
          for i in [0,1] for arm in ["early","late","uniform","baseline","no_decay"]]
    with ProcessPoolExecutor(max_workers=opts.workers) as ex:
        out=list(ex.map(one,jobs))
    save("checkpoint_summary.csv",[r for r,_ in out])
    save("checkpoint_pairs.csv",[x for _,rows in out for x in rows])
