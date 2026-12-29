"""Independent rerun with a different random seed and small-radius population drift checks."""
from __future__ import annotations
from closed_loop_common import np, DIR, csv_out, log_protocol
from run_policy_transfer import ARMS, ENVS, BASE, G, run_arm, feature_sets
from concurrent.futures import ProcessPoolExecutor
import csv

SEED = 202612171215


def radial_checks():
    out = []
    for env in ENVS[:-1]:
        train, test, reward, meta = feature_sets(env)
        n0, n1 = meta["training_class_counts"]
        gamma = meta["gamma"]
        p = np.r_[np.full(n0,.5/n0),np.full(n1,.5/n1)]
        signal = np.r_[np.full(n0,-G),np.full(n1,G)]
        corr = (p*signal) @ train
        if gamma>0:
            direction = corr/gamma
        else:
            direction = np.eye(train.shape[1])[0]
        for r in (1e-4,1e-2,.1,.3,.5):
            v = r/np.sqrt(2.)
            pre = v*(train @ direction)
            t = np.tanh(pre)
            f = v*t
            radial = v*(t+(1-t**2)*pre)
            for u in (0.,BASE,.015,.03,.1):
                obs = float(u * ((p*(signal-f)) @ radial)/(r*r)-.01)
                pred = u*gamma-.01
                if r==1e-4:
                    assert abs(obs-pred)<5e-8
                out.append(dict(env=env,radius=r,u=u,predicted=pred,computed=obs,
                                abs_error=abs(obs-pred)))
    return out


def main():
    local = radial_checks()
    jobs = [(env,arm,np.random.SeedSequence(SEED,spawn_key=(i,)),False)
            for i,env in enumerate(ENVS) for arm in ARMS]
    with ProcessPoolExecutor(max_workers=5) as pool:
        out = list(pool.map(run_arm,jobs))
    for i in range(len(ENVS)):
        group = out[i*len(ARMS):(i+1)*len(ARMS)]
        assert all(r[0] == group[0][0] for r in group)
    raw = [r[1] for r in out]
    with (DIR/"neural_summary.csv").open(encoding="utf-8") as f:
        primary = list(csv.DictReader(f))
    comparison = []
    assert len(primary)==len(raw)==25
    for r,s in zip(primary,raw):
        assert r["arm"]==s["arm"] and r["env"]==s["env"] and int(r["n"])==s["n"]
        comparison.append(dict(env=r["env"],arm=r["arm"],n=s["n"],
                               primary_hold=r["hold"],replicate_hold=s["hold"],
                               primary_final=r["final"],replicate_final=s["final"],
                               primary_value=r["value"],replicate_value=s["value"]))
    csv_out("neural_replication_summary.csv",raw)
    csv_out("neural_replication_runs.csv",(q for r in out for q in r[2]))
    csv_out("neural_replication_comparison.csv",comparison)
    csv_out("neural_radius_check.csv",local)
    log_protocol("neural_replication_protocol.json",seed=SEED,
                 environments={env:out[i*len(ARMS)][0] for i,env in enumerate(ENVS)},
                 change="Independent draws. Unchanged task definitions, train/test split and estimands.",
                 radial="Finite population average at one nonzero hidden unit along a signal-aligned ray.")


if __name__=="__main__":
    main()
