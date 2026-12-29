"""Experiment 10. Original switching rule, product learners and matched controls.

Run python -B paper_v1/code/run_closed_loop.py. No projected states, no smoothing
of the decision rule. A threshold stop is included outside the matched schedule
comparison; only the early, late and uniform arms have identical planned cost.
"""
from __future__ import annotations
from closed_loop_common import (np, csv_out, log_protocol, binary_summary,
                                numeric_summary, paired, step_rate)
from closed_loop_theory import CASES, Product, w2, policy_certificate
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import brentq, minimize_scalar
from math import ceil
from dataclasses import replace
import scipy

SEED, N, ETA, H = 2026121710, 512, .01, 5000
ARMS = ("baseline","early","late","uniform","stop_zero","stop_margin")
MARGIN = .15


def run_arm(args):
    i, p, dur, arm = args
    rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(i,)))
    window = 2*dur
    T = window+H
    b = np.full(N,p.b0)
    factors = np.broadcast_to(np.array(p.factors)[:,None], (p.depth,N)).copy()
    w = np.prod(factors,axis=0)
    count = np.zeros(N,int)
    first = np.full(N,-1)
    first_pm = np.full(N,-1)
    cost = np.zeros(N)
    reward = np.zeros(N)
    released = np.zeros(N,bool)
    at_duration = at_window = hold = None
    for start in range(0,T,256):
        shape=(min(T-start,256),N)
        contexts=np.where(rng.random(shape)<.5,1.,-1.)
        coins=rng.random(shape)
        noises=p.sigma*rng.standard_normal(shape)
        for j in range(shape[0]):
            t = start+j
            if arm.startswith("stop"):
                u = np.where(released | (t>=dur),p.base,p.cap)
            else:
                u = step_rate(arm,t,dur,window,p.base,p.cap)
            cost += u-p.base
            x = contexts[j]
            q = b+w*x
            pull = coins[j] < np.where(q>0,1-u,u)
            signal = p.m+p.g*x
            e = np.where(pull,signal+noises[j]-q,0.)
            b += ETA*e
            # Product derivative without dividing by a potentially zero factor.
            if p.depth==2:
                grad = factors[::-1]
            elif p.depth==3:
                z0,z1,z2 = factors
                grad = np.array([z1*z2,z0*z2,z0*z1])
            else:
                z0,z1,z2,z3 = factors
                grad = np.array([z1*z2*z3,z0*z2*z3,z0*z1*z3,z0*z1*z2])
            factors = (1-ETA*p.lam)*factors + (ETA*e*x)*grad
            w = np.prod(factors,axis=0)
            count += pull
            reward += signal*pull
            good = (b+w>0) & (b-w<0)
            first[(first<0) & good] = t+1
            first_pm[(first_pm<0) & (b+w>0)] = t+1
            if arm.startswith("stop"):
                margin = MARGIN if arm=="stop_margin" else 0.
                released |= (b+w>margin) & (w-b>margin)
            if t+1==dur:
                at_duration = good.copy()
            if t+1==window:
                at_window = good.copy()
                hold = good.copy()
            if t+1>window:
                hold &= good
    assert np.isfinite(b).all() and np.isfinite(factors).all()
    assert at_duration is not None and hold is not None
    if arm in ("early","late","uniform"):
        np.testing.assert_allclose(cost,dur*(p.cap-p.base),atol=1e-8)
    by_duration = (first>0) & (first<=dur)
    head = {"case":p.tag,"arm":arm,"n":N,"duration":dur,"window":window,"horizon":T}
    stats = {**head, **binary_summary(by_duration,"by_duration"),
             **binary_summary(at_duration,"at_duration"), **binary_summary(first>0,"ever"),
             **binary_summary(at_window,"at_window"), **binary_summary(good,"final"),
             **binary_summary(hold,"hold"), **numeric_summary(cost,"cost"),
             **numeric_summary(w,"w"), **numeric_summary(count,"pulls"),
             **numeric_summary(reward,"reward"), "greedy_before_correct":int((first_pm!=first).sum())}
    runs = [{**head, "pair":k+1, "first_plus":first_pm[k],"first_correct":first[k],
             "at_duration":int(at_duration[k]),"at_window":int(at_window[k]),
             "final":int(good[k]),"hold":int(hold[k]), "cost":cost[k],"pulls":count[k],
             "reward":reward[k], "w":w[k], "b":b[k]} for k in range(N)]
    print(p.tag,arm,"by duration, at window, hold, final:",
          int(by_duration.sum()),int(at_window.sum()),int(hold.sum()),int(good.sum()),flush=True)
    return stats,runs


def late_witness():
    """Actual counterexample for a pessimistic bias. Only first activation."""
    p = replace(CASES[0],b0=-6.,factors=(.30,.30))
    def hit(wait):
        b = p.bias(wait,p.base)
        w = w2(p,wait,p.base)
        fun = lambda t:p.m+(b-p.m)*np.exp(-p.cap*t)+w2(p,t,p.cap,w)
        return brentq(fun,0.,1000.)
    waits = [0., 10., 50., 100., 150.,200.,300.,400.]
    opt = minimize_scalar(hit,bounds=(0.,500.),method="bounded")
    waits += [float(opt.x)]
    records = []
    for wait in sorted(waits):
        t = hit(wait)
        records.append(dict(b0=p.b0,w0=p.w0,wait=wait,pulse=t,
                            cost=(p.cap-p.base)*t,activation=wait+t))
    assert min(row["cost"] for row in records) < records[0]["cost"]
    return records


def main():
    certificates = [policy_certificate(p) for p in CASES]
    print(late_witness(),flush=True)
    jobs = []
    for i, (p,row) in enumerate(zip(CASES,certificates)):
        ref = row["t_star"] or certificates[2]["t_star"]
        duration = ceil(1.25*ref/ETA)
        jobs.extend([(i,p,duration,a) for a in ARMS])
    with ProcessPoolExecutor(max_workers=5) as pool:
        out = list(pool.map(run_arm,jobs))
    contrasts = []
    for i,p in enumerate(CASES):
        group = out[i*len(ARMS):(i+1)*len(ARMS)]
        states = {arm:runs for arm,(_,runs) in zip(ARMS,group)}
        for a,b in (("early","uniform"),("early","late"),("stop_margin","stop_zero"),
                    ("stop_margin","early"),("early","baseline")):
            row = {"case":p.tag,"a":a,"b":b,"n":N}
            for field in ("at_window","hold","final","cost","reward"):
                row.update(paired([r[field] for r in states[a]],[r[field] for r in states[b]],field))
            contrasts.append(row)
    csv_out("product_certificates.csv",certificates)
    csv_out("wait_witness.csv",late_witness())
    csv_out("product_summary.csv",[r[0] for r in out])
    csv_out("product_runs.csv",(row for r in out for row in r[1]))
    csv_out("product_paired.csv",contrasts)
    log_protocol("product_protocol.json",seed=SEED,scipy=scipy.__version__,eta=ETA,tail=H,
                 histories=N, margin=MARGIN, arms=ARMS, cases=[vars(p) for p in CASES],
                 margin_rule="stop at first min(Q(+), -Q(-)) > margin or at pulse cap",
                 hold="both signs strict at common window end and every following update",
                 check_every=1, duration="ceil(1.25*t_star/eta); d3_small uses d3 duration",
                 initialization="deterministic positive factors; no H0 pre-phase")


if __name__=="__main__":
    main()
