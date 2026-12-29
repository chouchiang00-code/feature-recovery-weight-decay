"""Budget calculations for the supplied model profiles, using only stdlib.

The saved deterministic solutions are inputs. Monte Carlo success frequencies
never enter a prediction. This is not a finite-step probability guarantee.
"""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
from statistics import NormalDist

DATA = Path(__file__).resolve().parents[1]/"data"/"closed_loop"
NORMAL = NormalDist()
BASE, CAP = .00625, .1
DELTA = CAP-BASE
ASYM = {"asym005":.05, "asym1":1., "asym4":4.}
PROFILES = ("d2", "d2_unequal", "d3", "d3_small", "d4", "tanh16", "tanh32", *ASYM)


@lru_cache(None)
def read(stem):
    with (DATA/(stem+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def first(stem, **matches):
    return next(x for x in read(stem) if all(x[k]==v for k,v in matches.items()))


def settings(eta, p):
    if not (0 < eta < 1 and 0 < p < 1 and math.isfinite(1/eta)):
        raise ValueError("Use 0 < eta < 1 and 0 < p < 1.")
    return dict(eta=eta, target=p, baseline_half_epsilon=BASE, cap_half_epsilon=CAP,
                units="eta times the sum of scheduled excess half-exploration rates")


def regular(profile, eta, p):
    ans = dict(**settings(eta,p), profile=profile, regime="fixed transverse crossing",
               intercept=-.25, signal=1.5, risky_mean=-.65, noise_sd=.5)
    if profile in ASYM:
        row = first("asymmetric_cap",rho=str(ASYM[profile]))
        ans.update(rho=ASYM[profile], interpretation="full-state prediction only, radius unverified")
    elif profile.startswith("tanh"):
        row = first("tanh_certificates",width=profile[4:])
        ans.update(interpretation="Corollary 2, identical pairs")
    else:
        cert = first("product_certificates",case=profile)
        if cert["reached"]=="0":
            ans.update(deterministic_status="unreachable under every admissible schedule",
                       initial_factor=float(cert["w0"])**(1/int(cert["d"])),
                       lower_cap_root=float(cert["seed_floor"]),
                       note="This is a deterministic statement. No stochastic probability is inferred.")
            return ans
        # t_star and sd_time come from the ODE and covariance integration.
        row = first("frontier_summary",case=profile)
        ans.update(interpretation="Theorems 4 and 7, leading small-step approximation")
    t, sd = float(row["t_star"]), float(row["sd_time"])
    T = math.ceil(1.5*t/eta)
    time = t+math.sqrt(eta)*sd*NORMAL.inv_cdf(p)
    n = math.floor(time/eta)
    ans.update(cap_contact_time=t, cap_contact_charge=DELTA*t, sd_time=sd,
               window_steps=T, follow_steps=math.ceil(5/eta), estimated_time=time)
    if 0 <= n <= T:
        ans.update(cap_steps=n, scheduled_charge=eta*DELTA*n,
                   schedule="Use the cap for cap_steps then restore baseline.",
                   note="Approximation at a fixed horizon. No finite-step guarantee.")
    else:
        ans["note"]="Expansion outside the simulated window. No schedule reported."
    return ans


def critical(profile, eta, p, z, h):
    if profile not in ("d3","d4") or not (math.isfinite(z) and h>0 and math.isfinite(h)):
        raise ValueError("Critical profiles are d3 and d4. Use a finite z and positive finite h.")
    row=first("critical_constants",case=profile)
    tc,kappa,sd,beta,psi=[float(row[k]) for k in ("t_cut","kappa","sigma","beta","psi")]
    pre=tc-math.sqrt(eta)*z*sd/beta
    lead=math.log(1/eta)/(2*kappa)
    deadline=lead+(math.log(psi)-math.log(sd)-math.log(h))/kappa
    if min(pre,deadline)<0:
        raise ValueError("Negative duration for this offset. The critical approximation is out of range.")
    peak=NORMAL.cdf(z-h)
    N=math.floor(deadline/eta)
    ans=dict(**settings(eta,p),profile=profile,regime="near the training cutoff",intercept=-.65,
             deterministic_cutoff=tc,z=z,h=h,prior_steps=math.floor(pre/eta),
             window_steps=N,follow_steps=math.ceil(5/eta),limiting_probability_at_deadline=peak,
             interpretation="Theorem 8, fixed z and h as eta decreases. No finite-step guarantee.")
    if p>=peak:
        ans["note"]=("Target above the limiting deadline probability." if p>peak
                     else "Equality is outside the inverse expansion in Theorem 8.")
        return ans
    gap=z-NORMAL.inv_cdf(p)
    t=lead+(math.log(psi)-math.log(sd)-math.log(gap))/kappa
    n=math.floor(t/eta)
    if n<0 or n>N:
        ans["note"]="Expansion outside the simulation window. No schedule reported."
        return ans
    ans.update(max_cap_steps=n,extra_cap_steps_after_entry=math.ceil(eta**(-.75)),
               scheduled_charge_ceiling=n*eta*DELTA,
               schedule="After the change run at the cap until entry plus the buffer, bounded by max_cap_steps, then restore baseline.")
    return ans


def self_test():
    checked=0
    for stem in ["frontier_summary","tanh_summary","asymmetric_summary"]:
        for r in read(stem):
            if r["arm"] not in ("early","full"):
                continue
            tag=r.get("case") or next(k for k,v in ASYM.items() if v==float(r["rho"]))
            a=regular(tag,float(r["eta"]),float(r.get("p",.90)))
            if (a["cap_steps"]!=int(r.get("pulse",r.get("charged_steps")))
                or a["window_steps"]!=int(r["window"])
                or not math.isclose(a["scheduled_charge"],float(r["B"]),abs_tol=1e-12)):
                raise ValueError(("regular profile",r))
            checked+=1
    if "deterministic_status" not in regular("d3_small",.001,.9):
        raise ValueError("small-seed check failed")
    critical_checked=0
    for r in read("critical_summary"):
        eta,z,h=float(r["eta"]),float(r["z"]),float(r["h"])
        a=critical(r["case"],eta,.5,z,h)
        if (a["prior_steps"]!=int(r["pre_steps"]) or a["window_steps"]!=int(r["cut"])
            or abs(a["limiting_probability_at_deadline"]-float(r["limit"]))>1e-12):
            raise ValueError(("deadline",r))
        if "max_cap_steps" in a:
            par=first("critical_constants",case=r["case"])
            k,s,psi=[float(par[x]) for x in ("kappa","sigma","psi")]
            def prob(n):
                x=n*eta-math.log(1/eta)/(2*k)
                return NORMAL.cdf(z-psi*math.exp(-k*x)/s)
            n=a["max_cap_steps"]
            if not (prob(n)<=.5+1e-11 and prob(n+1)>=.5-1e-11):
                raise ValueError("critical inverse failed")
        critical_checked+=1
    print("Predictions checked:",checked,"regular pulses,",critical_checked,"nested deadlines, 1 inaccessible seed")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile",choices=PROFILES,default="d2")
    ap.add_argument("--eta",type=float,default=.001)
    ap.add_argument("--p",type=float,default=.90)
    ap.add_argument("--critical",action="store_true",help="Use Experiment 17 and b=m. Choose d3 or d4.")
    ap.add_argument("--z",type=float,default=0.,help="Standardized pre-training offset beta*y/Sigma.")
    ap.add_argument("--h",type=float,default=1.,help="Deadline coordinate omega in Experiment 17.")
    ap.add_argument("--test",action="store_true",help="Compare to all recorded pulses and deadlines.")
    a=ap.parse_args()
    if a.test:
        return self_test()
    try:
        result=critical(a.profile,a.eta,a.p,a.z,a.h) if a.critical else regular(a.profile,a.eta,a.p)
    except (ArithmeticError,ValueError) as exc:
        ap.error(str(exc))
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
