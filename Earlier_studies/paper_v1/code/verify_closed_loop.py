"""Audit the saved records without importing the simulation or reporting code.

Run with python -B paper_v1/code/verify_closed_loop.py. No files are modified.
The checks below recompute all primary counts, proportions, pointwise Wilson
limits, matched contrasts, first-passage quantiles and several analytic identities.
"""
from pathlib import Path
import csv
import math
import statistics as st
import collections
import hashlib

BASE = Path(__file__).resolve().parents[1]/"data"/"closed_loop"
Z = st.NormalDist().inv_cdf(.975)
counts = collections.Counter()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(a,b,tol=3e-10):
    require(math.isclose(float(a),float(b),rel_tol=tol,abs_tol=tol),(a,b))
    counts["numeric_checks"]+=1


def rows(key):
    with (BASE/(key+".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_bin(summary,tag,values):
    require(set(values)<={0,1},tag)
    n=len(values)
    k=sum(values)
    close(k,summary[tag+"_n"])
    close(k/n,summary[tag])
    # Invert the binomial score inequality as a quadratic in probability.
    a=n+Z**2
    b=2*k+Z**2
    c=k*k/n
    d=math.sqrt(max(0,b*b-4*a*c))
    close((b-d)/(2*a),summary[tag+"_lo"],2e-8)
    close((b+d)/(2*a),summary[tag+"_hi"],2e-8)
    counts["rates"]+=1


def check_num(summary,tag,v):
    close(st.mean(v),summary[tag])
    close(st.stdev(v)/math.sqrt(len(v)),summary[tag+"_se"])
    if tag+"_sd" in summary:
        close(st.stdev(v),summary[tag+"_sd"])
        close(st.median(v),summary[tag+"_median"])


def check_runs(stem,keys):
    def group(d):
        return tuple(d[k] for k in keys)
    db=collections.defaultdict(list)
    for r in rows(stem+"_runs"):
        db[group(r)].append(r)
        counts["records"]+=1
    sums=rows(stem+"_summary")
    require(len(db)==len(sums)==len(set(group(s) for s in sums)),stem)
    for s in sums:
        rr=db[group(s)]
        n=int(s["n"])
        require([int(r.get("pair",r.get("run"))) for r in rr]==list(range(1,n+1)),group(s))
        for r in rr:
            if "hold" in r:
                require(int(r["hold"])<=int(r["final"]),r)
        if stem=="passage":
            first=sorted(int(r["first"]) for r in rr if int(r["first"])>0)
            eta=float(s["eta"])
            close(len(first),s["seen"])
            close(sum(int(r["strict"]) for r in rr),s["strict_at_first"])
            require(len(first)==n and int(s["strict_at_first"])==n,group(s))
            for j in [10,50,90]:
                close(eta*first[math.ceil(n*j/100)-1],s["q"+str(j)])
                c=float(s["t_star"])+math.sqrt(eta)*float(s["sd_time"])*st.NormalDist().inv_cdf(j/100)
                check_bin(s,"at"+str(j),[int(t<=math.floor(c/eta)) for t in first])
                if j!=50:
                    close(c,s["pred_q"+str(j)])
            if int(s["valid"]):
                low=int(s["first_possible_step"])
                high=int(s["guaranteed_step"] or s["horizon"])
                close(sum(low<=i<=high for i in first),s["n_in_bracket"])
            continue
        if stem in ("frontier","tanh"):
            level,eta=float(s["p"]),float(s["eta"])
            steps=math.floor((float(s["t_star"])+math.sqrt(eta)*float(s["sd_time"])*
                              st.NormalDist().inv_cdf(level))/eta)
            close(steps,s["pulse"])
            close(steps*eta*(.1-.00625),s["B"])
            close(float(s["t_star"])*(.1-.00625),s["Bstar"])
            for r in rr:
                t=int(r["first_correct"])
                r["by_window"]=int(0<t<=int(s["window"]))
                r["by_pulse"]=int(0<t<=steps)
                require(int(r["hold"])<=r["by_window"],r)
            binary=("by_pulse","by_window","hold","final")
            numeric=()
        elif stem=="asymmetric":
            profile=float(s["rho"])
            equal=s["arm"]=="equal_proxy"
            caps={float(v["rho"]):v for v in rows("asymmetric_cap")}
            c=caps[0. if equal else profile]
            eta=float(s["eta"])
            length=math.floor((float(c["t_star"])+math.sqrt(eta)*float(c["sd_time"])*
                               st.NormalDist().inv_cdf(.90))/eta)
            close(length,s["charged_steps"])
            close(.09375*length*eta,s["B"])
            close(math.ceil(1.5*float(caps[profile]["t_star"])/eta),s["window"])
            close(math.ceil(5/eta),s["follow"])
            for r in rr:
                r["by_window"]=int(0<int(r["first_correct"])<=int(s["window"]))
                require(int(r["hold"])<=r["by_window"],r)
                close(int(float(r["min_margin"])>0),r["hold"])
                close(int(float(r["final_margin"])>0),r["final"])
                close(float(r["B"]),s["B"])
            binary=("by_window","hold","final")
            numeric=()
        elif stem=="product":
            for r in rr:
                t=int(r["first_correct"])
                r["by_duration"]=int(0<t<=int(s["duration"]))
                r["ever"]=int(t>0)
                require(int(r["hold"])<=int(r["at_window"])<=r["ever"],r)
                close(int(float(r["w"])>abs(float(r["b"]))),r["final"])
                if r["arm"] in ("early","uniform","late"):
                    close(float(r["duration"])*(.1-.00625),r["cost"])
            binary=("by_duration","ever","at_duration","at_window","hold","final")
            numeric=("w","pulls","cost","reward")
        elif stem.startswith("neural"):
            for r in rr:
                bits=r["success_bits"]
                require(len(bits)==21 and set(bits)<={"1","0"},bits)
                for k,v in [("withdraw",bits[0]),("final",bits[-1]),("hold",int("0" not in bits))]:
                    close(v,r[k])
                for k,v in [("withdraw","value_withdraw"),("final","value_final")]:
                    close(int(float(r[v])>=.9-1e-12),r[k])
                r["initial"]=int(float(r["value_start"])>=.9-1e-12)
            binary=("initial","withdraw","hold","final")
            numeric=("risky","second_risky","cum_reward","cost_visited","value","accuracy","amplitude")
            for r in rr:
                for k in ("value","accuracy","amplitude"):
                    r[k]=r[k+"_final"]
            if s["arm"] in ("early","uniform","late"):
                close(3900 if s["env"]=="branch" else 281.25,s["scheduled_cost"])
        elif stem=="width":
            for r in rr:
                close(int(float(r["min_margin"])>0),r["hold"])
                close(int(float(r["share"])==1),r["hold"])
                close(int(float(r["final_w"])>abs(float(r["final_b"]))),r["final"])
            binary=("by_pulse","hold","final")
            numeric=("share","min_margin","final_w","final_b","pulls")
        else:
            raise ValueError(stem)
        for k in binary:
            check_bin(s,k,[int(r[k]) for r in rr])
        for k in numeric:
            check_num(s,k,[float(r[k]) for r in rr])
    if (BASE/(stem+"_paired.csv")).exists():
        for s in rows(stem+"_paired"):
            def arm(n):
                return db[group({**s,"arm":n})]
            aa,bb=arm(s.get("a","early")),arm(s.get("b","uniform"))
            require(len(aa)==len(bb)==int(s["n"]),s)
            for field in (k[:-3] for k in s if k.endswith("_se")):
                raw=field.removeprefix("delta_")
                check_num(s,field,[float(a[raw])-float(b[raw]) for a,b in zip(aa,bb)])
                counts["paired_contrasts"]+=1
    if stem=="neural":
        for r in rows("neural_checkpoints"):
            rr=db[group(r)]
            k=int(r["step"])
            first=32000 if r["env"]=="branch" else 12000
            vals=([x["initial"] for x in rr] if k==0 else
                  [int(x["success_bits"][(k-first)//250]) for x in rr])
            check_bin(r,"good",vals)
    counts["cells"]+=len(sums)


def identities():
    def logistic(w,t,u):
        a=u*1.5-.01
        return w/(math.exp(-2*a*t)+u*w*(-math.expm1(-2*a*t))/a)
    for row in rows("wait_witness"):
        t,h=float(row["wait"]),float(row["pulse"])
        w=logistic(logistic(.09,t,.00625),h,.1)
        b=-.65+(-6.+.65)*math.exp(-.00625*t-.1*h)
        close(w,-b)
        close(row["cost"],.09375*h)
    for d in rows("product_certificates"):
        deg=int(d["d"])
        if int(d["reached"]):
            w,t=map(float,[d["w_star"],d["t_star"]])
            close(.65-.4*math.exp(-.1*t),w)
            close(.09375*t,d["cost"])
            if d["case"]=="d2":
                close(logistic(.0064,t,.1),w)
            if deg>2:
                require(float(d["w0"])**(1/deg)>float(d["seed_floor"]),d)
        else:
            require(float(d["w0"])**(1/deg)<float(d["seed_floor"]),d)
        q=float(d["informed_weight"])
        close(2*.00625*(1-.00625)*(1.5-q)*q**(1-2/deg),d["lam"])
        close(-.65+.9875*(1.5-q),d["informed_bias"])
        require(q>abs(float(d["informed_bias"])),d)
    for c in rows("width_candidates"):
        t=float(c["a"])
        k=math.sqrt(t/math.tanh(t))*math.cosh(t)
        w=int(c["width"])*k*math.tanh(t)**2
        close(w,c["w"])
        close(.0125*k,.012421875*(1.5-w))
        close(-.65+.9875*(1.5-w),c["b"])
        close(int(w>abs(float(c["b"]))),int(c["width"])>=4)
        require(float(c["hessian_error"])<1e-8 and float(c["min_eigenvalue"])>0,c)
    for r in rows("tanh_certificates"):
        close(float(r["Bstar"]),.09375*float(r["t_star"]))
        require(min(float(r[k]) for k in ("slack","withdrawal_slack","speed"))>0,r)
    for c in rows("asymmetric_cap"):
        close(c["initial_w"],.0064)
        close(c["cap_cost"],.09375*float(c["t_star"]))
        close(c["contact_w"],.65-.4*math.exp(-.1*float(c["t_star"])))
        require(float(c["jacobian_error"])<1e-8,c)
        require(min(float(c[k]) for k in ("speed","active_cap","active_base"))>0,c)
        if float(c["rho"])==0.:
            reduced=next(z for z in rows("tanh_certificates") if int(z["width"])==16)
            for k in ("t_star","sd_time","contact_w","speed"):
                close(c[k],reduced[k],1e-8)
    rad=rows("neural_radius_check")
    require(max(float(r["abs_error"]) for r in rad if float(r["radius"])==1e-4)<5e-8,
            "Small-radius derivative test")


def check_critical():
    constants={r["case"]:r for r in rows("critical_constants")}
    def key(r):
        return r["case"],r["eta"],r["z"]
    groups=collections.defaultdict(list)
    for row in rows("critical_runs"):
        groups[key(row)].append(row)
        counts["records"]+=1
    q=rows("critical_quadrature")
    require(len(q)==16 and max(float(r["absdiff"]) for r in q)<2e-7,"cutoff integral")
    results=rows("critical_summary")
    extra=rows("critical_hold")
    require(len(groups)==24==len(extra) and len(results)==96,"critical cells")
    for s in results+extra:
        tag,eta,z=key(s)
        eta,z=float(eta),float(z)
        data=groups[key(s)]
        require([int(r["run"]) for r in data]==list(range(1,513)),key(s))
        c=constants[tag]
        tc,k,sd,beta,psi=(float(c[t]) for t in ("t_cut","kappa","sigma","beta","psi"))
        h=float(s.get("h",1))
        T=math.log(1/eta)/(2*k)+math.log(psi/(sd*h))/k
        close(math.floor((tc-math.sqrt(eta)*z*sd/beta)/eta),s["pre_steps"])
        close(st.NormalDist().cdf(z-h),s["limit"])
        close(math.floor(T/eta),s.get("cut",s["deadline"]))
        if "h" in s:
            check_bin(s,"entry",[int(0<int(r["first"])<=int(s["cut"])) for r in data])
        else:
            check_bin(s,"hold",[int(r["hold"]) for r in data])
            require(all(not int(r["hold"]) or 0<int(r["first"])<=int(s["deadline"]) for r in data),s)
    counts["cells"]+=len(groups)
    print("Mean absolute entry errors, percentage points")
    for e in (.01,.0025,.000625):
        err=[100*abs(float(s["entry"])-float(s["limit"])) for s in results if float(s["eta"])==e]
        print(e,st.mean(err),"max",max(err))


def main():
    for name,keys in [("product","case arm"),("passage","bias eta"),
                      ("frontier","case p eta arm"),("tanh","case p eta arm"),
                      ("width","width eta arm"),("asymmetric","rho eta arm"),("neural","env arm"),
                      ("neural_replication","env arm")]:
        check_runs(name,keys.split())
    identities()
    check_critical()
    print("Primary summary and analytic checks passed")
    print(dict(sorted(counts.items())))
    digest=hashlib.sha256()
    for file in sorted(BASE.iterdir()):
        if file.suffix in (".csv",".json"):
            digest.update(file.name.encode())
            digest.update(file.read_bytes())
    print("Ordered file digest",digest.hexdigest())


if __name__=="__main__":
    main()
