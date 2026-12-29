"""Run the original simulation functions unchanged, recording previously unsaved outputs.

This is an audit/extension, never a new sample to add to the archived results.
The parent process calls this script with -B. The original generator is only
imported. In particular its file-writing main() is never called.
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / 'paper_v1'
sys.path.insert(0, str(PAPER / 'code'))
import run_experiments as sim

ORIG = json.loads((PAPER/'data/results_summary.json').read_text(encoding='utf-8'))
NAMES = [None, 'exp1_threshold', 'exp2_ablation', 'exp3_commitment', 'exp4_schedules',
         'exp5_multifeature', 'exp6_multiaction', 'exp7_ode_check', 'exp8_sensitivity']
FUNCTIONS = [None, sim.run_exp1_threshold, sim.run_exp2_ablation, sim.run_exp3_commitment,
             sim.run_exp4_schedules, sim.run_exp5_multifeature, sim.run_exp6_multiaction,
             sim.run_exp7_ode_check, sim.run_exp8_sensitivity]
BASE = sim.simulate_single_feature
MULTI = sim.simulate_multi_exact

def putjson(path, result):
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def csvfile(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def compare(a, b, summary, path=''):
    if isinstance(a, dict):
        if set(a) != set(b):
            raise ValueError((path, set(a)^set(b)))
        for k in a:
            compare(a[k], b[k], summary, path + '/' + k)
    elif isinstance(a, list):
        if len(a) != len(b):
            raise ValueError((path, len(a), len(b)))
        for i, (x, y) in enumerate(zip(a,b)):
            compare(x, y, summary, path + '/' + str(i))
    elif isinstance(a, (float, int)) and not isinstance(a, bool):
        summary['numeric_fields'] += 1
        if (math.isnan(a) and math.isnan(b)) or a == b:
            return
        if not math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0):
            raise ValueError((path, a, b))
        summary['roundoff_only'].append([path, a, b])
    elif a != b:
        raise ValueError((path, a, b))

def run(exp, dest):
    key = NAMES[exp]
    print('Replaying', key, flush=True)
    records = []
    parallel = []
    def logged(**kw):
        state = copy.deepcopy(kw['rng'].bit_generator.state)
        out = BASE(**kw)
        if exp in (1, 4):
            records.append((kw['steps'], state, out))
        return out
    def logged_multi(**kw):
        result = MULTI(**kw)
        if exp == 6 and kw['steps'] == 50_000:
            for i, t in enumerate(result['first_cross_step']):
                parallel.append(dict(K=kw['K'], replicate=i+1, first_check=int(t)))
        return result
    sim.simulate_single_feature, sim.simulate_multi_exact = logged, logged_multi
    try:
        child = np.random.SeedSequence(sim.MASTER_SEED).spawn(8)[(exp-1) if exp < 7 else 6]
        val = FUNCTIONS[exp]() if exp == 7 else FUNCTIONS[exp](child)
    finally:
        sim.simulate_single_feature, sim.simulate_multi_exact = BASE, MULTI
    report = dict(experiment=exp, archived=ORIG['metadata'], python=platform.python_version(),
                  numpy=np.__version__, code_sha256=hashlib.sha256(Path(sim.__file__).read_bytes()).hexdigest(),
                  child=(list(child.spawn_key) if exp != 7 else None), numeric_fields=0, roundoff_only=[])
    compare(ORIG[key], val, report)
    report['match'] = 'exact' if not report['roundoff_only'] else 'within tolerance'
    if exp == 1:
        assert len(records)==2 and records[1][0] == 300_000
        data = records[-1][2]
        csvfile(dest/'threshold_runs.csv', [dict(eps=row['eps'], replicate=j+1,
            first_check=int(data['first_cross_step'][i,j]), w=data['w'][i,j], b=data['theta0'][i,j])
            for i, row in enumerate(val['rows']) for j in range(row['n_runs'])])
    if exp == 4:
        report['series_fields'] = sum(len(z['steps']) * len(z) for z in val['time_series'].values())
        out, states = [], {}
        for row in val['rows']:
            kind, B = row['schedule_type'], row['nominal_B']
            steps0, _, pre = records.pop(0)
            off, _, w1 = records.pop(0)
            assert steps0 == 5000 and off == row['burst_steps']
            t1 = w1['first_cross_step']
            first, last, cost, pulls = t1, w1, w1['total_regret'], w1['total_pulls']
            if kind == 'burst':
                steps2, state, last = records.pop(0)
                assert steps2+off == 30000
                states[str(B)] = state
                t2 = last['first_cross_step']
                first = np.where(t1>0, t1, np.where(t2>0, off+t2, -1))
                cost = cost + last['total_regret']
                pulls = pulls + last['total_pulls']
            for i, t in enumerate(first):
                out.append(dict(budget=B, schedule=kind, replicate=i+1, first_check=int(t),
                                n_off=off, b_switch=pre['theta0'][i], w_switch=pre['w'][i],
                                b_off=w1['theta0'][i], theta_off=w1['theta'][i], rho_off=w1['rho'][i],
                                w_off=w1['w'][i], b=last['theta0'][i], w=last['w'][i],
                                window_pulls=int(w1['total_pulls'][i]), total_pulls=int(pulls[i]),
                                regret=cost[i]))
        assert not records
        csvfile(dest/'schedule_runs.csv', out)
        putjson(dest/'burst_rng.json', states)
    if exp == 6:
        assert len(parallel) == 1600
        csvfile(dest/'parallel_runs.csv', parallel)
    putjson(dest/f'exp{exp}.json', report)
    print(key, report['match'], report['numeric_fields'], 'numeric fields,', len(report['roundoff_only']),
          'roundoff differences.', flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT/'validation/replay')
    p.add_argument('--experiments', nargs='+', type=int, default=[4,1,6,2,3,5,7,8])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for exp in args.experiments:
        run(exp, args.out)

if __name__ == '__main__':
    main()
