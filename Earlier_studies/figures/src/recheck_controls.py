"""Re-run the archived calibration and controls in a disposable folder."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import platform
import numpy as np
import scipy

ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'paper_v1'
TASKS={'run_budget_calibration.py':['table9_budget_calibration.csv','table9_budget_summary.csv',
                                    'exp9_first_passage.csv'],
       'run_budget_followup.py':['table9_budget_followup.csv'],
       'run_paired_gate_control.py':['paired_gate_control.csv'],
       'run_equal_budget_control.py':['equal_budget_control.csv','equal_budget_control_runs.csv']}

def canonical(path):
    return path.read_bytes().replace(b'\r\n',b'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'validation/replay')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='independent_reproduction_') as td:
        base=Path(td)
        (base/'code').mkdir()
        for name in ['run_experiments.py',*TASKS]:
            shutil.copy2(P/'code'/name,base/'code'/name)
        results={}
        for name, files in TASKS.items():
            print('Verifying',name,flush=True)
            log=subprocess.run([sys.executable,'-B',str(base/'code'/name)],cwd=base,
                               stdout=subprocess.PIPE,check=True)
            for f in files:
                org=P/'data'/f
                new=base/'data'/f
                aa,bb=canonical(org),canonical(new)
                if aa!=bb:
                    raise ValueError(f'Reproduction differs from {org}. Kept original intact.')
                results[f]=dict(script=name, match='exact (LF-normalized)',
                       rows=len(aa.splitlines())-1, sha256_LF=hashlib.sha256(aa).hexdigest())
                print(f,results[f]['rows'],'rows match',flush=True)
        report=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                    tables=results)
        (args.out/'controls.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':
    main()
