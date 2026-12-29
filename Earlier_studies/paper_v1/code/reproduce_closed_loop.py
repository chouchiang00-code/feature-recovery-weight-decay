"""Replay Experiments 10--18 in an isolated directory and compare all records.

Usage: python -B paper_v1/code/reproduce_closed_loop.py
If versions or operating systems differ, run verify_closed_loop.py as well.
"""
from __future__ import annotations
import hashlib
import sys
import shutil
import tempfile
import subprocess
from pathlib import Path

SCRIPTS = ["run_closed_loop.py","run_passage_law.py","run_policy_transfer.py",
           "verify_policy_transfer.py","run_width_test.py","run_tanh_control.py",
           "critical_scaling.py","run_critical_window.py","run_asymmetric.py"]
SHARED = ["closed_loop_common.py","closed_loop_theory.py"]
HERE = Path(__file__).resolve().parent
DATA = HERE.parent/"data"/"closed_loop"


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    with tempfile.TemporaryDirectory(prefix="trap_replay_") as temp:
        source = Path(temp)/"paper_v1"/"code"
        source.mkdir(parents=True)
        for filename in SHARED+SCRIPTS:
            shutil.copy2(HERE/filename,source/filename)
        for filename in SCRIPTS:
            print("Running",filename,flush=True)
            subprocess.run([sys.executable,"-B",str(source/filename)],cwd=source,check=True)
        out = source.parent/"data"/"closed_loop"
        generated = {p.name for p in out.iterdir() if p.suffix in {".json",".csv"}}
        saved = {p.name for p in DATA.iterdir() if p.suffix in {".json",".csv"}}
        if generated != saved:
            raise ValueError(("Mismatched file inventory",sorted(generated ^ saved)))
        bad = []
        for filename in sorted(generated):
            h = checksum(out/filename)
            if h!=checksum(DATA/filename):
                bad.append(filename)
            else:
                print("MATCH",h,filename)
        if bad:
            raise ValueError(("Byte differences, check dependency and CPU versions first",bad))
        print("Exact file matches",len(generated),flush=True)


if __name__=="__main__":
    main()
