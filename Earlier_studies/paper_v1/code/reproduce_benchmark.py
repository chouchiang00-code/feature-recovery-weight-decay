"""Replay Experiments 1--9 and the two extra controls without touching saved data.

Useful for cross-version checks. A numeric comparison (rel_tol=1e-10,
abs_tol=1e-12) is attempted if a CSV differs byte for byte. Experiment metadata
are compared except for dependency versions and elapsed execution time.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
SCRIPTS = ["run_experiments.py", "run_budget_calibration.py", "run_budget_followup.py",
           "run_paired_gate_control.py", "run_equal_budget_control.py"]
SKIP = {"elapsed_seconds", "python_version", "numpy_version", "python", "numpy", "scipy"}


def compare(a, b, name):
    if a == b:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            raise ValueError((name, "different keys", a.keys() ^ b.keys()))
        for k in a.keys()-SKIP:
            compare(a[k], b[k], name+"/"+k)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ValueError((name, "length", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, name+"/"+str(i))
        return
    try:
        x, y = float(a), float(b)
        if math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-12) or (math.isnan(x) and math.isnan(y)):
            return
    except (ValueError, TypeError):
        pass
    raise ValueError((name, a, b))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix == ".csv":
            return list(csv.reader(f))
        return json.load(f)


def main():
    with tempfile.TemporaryDirectory(prefix="trap_benchmark_") as temp:
        target = Path(temp)/"paper_v1"/"code"
        target.mkdir(parents=True)
        for f in SCRIPTS:
            shutil.copy2(HERE/f, target/f)
        for f in SCRIPTS:
            print("Running", f, flush=True)
            subprocess.run([sys.executable, "-B", "-u", str(target/f)], cwd=target, check=True)
        out = target.parent/"data"
        saved = {p.name for p in DATA.iterdir() if p.suffix in (".csv", ".json")}
        generated = {p.name for p in out.iterdir() if p.suffix in (".csv", ".json")}
        if saved != generated:
            raise ValueError(("unexpected file inventory", sorted(saved ^ generated)))
        exact, differences = 0, []
        for f in sorted(saved):
            if (out/f).read_bytes() == (DATA/f).read_bytes():
                print("BYTE MATCH", f)
                exact += 1
            else:
                try:
                    compare(read(out/f), read(DATA/f), f)
                    print("NUMERIC MATCH (excluding runtime and dependency metadata)", f)
                except ValueError as err:
                    differences.append(str(err))
        print("Exact file matches", exact, "of", len(saved))
        if differences:
            raise ValueError(differences)
        print("All benchmark results agree within tolerance.")


if __name__ == "__main__":
    main()
