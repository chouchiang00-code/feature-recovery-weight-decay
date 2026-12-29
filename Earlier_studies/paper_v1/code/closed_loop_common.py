"""Utilities shared by the closed-loop experiments. Float64 throughout."""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import platform

for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

DIR = Path(__file__).resolve().parents[1] / "data" / "closed_loop"
DIR.mkdir(parents=True, exist_ok=True)


def csv_out(name, rows):
    rows = list(rows)
    assert rows and all(set(r) == set(rows[0]) for r in rows)
    with (DIR / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def log_protocol(name, **kw):
    d = {"python": platform.python_version(), "numpy": np.__version__, **kw}
    (DIR / name).write_text(json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False)
                            + "\n", encoding="utf-8")


def wilson(k, n, z=1.959963984540054):
    p = k / n
    den = 1 + z*z/n
    mid = (p + z*z/(2*n)) / den
    rad = z * math.sqrt(p*(1-p)/n+z*z/(4*n*n)) / den
    return max(0.0, mid-rad), min(1.0, mid+rad)


def binary_summary(y, tag):
    a = np.asarray(y, dtype=bool)
    n, k = a.size, int(a.sum())
    lo, hi = wilson(k, n)
    return {tag + "_n": k, tag: k/n, tag + "_lo": lo, tag + "_hi": hi}


def numeric_summary(y, tag):
    a = np.asarray(y, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ArithmeticError("Non-finite observations in " + tag)
    return {tag: float(a.mean()), tag+"_se": float(a.std(ddof=1)/np.sqrt(len(a))),
            tag+"_sd": float(a.std(ddof=1)), tag+"_median": float(np.median(a))}


def paired(y, x, tag):
    delta = np.asarray(y, dtype=float)-np.asarray(x, dtype=float)
    return {tag: float(delta.mean()), tag+"_se": float(delta.std(ddof=1)/np.sqrt(len(delta)))}


def step_rate(arm, t, duration, window, base, cap):
    if arm in ("baseline", "no_decay") or t >= window:
        return base
    if arm == "uniform":
        return base + (cap-base) * duration / window
    if arm == "early":
        return cap if t < duration else base
    if arm == "late":
        return cap if t >= window-duration else base
    raise ValueError(arm)
