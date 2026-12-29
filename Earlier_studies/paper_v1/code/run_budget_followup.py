"""Experiment 9, fixed-horizon companion to the burst-end first-passage scan.

Run with Python and NumPy. Each seed child supplies independent trajectories for
one (s0, decay rate, budget ratio) cell. Continue those same trajectories at
baseline exploration after the burst and record any subsequent first crossings.
"""

import math
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from run_experiments import BASE_PARAMS, DATA_DIR, mf_crossing_steps
from run_experiments import simulate_single_feature, wilson_ci, write_csv


SEED = 2026120902
HORIZON = 30_000
N_RUNS = 512
U_BAR = 0.10
S0_VALUES = (0.02, 0.05, 0.15)
DECAY_RATES = (0.0075, 0.02, 0.06)
BUDGET_RATIOS = (0.80, 1.00, 1.25)


def run_cell(condition, child_seed):
    s0, lam, ratio = condition
    p = BASE_PARAMS
    u_minus = p["eps_base"] / 2
    step_cost = U_BAR - u_minus
    theory_steps = mf_crossing_steps(U_BAR, s0, math.sqrt(p["w_rec"]), p["g"],
                                     lam, p["eta"])
    budget_star = step_cost * theory_steps
    burst_steps = math.floor(ratio * budget_star / step_cost)
    if not 0 < burst_steps < HORIZON:
        raise ValueError("The burst length must lie within the observation horizon.")

    sim = dict(rng=np.random.default_rng(child_seed), shape=(N_RUNS,), G=p["g"],
               eta=p["eta"], lam=lam, m=p["m"], sigma=p["sigma"],
               w_rec=p["w_rec"], check_every=1)
    burst = simulate_single_feature(
        **sim, steps=burst_steps, eps=2 * U_BAR, theta0_init=p["m"],
        theta_init=s0, rho_init=s0)
    followup = simulate_single_feature(
        **sim, steps=HORIZON - burst_steps, eps=p["eps_base"],
        theta0_init=burst["theta0"], theta_init=burst["theta"], rho_init=burst["rho"])
    by_burst = burst["crossed"]
    late_only = ~by_burst & followup["crossed"]
    by_horizon = by_burst | followup["crossed"]
    final = followup["w"] > p["w_rec"]
    if np.any(final & ~by_horizon):
        raise RuntimeError("Final recovery must be counted as a crossing by the horizon.")
    row = dict(s0=s0, lam=lam, ratio=ratio, n=N_RUNS, horizon=HORIZON,
               u_minus=u_minus, u_bar=U_BAR, bstar_pulls=budget_star,
               burst_steps=burst_steps, nominal_pulls=step_cost * burst_steps,
               seed=SEED, seed_child=child_seed.spawn_key[0])
    for name, event in (("burst", by_burst), ("horizon", by_horizon), ("final", final)):
        count = int(np.count_nonzero(event))
        lo, hi = wilson_ci(count, N_RUNS)
        row.update({f"{name}_count": count, f"{name}_p": count / N_RUNS,
                    f"{name}_lo": lo, f"{name}_hi": hi})
    row["late_only_count"] = int(np.count_nonzero(late_only))
    assert row["late_only_count"] == row["horizon_count"] - row["burst_count"]
    return row


def main():
    conditions = list(product(S0_VALUES, DECAY_RATES, BUDGET_RATIOS))
    children = np.random.SeedSequence(SEED).spawn(len(conditions))
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for row in pool.map(run_cell, conditions, children):
            rows.append(row)
            print(f"Completed {len(rows)}/{len(conditions)} follow-up cells.", flush=True)

    filename = "table9_budget_followup.csv"
    with TemporaryDirectory(dir=DATA_DIR) as tmp:
        provisional = Path(tmp) / filename
        write_csv(provisional, rows)
        provisional.replace(DATA_DIR / filename)


if __name__ == "__main__":
    main()
