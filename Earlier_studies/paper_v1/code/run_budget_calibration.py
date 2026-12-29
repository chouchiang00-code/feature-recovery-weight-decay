"""Experiment 9: first-passage budget calibration for the original SGD learner.

Run with Python, NumPy and SciPy. Each cell uses independent trajectories under
a sustained maximum-intensity burst. A shorter burst shares the same prefix, so
its by-withdrawal crossing probability can be evaluated from the same times.
"""

import itertools
import json
import math
from pathlib import Path
import platform
import tempfile

import numpy as np
import scipy
from scipy.stats import binom

from run_experiments import DATA_DIR, mf_crossing_steps, simulate_single_feature, wilson_ci, write_csv


S0_VALUES = (0.02, 0.05, 0.15)
DECAY_RATES = (0.0075, 0.02, 0.06)
RATIOS = (0.50, 0.65, 0.80, 0.90, 1.00, 1.10, 1.25, 1.50, 2.00)
M, G, SIGMA, ETA = -0.5, 1.5, 0.5, 0.02
W_REC = 0.5
U_MINUS, U_BAR = 0.004, 0.1
BURST_EPS = 2 * U_BAR
RATE_DIFFERENCE = U_BAR - U_MINUS
N = 1024
SEED = 2026120901


def budget_reference(s0, lam):
    """Theoretical minimum extra exploration, expressed in nominal pulls."""
    steps = mf_crossing_steps(U_BAR, s0, math.sqrt(W_REC), G, lam, ETA)
    if not (0 < s0 < math.sqrt(W_REC) and U_MINUS * G < lam and math.isfinite(steps)):
        raise ValueError("Parameters do not satisfy the assumptions of the budget proposition.")
    return RATE_DIFFERENCE * steps


def rank_budget(observed_steps, rank):
    """Budget of a 1-indexed event order statistic; unavailable if censored."""
    if 1 <= rank <= observed_steps.size:
        return float(observed_steps[rank - 1] * RATE_DIFFERENCE)
    return None


def simulate_cell(s0, lam, child_seed):
    reference = budget_reference(s0, lam)
    cutoffs = [math.floor(ratio * reference / RATE_DIFFERENCE) for ratio in RATIOS]
    max_steps = cutoffs[-1]
    run = simulate_single_feature(
        rng=np.random.default_rng(child_seed), shape=(N,), steps=max_steps,
        G=G, eps=BURST_EPS, eta=ETA, lam=lam, m=M, sigma=SIGMA,
        theta0_init=M, theta_init=s0, rho_init=s0, w_rec=W_REC, check_every=1,
    )
    first = run["first_cross_step"]
    assert np.array_equal(run["crossed"], first >= 1)
    observed = np.sort(first[first >= 1])
    assert np.all(observed <= max_steps)
    cell = {"s0": s0, "lambda": lam}
    grid = []
    for ratio, cutoff in zip(RATIOS, cutoffs):
        count = int(observed.searchsorted(cutoff, side="right"))
        lo, hi = wilson_ci(count, N)
        grid.append({
            **cell, "b_star": reference, "ratio": ratio, "cutoff_steps": cutoff,
            "nominal_budget": RATE_DIFFERENCE * cutoff, "n": N, "crossed": count,
            "p_cross": count / N, "ci_low": lo, "ci_high": hi,
        })

    # Equal-tailed distribution-free pointwise interval for the population median.
    # With ties, the binomial confidence interval remains conservative.
    lower_rank = int(binom.ppf(0.025, N, 0.5))
    upper_rank = int(binom.ppf(0.975, N, 0.5)) + 1
    b50 = rank_budget(observed, math.ceil(N * 0.5))
    summary = {
        **cell, "b_star": reference, "n": N, "max_steps": max_steps,
        "n_censored": N - int(observed.size),
        "b10": rank_budget(observed, math.ceil(N * 0.10)), "b50": b50,
        "b90": rank_budget(observed, math.ceil(N * 0.90)),
        "b50_lo": rank_budget(observed, lower_rank),
        "b50_hi": rank_budget(observed, upper_rank),
        "b50_over_star": b50 / reference if b50 is not None else None,
    }
    raw = [
        {**cell, "replicate": i, "max_steps": max_steps,
         "first_cross_step": int(step) if step >= 1 else None}
        for i, step in enumerate(first, start=1)
    ]
    return grid, summary, raw


def main():
    grid_rows, summary_rows, trajectory_rows = [], [], []
    cells = list(itertools.product(S0_VALUES, DECAY_RATES))
    children = np.random.SeedSequence(SEED).spawn(len(cells))
    for (s0, lam), child in zip(cells, children):
        grid, summary, raw = simulate_cell(s0, lam, child)
        grid_rows.extend(grid)
        summary_rows.append(summary)
        trajectory_rows.extend(raw)
        print(f"s0={s0:g}, lambda={lam:g}, B*={summary['b_star']:.3f}, "
              f"B50={summary['b50']}, censored={summary['n_censored']}", flush=True)

    metadata = {
        "experiment": "9, by-withdrawal first-passage calibration under a maximum-rate burst",
        "master_seed": SEED, "rng": "numpy.default_rng (PCG64)",
        "cell_order": "s0 outer, lambda inner, with one independent SeedSequence child per cell",
        "s0": S0_VALUES, "lambda": DECAY_RATES, "budget_ratios": RATIOS,
        "n_per_cell": N, "g": G, "m": M, "sigma": SIGMA, "eta": ETA,
        "u_minus": U_MINUS, "u_bar": U_BAR, "w_rec": W_REC, "theta0_init": M,
        "theta_init": "s0", "rho_init": "s0", "commitment_steps": 0,
        "event": "first post-update step (1-based) with theta*rho > w_rec",
        "budget_unit": "nominal additional pulls = (u_bar-u_minus) * burst steps",
        "probability_curve": "within cell, all budgets use prefixes of the same trajectories",
        "censoring": "blank first_cross_step means no event by max_steps; blank quantile/bound means unobserved at max_steps",
        "probability_ci": "pointwise 95% Wilson with z=1.96",
        "quantile": "empirical inverse CDF, order ceil(q*n) among all n trajectories",
        "median_ci": "pointwise binomial order statistics with ranks qbinom(.025,n,.5) and qbinom(.975,n,.5)+1 (one-based)",
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
    }
    with tempfile.TemporaryDirectory(dir=DATA_DIR) as temp_dir:
        out = Path(temp_dir)
        write_csv(out / "table9_budget_calibration.csv", grid_rows)
        write_csv(out / "table9_budget_summary.csv", summary_rows)
        write_csv(out / "exp9_first_passage.csv", trajectory_rows)
        (out / "exp9_calibration_protocol.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        for source in out.iterdir():
            source.replace(DATA_DIR / source.name)


if __name__ == "__main__":
    main()
