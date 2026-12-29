"""Experiment 6 control with matched exposure, horizons and check times.

Run python -B paper_v1/code/run_equal_budget_control.py. Each position has
200 independently drawn H0 states, shared within pairs of post-switch runs.
The two post-switch streams are independent of each other and of H0.
"""
from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from run_experiments import BASE_PARAMS as P, DATA_DIR, simulate_multi_exact

SEED = 2026121706
N, K, D = 200, 8, 4
RATE, CHECK, ROUNDS, TAIL = 0.1, 10, 12000, 3000
WAIT_RATE = (1 - RATE) * P["eps_base"] / (2 * K)
C = (P["lam"] - WAIT_RATE * P["g"]) / (RATE * P["g"] - P["lam"])


def plans():
    """Round cumulative boundaries, keeping the horizon exactly fixed."""
    weights = (1 + C) ** np.arange(K)
    ends = CHECK * np.rint(ROUNDS / CHECK * np.cumsum(weights) / weights.sum()).astype(int)
    lengths = {
        "fixed": np.full(K, ROUNDS // K, dtype=int),
        "geometric": np.diff(ends, prepend=0),
    }
    for blocks in lengths.values():
        assert sum(blocks) == ROUNDS and np.all(blocks > 0)
        assert np.all(blocks % CHECK == 0) and TAIL % CHECK == 0
    return lengths


def simulate_position(job):
    fault, seed = job
    h0_seed, fixed_seed, geom_seed = seed.spawn(3)
    common = dict(n_runs=N, K=K, D=D, eps_base=P["eps_base"], eta=P["eta"],
                  lam=P["lam"], m=P["m"], sigma=P["sigma"], check_every=CHECK,
                  w_rec=P["w_rec"], fault_action=fault, fault_feat=0)
    # The fault index affects only the measured coordinate and the H1 reward.
    initial = simulate_multi_exact(
        rng=np.random.default_rng(h0_seed), steps=P["T0"], G_mat=np.zeros((K, D)),
        theta_init=np.full((N, K, D), 0.1), rho_init=np.full((N, D), 0.1),
        theta0_init=np.zeros((N, K)), forced_probs=None, **common,
    )
    g = np.zeros((K, D))
    g[fault, 0] = P["g"]
    results = {}
    for (name, lengths), sub in zip(plans().items(), (fixed_seed, geom_seed)):
        state = initial  # simulate_multi_exact copies its input arrays
        rng = np.random.default_rng(sub)
        first = np.full(N, -1, dtype=int)
        pulls = np.zeros(N, dtype=int)
        elapsed = 0
        for index, length in enumerate([*lengths, TAIL]):
            force = None
            if index < K:
                force = np.zeros(K)
                force[index] = RATE
            state = simulate_multi_exact(
                rng=rng, steps=int(length), G_mat=g, theta_init=state["theta"],
                rho_init=state["rho"], theta0_init=state["theta0"],
                forced_probs=force, **common,
            )
            new = (first < 0) & state["crossed"]
            first[new] = elapsed + state["first_cross_step"][new]
            pulls += state["total_pulls"]
            elapsed += int(length)
        end = int(sum(lengths[:fault + 1]))
        start = end - int(lengths[fault])
        final = state["theta"][:, fault, 0] * state["rho"][:, 0]
        ever = first > 0
        assert elapsed == ROUNDS + TAIL and np.all(first[ever] % CHECK == 0)
        assert np.all(np.isfinite(final)) and np.all(ever[final > P["w_rec"]])
        results[name] = dict(
            start=start, end=end, first=first, final_weight=final, pulls=pulls,
            by_block=(ever & (first <= end)), in_block=((first > start) & (first <= end)),
            by_horizon=ever, final=(final > P["w_rec"]),
        )
    return results


def write_csv(filename, rows):
    with (DATA_DIR / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("c =", C, "block lengths:", plans(), flush=True)
    jobs = enumerate(np.random.SeedSequence(SEED).spawn(K))
    with ProcessPoolExecutor(max_workers=4) as pool:
        cells = list(pool.map(simulate_position, jobs))
    measures = ("by_block", "in_block", "by_horizon", "final")
    rows, runs = [], []
    for pos, cell in enumerate(cells, 1):
        for name, out in cell.items():
            row = dict(seed=SEED, position=pos, schedule=name, n=N,
                       block_steps=out["end"] - out["start"], block_end=out["end"],
                       horizon=ROUNDS + TAIL, expected_forced_pulls=ROUNDS * RATE,
                       mean_total_risky_pulls=out["pulls"].mean())
            for measure in measures:
                row[measure + "_n"] = int(out[measure].sum())
                row[measure + "_rate"] = out[measure].mean()
            rows.append(row)
            for i in range(N):
                runs.append(dict(position=pos, schedule=name, pair=i+1,
                                 first_check=int(out["first"][i]),  # -1 if censored
                                 final_weight=out["final_weight"][i],
                                 total_risky_pulls=int(out["pulls"][i])))
            print(pos, name, *(row[m + "_n"] for m in measures))
    write_csv("equal_budget_control.csv", rows)
    write_csv("equal_budget_control_runs.csv", runs)
    # Equal position weights. Estimate paired variances within each position.
    for measure in measures:
        fixed, geom = (np.array([cell[s][measure] for cell in cells], dtype=float)
                       for s in plans())
        d = geom - fixed
        se = np.sqrt(d.var(axis=1, ddof=1).sum() / (K * K * N))
        print(measure, "fixed, geometric, difference, paired stratified MCSE:",
              fixed.mean(), geom.mean(), d.mean(), se)


if __name__ == "__main__":
    main()
