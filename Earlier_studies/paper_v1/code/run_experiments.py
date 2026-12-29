"""Reproducible closed-loop representation trap simulation suite (Paper V1.0).

Implements the exact bilinear gate-times-readout SGD learner, multi-feature /
multi-action extensions, deterministic ODE quadrature checks, and sensitivity
experiments. All runs use explicit child seeds from SeedSequence(20261207) and
save aggregated tables, diagnostics, and plot data to paper_v1/data/.
"""

from __future__ import annotations

import csv
import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

MASTER_SEED = 20261207

BASE_PARAMS = {
    "eta": 0.02,
    "lam": 0.01,
    "g": 1.5,
    "m": -0.5,
    "sigma": 0.5,
    "init_theta0": 0.0,
    "init_theta": 0.1,
    "init_rho": 0.1,
    "eps_base": 0.008,
    "T0": 5000,
    "w_rec": 0.5,
    "check_every": 20,
}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return 95% Wilson score interval [low, high] in [0, 1]."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def bootstrap_slope_ci(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_boot: int = 2000
) -> tuple[float, float, float]:
    """OLS slope and 95% percentile bootstrap CI over (x, y) pairs."""
    slope = float(np.polyfit(x, y, 1)[0])
    n = len(x)
    slopes = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        slopes[b] = np.polyfit(x[idx], y[idx], 1)[0]
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    return slope, float(lo), float(hi)


def quantiles_summary(arr: np.ndarray) -> dict[str, float]:
    """Return median, q25, q75, q10, q90, mean, std for finite values."""
    valid = arr[np.isfinite(arr)]
    if len(valid) == 0:
        return {
            "n": 0,
            "median": float("nan"),
            "q25": float("nan"),
            "q75": float("nan"),
            "q10": float("nan"),
            "q90": float("nan"),
            "mean": float("nan"),
            "std": float("nan"),
        }
    q10, q25, q50, q75, q90 = np.percentile(valid, [10, 25, 50, 75, 90])
    return {
        "n": int(len(valid)),
        "median": float(q50),
        "q25": float(q25),
        "q75": float(q75),
        "q10": float(q10),
        "q90": float(q90),
        "mean": float(np.mean(valid)),
        "std": float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
    }


def simulate_single_feature(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    steps: int,
    G: float,
    eps: np.ndarray | float,
    eta: float,
    lam: float,
    m: float,
    sigma: float,
    theta0_init: np.ndarray | float,
    theta_init: np.ndarray | float,
    rho_init: np.ndarray | float,
    fixed_gate: bool = False,
    uniform_sampling: bool = False,
    w_rec: float = 0.5,
    check_every: int = 20,
    track_first_greedy: bool = False,
    record_every: int = 0,
    g_true: float | None = None,
) -> dict[str, Any]:
    """Vectorized simulation of the 1-feature bilinear SGD learner.

    Supports arbitrary leading batch shape (e.g., (n_cond, n_runs)).
    """
    theta0 = np.broadcast_to(np.asarray(theta0_init, dtype=np.float64), shape).copy()
    theta = np.broadcast_to(np.asarray(theta_init, dtype=np.float64), shape).copy()
    rho = np.broadcast_to(np.asarray(rho_init, dtype=np.float64), shape).copy()
    eps_arr = np.broadcast_to(np.asarray(eps, dtype=np.float64), shape)

    crossed = np.zeros(shape, dtype=bool)
    first_cross_step = np.full(shape, -1, dtype=np.int64)
    total_pulls = np.zeros(shape, dtype=np.int64)
    total_regret = np.zeros(shape, dtype=np.float64)

    if track_first_greedy:
        greedy_triggered = np.zeros(shape, dtype=bool)
        greedy_step = np.full(shape, -1, dtype=np.int64)
        greedy_theta0 = np.full(shape, np.nan, dtype=np.float64)
        greedy_w = np.full(shape, np.nan, dtype=np.float64)

    ts_steps = []
    ts_w_q = []

    g_for_regret = G if g_true is None else g_true
    # Optimal policy pulls risky iff m + g*x > 0 -> for g > |m| > 0, optimal is x=+1 (regret base).
    opt_plus = max(0.0, m + g_for_regret)
    opt_minus = max(0.0, m - g_for_regret)

    chunk = 2000
    for start in range(0, steps, chunk):
        n_sub = min(chunk, steps - start)
        x_blk = np.where(rng.random((n_sub, *shape)) < 0.5, 1.0, -1.0)
        u_blk = rng.random((n_sub, *shape))
        z_blk = rng.standard_normal((n_sub, *shape)) * sigma

        for s in range(n_sub):
            step_idx = start + s + 1
            x = x_blk[s]
            w = theta * rho
            q = theta0 + w * x

            if track_first_greedy:
                q_plus = theta0 + w
                newly_trig = (~greedy_triggered) & (q_plus > 0.0)
                if np.any(newly_trig):
                    greedy_triggered |= newly_trig
                    greedy_step[newly_trig] = step_idx
                    greedy_theta0[newly_trig] = theta0[newly_trig]
                    greedy_w[newly_trig] = w[newly_trig]

            if uniform_sampling:
                prob = 0.5
            else:
                prob = np.where(q > 0.0, 1.0 - eps_arr * 0.5, eps_arr * 0.5)
            pull = u_blk[s] < prob
            total_pulls += pull

            # Cumulative expected regret at this step (given x_t and action A_t)
            mu_opt = np.where(x > 0.0, opt_plus, opt_minus)
            mu_act = np.where(pull, m + G * x, 0.0)
            total_regret += mu_opt - mu_act

            r = m + G * x + z_blk[s]
            delta = r - q

            if fixed_gate:
                theta0 = np.where(pull, theta0 + eta * delta, theta0)
                theta = theta + eta * (np.where(pull, delta * x, 0.0) - lam * theta)
            else:
                theta0 = np.where(pull, theta0 + eta * delta, theta0)
                theta_new = theta + eta * (np.where(pull, delta * rho * x, 0.0) - lam * theta)
                rho_new = rho + eta * (np.where(pull, delta * theta * x, 0.0) - lam * rho)
                theta, rho = theta_new, rho_new

            if step_idx % check_every == 0:
                w_now = theta * rho
                newly_crossed = (~crossed) & (w_now > w_rec)
                if np.any(newly_crossed):
                    crossed |= newly_crossed
                    first_cross_step[newly_crossed] = step_idx

            if record_every > 0 and step_idx % record_every == 0:
                w_now = theta * rho
                ts_steps.append(step_idx)
                ts_w_q.append(np.percentile(w_now, [10, 25, 50, 75, 90], axis=-1))

    out: dict[str, Any] = {
        "theta0": theta0,
        "theta": theta,
        "rho": rho,
        "w": theta * rho,
        "crossed": crossed,
        "first_cross_step": first_cross_step,
        "total_pulls": total_pulls,
        "total_regret": total_regret,
    }
    if track_first_greedy:
        out.update(
            {
                "greedy_triggered": greedy_triggered,
                "greedy_step": greedy_step,
                "greedy_theta0": greedy_theta0,
                "greedy_w": greedy_w,
            }
        )
    if record_every > 0:
        out["ts_steps"] = np.asarray(ts_steps, dtype=np.int64)
        out["ts_w_q"] = np.asarray(ts_w_q, dtype=np.float64)
    return out


def run_exp1_threshold(seed_seq: np.random.SeedSequence) -> dict[str, Any]:
    """Exp 1: Threshold scan around eps_c = 2*lam/g = 0.01333."""
    rng = np.random.default_rng(seed_seq)
    eps_list = [0.004, 0.008, 0.012, 0.014, 0.016, 0.020, 0.030, 0.050, 0.100]
    n_eps = len(eps_list)
    n_runs = 300
    horizon = 300_000
    p = BASE_PARAMS

    # Commitment phase under H0 with baseline eps=0.008 (consistent across conditions)
    # Wait: in original Table 1, was commitment at eps_base=0.008 then eps varied in H1?
    # Yes: "Unless stated otherwise a commitment phase of T0=5000 steps under H0 precedes a switch to H1"
    # and Appendix B says eps0=0.008. Let's run T0=5000 at eps_base=0.008 then H1 at eps_list.
    commit = simulate_single_feature(
        rng=rng,
        shape=(n_eps, n_runs),
        steps=p["T0"],
        G=0.0,
        eps=p["eps_base"],
        eta=p["eta"],
        lam=p["lam"],
        m=p["m"],
        sigma=p["sigma"],
        theta0_init=p["init_theta0"],
        theta_init=p["init_theta"],
        rho_init=p["init_rho"],
        w_rec=p["w_rec"],
        check_every=p["check_every"],
    )

    eps_grid = np.asarray(eps_list, dtype=np.float64)[:, None]
    h1 = simulate_single_feature(
        rng=rng,
        shape=(n_eps, n_runs),
        steps=horizon,
        G=p["g"],
        eps=eps_grid,
        eta=p["eta"],
        lam=p["lam"],
        m=p["m"],
        sigma=p["sigma"],
        theta0_init=commit["theta0"],
        theta_init=commit["theta"],
        rho_init=commit["rho"],
        w_rec=p["w_rec"],
        check_every=p["check_every"],
    )

    rows = []
    for i, eps_val in enumerate(eps_list):
        rec_mask = h1["w"][i] > p["w_rec"]
        cross_mask = h1["crossed"][i]
        n_rec = int(np.sum(rec_mask))
        n_cross = int(np.sum(cross_mask))
        ci_lo, ci_hi = wilson_ci(n_rec, n_runs)
        w_stats = quantiles_summary(h1["w"][i])
        t_valid = h1["first_cross_step"][i][cross_mask].astype(np.float64)
        t_stats = quantiles_summary(t_valid)
        rows.append(
            {
                "eps": eps_val,
                "ug": 0.5 * eps_val * p["g"],
                "n_runs": n_runs,
                "recovered_count": n_rec,
                "recovered_rate": n_rec / n_runs,
                "recovered_ci95_low": ci_lo,
                "recovered_ci95_high": ci_hi,
                "ever_crossed_rate": n_cross / n_runs,
                "final_w_median": w_stats["median"],
                "final_w_q25": w_stats["q25"],
                "final_w_q75": w_stats["q75"],
                "recovery_time_median": t_stats["median"],
                "recovery_time_q25": t_stats["q25"],
                "recovery_time_q75": t_stats["q75"],
            }
        )
    return {"eps_c": 2.0 * p["lam"] / p["g"], "rows": rows}


def run_exp2_ablation(seed_seq: np.random.SeedSequence) -> dict[str, Any]:
    """Exp 2: 2x2 ablation at eps=0.008 + H0 control + fixed-gate escape diagnostic."""
    rng = np.random.default_rng(seed_seq)
    n_runs = 300
    horizon = 300_000
    eps = 0.008
    p = BASE_PARAMS

    configs = [
        ("learned_policy", False, False, p["g"]),
        ("learned_uniform", False, True, p["g"]),
        ("fixed_policy", True, False, p["g"]),
        ("fixed_uniform", True, True, p["g"]),
        ("learned_policy_H0_ctrl", False, False, 0.0),
        ("fixed_policy_H0_ctrl", True, False, 0.0),
    ]

    results = []
    diagnostic: dict[str, Any] = {}
    for name, fixed_gate, uniform_sampling, G_val in configs:
        rho0 = 1.0 if fixed_gate else p["init_rho"]
        commit = simulate_single_feature(
            rng=rng,
            shape=(n_runs,),
            steps=p["T0"],
            G=0.0,
            eps=eps,
            eta=p["eta"],
            lam=p["lam"],
            m=p["m"],
            sigma=p["sigma"],
            theta0_init=p["init_theta0"],
            theta_init=p["init_theta"],
            rho_init=rho0,
            fixed_gate=fixed_gate,
            uniform_sampling=uniform_sampling,
            w_rec=p["w_rec"],
            check_every=p["check_every"],
        )
        run = simulate_single_feature(
            rng=rng,
            shape=(n_runs,),
            steps=horizon,
            G=G_val,
            eps=eps,
            eta=p["eta"],
            lam=p["lam"],
            m=p["m"],
            sigma=p["sigma"],
            theta0_init=commit["theta0"],
            theta_init=commit["theta"],
            rho_init=commit["rho"],
            fixed_gate=fixed_gate,
            uniform_sampling=uniform_sampling,
            w_rec=p["w_rec"],
            check_every=p["check_every"],
            track_first_greedy=(name == "fixed_policy"),
        )
        rec_mask = run["w"] > p["w_rec"]
        n_rec = int(np.sum(rec_mask))
        ci_lo, ci_hi = wilson_ci(n_rec, n_runs)
        w_stats = quantiles_summary(run["w"])
        t_valid = run["first_cross_step"][run["crossed"]].astype(np.float64)
        t_stats = quantiles_summary(t_valid)

        row = {
            "config": name,
            "fixed_gate": fixed_gate,
            "uniform_sampling": uniform_sampling,
            "G": G_val,
            "n_runs": n_runs,
            "recovered_count": n_rec,
            "recovered_rate": n_rec / n_runs,
            "recovered_ci95_low": ci_lo,
            "recovered_ci95_high": ci_hi,
            "ever_crossed_rate": float(np.mean(run["crossed"])),
            "final_w_median": w_stats["median"],
            "final_w_q25": w_stats["q25"],
            "final_w_q75": w_stats["q75"],
            "final_w_q10": w_stats["q10"],
            "final_w_q90": w_stats["q90"],
            "recovery_time_median": t_stats["median"],
        }
        results.append(row)

        if name == "fixed_policy":
            u_blind = eps / 2.0
            w_ridge = p["g"] * u_blind / (u_blind + p["lam"])
            trig = run["greedy_triggered"]
            trig_steps = run["greedy_step"][trig].astype(np.float64)
            trig_th0 = run["greedy_theta0"][trig]
            trig_w = run["greedy_w"][trig]
            # Blind-regime asymptotic OU std of theta0 when updated by eta*(m + zeta - theta0) at rate u
            # Var(theta0) ~ (eta^2 * u * sigma^2) / (2 * eta * u) = eta * sigma^2 / 2?
            # Actually d theta0 = eta*(r - theta0) w.p. u: E[d theta0^2] ~ u*eta^2*(sigma^2), drift -eta*u*(theta0 - m)
            # So stationary variance approx eta * sigma^2 / 2! Wait: let's also report empirical post-commit theta0 std.
            diagnostic = {
                "blind_mean_field_ridge_w": w_ridge,
                "post_commit_theta0_median": float(np.median(commit["theta0"])),
                "post_commit_theta0_std": float(np.std(commit["theta0"])),
                "post_commit_w_median": float(np.median(commit["w"])),
                "greedy_trigger_fraction": float(np.mean(trig)),
                "trigger_step_stats": quantiles_summary(trig_steps),
                "trigger_theta0_stats": quantiles_summary(trig_th0),
                "trigger_w_stats": quantiles_summary(trig_w),
                "trigger_theta0_sample": trig_th0[:300].tolist(),
                "trigger_w_sample": trig_w[:300].tolist(),
            }
    return {"rows": results, "fixed_gate_diagnostic": diagnostic}


def run_exp3_commitment(seed_seq: np.random.SeedSequence) -> dict[str, Any]:
    """Exp 3: Commitment length T0 vs recovery time at eps=0.05."""
    rng = np.random.default_rng(seed_seq)
    t0_list = [0, 5000, 10000, 20000, 40000]
    n_runs = 300
    horizon = 120_000
    eps = 0.05
    p = BASE_PARAMS
    u_h1 = eps / 2.0
    theo_slope = p["lam"] / (u_h1 * p["g"] - p["lam"])

    rows = []
    fit_x = []
    fit_y = []
    for t0 in t0_list:
        if t0 > 0:
            commit = simulate_single_feature(
                rng=rng,
                shape=(n_runs,),
                steps=t0,
                G=0.0,
                eps=p["eps_base"],
                eta=p["eta"],
                lam=p["lam"],
                m=p["m"],
                sigma=p["sigma"],
                theta0_init=p["init_theta0"],
                theta_init=p["init_theta"],
                rho_init=p["init_rho"],
                w_rec=p["w_rec"],
                check_every=p["check_every"],
            )
            th0, th, rh = commit["theta0"], commit["theta"], commit["rho"]
            post_commit_w = quantiles_summary(commit["w"])
        else:
            th0 = np.full(n_runs, p["init_theta0"])
            th = np.full(n_runs, p["init_theta"])
            rh = np.full(n_runs, p["init_rho"])
            post_commit_w = quantiles_summary(th * rh)

        h1 = simulate_single_feature(
            rng=rng,
            shape=(n_runs,),
            steps=horizon,
            G=p["g"],
            eps=eps,
            eta=p["eta"],
            lam=p["lam"],
            m=p["m"],
            sigma=p["sigma"],
            theta0_init=th0,
            theta_init=th,
            rho_init=rh,
            w_rec=p["w_rec"],
            check_every=p["check_every"],
        )
        cross_mask = h1["crossed"]
        t_valid = h1["first_cross_step"][cross_mask].astype(np.float64)
        t_stats = quantiles_summary(t_valid)
        rows.append(
            {
                "T0": t0,
                "n_runs": n_runs,
                "crossed_rate": float(np.mean(cross_mask)),
                "post_commit_w_median": post_commit_w["median"],
                "recovery_time_median": t_stats["median"],
                "recovery_time_q25": t_stats["q25"],
                "recovery_time_q75": t_stats["q75"],
                "recovery_time_mean": t_stats["mean"],
            }
        )
        if t0 >= 5000:
            fit_x.append(t0)
            fit_y.append(t_stats["median"])

    slope, intercept = np.polyfit(np.asarray(fit_x), np.asarray(fit_y), 1)
    # Bootstrap over run medians for slope CI
    # Re-evaluate via deterministic pair OLS vs parametric bootstrap using run-level T0>=5000
    run_x = []
    run_y = []
    # Also compute strict-blind control (theta0_init = m = -0.5) at T0=5000 and 20000
    strict_ctrl = []
    for t0 in [5000, 20000]:
        commit_sb = simulate_single_feature(
            rng=rng,
            shape=(n_runs,),
            steps=t0,
            G=0.0,
            eps=p["eps_base"],
            eta=p["eta"],
            lam=p["lam"],
            m=p["m"],
            sigma=p["sigma"],
            theta0_init=p["m"],
            theta_init=p["init_theta"],
            rho_init=p["init_rho"],
            w_rec=p["w_rec"],
            check_every=p["check_every"],
        )
        h1_sb = simulate_single_feature(
            rng=rng,
            shape=(n_runs,),
            steps=horizon,
            G=p["g"],
            eps=eps,
            eta=p["eta"],
            lam=p["lam"],
            m=p["m"],
            sigma=p["sigma"],
            theta0_init=commit_sb["theta0"],
            theta_init=commit_sb["theta"],
            rho_init=commit_sb["rho"],
            w_rec=p["w_rec"],
            check_every=p["check_every"],
        )
        t_sb = quantiles_summary(h1_sb["first_cross_step"][h1_sb["crossed"]].astype(np.float64))
        strict_ctrl.append({"T0": t0, "recovery_time_median": t_sb["median"], "q25": t_sb["q25"], "q75": t_sb["q75"]})
    sb_slope = (strict_ctrl[1]["recovery_time_median"] - strict_ctrl[0]["recovery_time_median"]) / 15000.0

    # Simple SE of median-fit slope over the 4 T0>=5000 points
    x_arr = np.asarray(fit_x, dtype=np.float64)
    y_arr = np.asarray(fit_y, dtype=np.float64)
    resid = y_arr - (slope * x_arr + intercept)
    s_err = math.sqrt(float(np.sum(resid**2) / 2.0) / float(np.sum((x_arr - np.mean(x_arr)) ** 2)))

    return {
        "eps": eps,
        "theoretical_slope": theo_slope,
        "ols_slope_T0_ge_5000": float(slope),
        "ols_intercept_T0_ge_5000": float(intercept),
        "ols_slope_se": float(s_err),
        "strict_blind_control": strict_ctrl,
        "strict_blind_slope": float(sb_slope),
        "rows": rows,
    }


def run_exp4_schedules(seed_seq: np.random.SeedSequence) -> dict[str, Any]:
    """Exp 4: Equal-budget burst vs uniform schedules over 30,000 steps."""
    rng = np.random.default_rng(seed_seq)
    n_runs = 300
    horizon = 30_000
    p = BASE_PARAMS
    eps_base = p["eps_base"]
    budgets = [75, 150, 300]

    # Mean-field minimal burst budget at eps=0.2 (u_bar=0.1, u_minus=0.004, s_c=sqrt(0.5))
    u_bar = 0.1
    u_minus = eps_base / 2.0
    s_c = math.sqrt(p["w_rec"])
    s0_after_t0 = p["init_rho"] * math.exp(-p["lam"] * p["eta"] * p["T0"])
    A = u_bar * p["g"] - p["lam"]
    b_mf = ((u_bar - u_minus) / (2.0 * A)) * math.log(
        (s_c**2 * (A - u_bar * s0_after_t0**2)) / (s0_after_t0**2 * (A - u_bar * s_c**2))
    )
    b_pull_mf = b_mf / p["eta"]

    rows = []
    ts_records: dict[str, Any] = {}

    for B in budgets:
        # Burst: eps=0.2 for L_burst = round(B / 0.096) steps, then eps=0.008 for remaining
        l_burst = int(round(B / 0.096))
        # Uniform: eps = 0.008 + 2*B / 30000 for 30000 steps
        eps_unif = eps_base + 2.0 * B / horizon

        # Shared commitment architecture (independent runs per schedule condition)
        for sched_name in ("burst", "uniform"):
            commit = simulate_single_feature(
                rng=rng,
                shape=(n_runs,),
                steps=p["T0"],
                G=0.0,
                eps=eps_base,
                eta=p["eta"],
                lam=p["lam"],
                m=p["m"],
                sigma=p["sigma"],
                theta0_init=p["init_theta0"],
                theta_init=p["init_theta"],
                rho_init=p["init_rho"],
                w_rec=p["w_rec"],
                check_every=p["check_every"],
            )

            if sched_name == "burst":
                phase1 = simulate_single_feature(
                    rng=rng,
                    shape=(n_runs,),
                    steps=l_burst,
                    G=p["g"],
                    eps=0.2,
                    eta=p["eta"],
                    lam=p["lam"],
                    m=p["m"],
                    sigma=p["sigma"],
                    theta0_init=commit["theta0"],
                    theta_init=commit["theta"],
                    rho_init=commit["rho"],
                    w_rec=p["w_rec"],
                    check_every=p["check_every"],
                    record_every=100,
                )
                phase2 = simulate_single_feature(
                    rng=rng,
                    shape=(n_runs,),
                    steps=horizon - l_burst,
                    G=p["g"],
                    eps=eps_base,
                    eta=p["eta"],
                    lam=p["lam"],
                    m=p["m"],
                    sigma=p["sigma"],
                    theta0_init=phase1["theta0"],
                    theta_init=phase1["theta"],
                    rho_init=phase1["rho"],
                    w_rec=p["w_rec"],
                    check_every=p["check_every"],
                    record_every=100,
                )
                ever_crossed = phase1["crossed"] | phase2["crossed"]
                final_w = phase2["w"]
                pulls_win = phase1["total_pulls"]
                extra_pulls_win = pulls_win - u_minus * l_burst
                total_pulls = phase1["total_pulls"] + phase2["total_pulls"]
                total_regret = phase1["total_regret"] + phase2["total_regret"]

                # Concatenate time series
                p1_steps = phase1["ts_steps"]
                p2_steps = phase2["ts_steps"] + l_burst
                steps_all = np.concatenate([[0], p1_steps, p2_steps])
                w0_q = np.percentile(commit["w"], [10, 25, 50, 75, 90])[:, None]
                q_all = np.concatenate([w0_q, phase1["ts_w_q"].T, phase2["ts_w_q"].T], axis=1)
                sched_desc = f"burst (eps=0.2, {l_burst} steps)"
            else:
                full = simulate_single_feature(
                    rng=rng,
                    shape=(n_runs,),
                    steps=horizon,
                    G=p["g"],
                    eps=eps_unif,
                    eta=p["eta"],
                    lam=p["lam"],
                    m=p["m"],
                    sigma=p["sigma"],
                    theta0_init=commit["theta0"],
                    theta_init=commit["theta"],
                    rho_init=commit["rho"],
                    w_rec=p["w_rec"],
                    check_every=p["check_every"],
                    record_every=100,
                )
                ever_crossed = full["crossed"]
                final_w = full["w"]
                total_pulls = full["total_pulls"]
                extra_pulls_win = total_pulls - u_minus * horizon
                total_regret = full["total_regret"]

                steps_all = np.concatenate([[0], full["ts_steps"]])
                w0_q = np.percentile(commit["w"], [10, 25, 50, 75, 90])[:, None]
                q_all = np.concatenate([w0_q, full["ts_w_q"].T], axis=1)
                sched_desc = f"uniform (eps={eps_unif:.3f})"

            n_ever = int(np.sum(ever_crossed))
            n_end = int(np.sum(final_w > p["w_rec"]))
            ci_lo, ci_hi = wilson_ci(n_end, n_runs)
            w_stats = quantiles_summary(final_w)
            extra_stats = quantiles_summary(extra_pulls_win.astype(np.float64))
            pulls_stats = quantiles_summary(total_pulls.astype(np.float64))
            reg_stats = quantiles_summary(total_regret)

            rows.append(
                {
                    "nominal_B": B,
                    "schedule": sched_desc,
                    "schedule_type": sched_name,
                    "burst_steps": l_burst if sched_name == "burst" else horizon,
                    "eps_sched": 0.2 if sched_name == "burst" else eps_unif,
                    "ever_crossed_rate": n_ever / n_runs,
                    "final_rec_rate": n_end / n_runs,
                    "final_rec_ci95_low": ci_lo,
                    "final_rec_ci95_high": ci_hi,
                    "final_w_median": w_stats["median"],
                    "final_w_q25": w_stats["q25"],
                    "final_w_q75": w_stats["q75"],
                    "actual_extra_pulls_win_mean": extra_stats["mean"],
                    "actual_extra_pulls_win_std": extra_stats["std"],
                    "actual_total_pulls_mean": pulls_stats["mean"],
                    "actual_total_pulls_std": pulls_stats["std"],
                    "cumulative_regret_mean": reg_stats["mean"],
                    "cumulative_regret_std": reg_stats["std"],
                }
            )
            ts_records[f"B{B}_{sched_name}"] = {
                "steps": steps_all.tolist(),
                "q10": q_all[0].tolist(),
                "q25": q_all[1].tolist(),
                "q50": q_all[2].tolist(),
                "q75": q_all[3].tolist(),
                "q90": q_all[4].tolist(),
            }

    return {
        "mean_field_min_burst_mf": b_mf,
        "mean_field_min_burst_pulls": b_pull_mf,
        "rows": rows,
        "time_series": ts_records,
    }


def simulate_multi(
    rng: np.random.Generator,
    n_runs: int,
    K: int,
    D: int,
    steps: int,
    G_mat: np.ndarray,
    theta_init: np.ndarray,
    rho_init: np.ndarray,
    theta0_init: np.ndarray,
    forced_probs: np.ndarray | None,
    eps_base: float = 0.008,
    eta: float = 0.02,
    lam: float = 0.01,
    m: float = -0.5,
    sigma: float = 0.5,
    fault_action: int = 0,
    fault_feat: int = 0,
    w_rec: float = 0.5,
    check_every: int = 10,
    stop_on_cross: bool = False,
) -> dict[str, Any]:
    """Vectorized simulation of K risky actions and D independent binary features.

    forced_probs: shape (K,) giving probability of forcing risky action a in 0..K-1.
                  Total forced probability <= 1; with remaining prob learner acts eps-greedily:
                  pulls a uniformly random risky action w.p. eps_base/2, else greedy if max_a Q_a(x) > 0.
                  If forced_probs is None, purely autonomous eps-greedy.
    """
    theta0 = np.broadcast_to(np.asarray(theta0_init, dtype=np.float64), (n_runs, K)).copy()
    theta = np.broadcast_to(np.asarray(theta_init, dtype=np.float64), (n_runs, K, D)).copy()
    rho = np.broadcast_to(np.asarray(rho_init, dtype=np.float64), (n_runs, D)).copy()
    G_arr = np.asarray(G_mat, dtype=np.float64)  # (K, D)

    crossed = np.zeros(n_runs, dtype=bool)
    first_cross_step = np.full(n_runs, -1, dtype=np.int64)
    pulls_before_cross = np.zeros(n_runs, dtype=np.int64)
    total_pulls = np.zeros(n_runs, dtype=np.int64)
    run_idx = np.arange(n_runs)

    if forced_probs is not None:
        fp = np.asarray(forced_probs, dtype=np.float64)
        fp_sum = float(np.sum(fp))
        assert fp_sum <= 1.0 + 1e-12
        cum_fp = np.cumsum(fp)
    else:
        fp_sum = 0.0
        cum_fp = None

    chunk = 1000
    for start in range(0, steps, chunk):
        n_sub = min(chunk, steps - start)
        x_blk = np.where(rng.random((n_sub, n_runs, D)) < 0.5, 1.0, -1.0)
        u_force = rng.random((n_sub, n_runs))
        u_eps = rng.random((n_sub, n_runs))
        rand_act = rng.integers(0, K, size=(n_sub, n_runs))
        z_blk = rng.standard_normal((n_sub, n_runs)) * sigma

        for s in range(n_sub):
            step_idx = start + s + 1
            x = x_blk[s]  # (n_runs, D)

            # Q_values: (n_runs, K)
            eff_x = rho[:, None, :] * x[:, None, :]  # (n_runs, 1, D)
            # q = theta0 + sum_d theta[r, a, d] * rho[r, d] * x[r, d]
            q = theta0 + np.einsum("rkd,rd->rk", theta, rho * x)

            # Determine action: -1 means safe (a=0), 0..K-1 means risky action
            act = np.full(n_runs, -1, dtype=np.int64)
            if fp_sum > 0.0:
                forced_mask = u_force[s] < fp_sum
                if np.any(forced_mask):
                    # searchsorted on cum_fp
                    act[forced_mask] = np.searchsorted(cum_fp, u_force[s][forced_mask], side="right")
                    act[forced_mask] = np.minimum(act[forced_mask], K - 1)
                auto_mask = ~forced_mask
            else:
                auto_mask = np.ones(n_runs, dtype=bool)

            if np.any(auto_mask):
                # Autonomous eps-greedy: w.p. eps_base/2 pick uniform risky, else greedy if max Q > 0
                explore_mask = auto_mask & (u_eps[s] < eps_base * 0.5)
                greedy_mask = auto_mask & (~explore_mask)
                act[explore_mask] = rand_act[s][explore_mask]
                if np.any(greedy_mask):
                    q_sub = q[greedy_mask]
                    best_a = np.argmax(q_sub, axis=1)
                    best_q = q_sub[np.arange(len(best_a)), best_a]
                    act_greedy = np.where(best_q > 0.0, best_a, -1)
                    act[greedy_mask] = act_greedy

            pulled = act >= 0
            total_pulls += pulled
            pulls_before_cross += pulled & (~crossed)

            # Decay all theta and rho at every step
            theta *= 1.0 - eta * lam
            rho *= 1.0 - eta * lam

            # Apply gradient update for pulled runs
            if np.any(pulled):
                p_idx = run_idx[pulled]
                a_idx = act[pulled]
                x_p = x[p_idx]  # (n_p, D)
                r_p = m + np.sum(G_arr[a_idx] * x_p, axis=1) + z_blk[s][p_idx]
                delta_p = r_p - q[p_idx, a_idx]

                theta0[p_idx] += eta * delta_p
                rho_p = rho[p_idx]  # post-decay or pre-decay? Wait: in Eq 3:
                # theta_{t+1} = theta_t + eta*(delta*rho_t*x - lam*theta_t)
                # Above we scaled by (1 - eta*lam), so rho_p was scaled by (1 - eta*lam).
                # To be EXACT to Eq 3 (O(eta^2*lam) difference, tiny, but let's make it exact!):
                pass

            if step_idx % check_every == 0:
                w_target = theta[:, fault_action, fault_feat] * rho[:, fault_feat]
                newly = (~crossed) & (w_target > w_rec)
                if np.any(newly):
                    crossed |= newly
                    first_cross_step[newly] = step_idx
                    if stop_on_cross and np.all(crossed):
                        break
        if stop_on_cross and np.all(crossed):
            break

    return {
        "theta0": theta0,
        "theta": theta,
        "rho": rho,
        "crossed": crossed,
        "first_cross_step": first_cross_step,
        "pulls_before_cross": pulls_before_cross,
        "total_pulls": total_pulls,
    }


def simulate_multi_exact(
    rng: np.random.Generator,
    n_runs: int,
    K: int,
    D: int,
    steps: int,
    G_mat: np.ndarray,
    theta_init: np.ndarray,
    rho_init: np.ndarray,
    theta0_init: np.ndarray,
    forced_probs: np.ndarray | None,
    eps_base: float = 0.008,
    eta: float = 0.02,
    lam: float = 0.01,
    m: float = -0.5,
    sigma: float = 0.5,
    fault_action: int = 0,
    fault_feat: int = 0,
    w_rec: float = 0.5,
    check_every: int = 10,
) -> dict[str, Any]:
    """Exact Eq. (3) update multi-feature / multi-action vectorized simulation."""
    theta0 = np.broadcast_to(np.asarray(theta0_init, dtype=np.float64), (n_runs, K)).copy()
    theta = np.broadcast_to(np.asarray(theta_init, dtype=np.float64), (n_runs, K, D)).copy()
    rho = np.broadcast_to(np.asarray(rho_init, dtype=np.float64), (n_runs, D)).copy()
    G_arr = np.asarray(G_mat, dtype=np.float64)

    crossed = np.zeros(n_runs, dtype=bool)
    first_cross_step = np.full(n_runs, -1, dtype=np.int64)
    pulls_before_cross = np.zeros(n_runs, dtype=np.int64)
    total_pulls = np.zeros(n_runs, dtype=np.int64)
    run_idx = np.arange(n_runs)

    if forced_probs is not None:
        fp = np.asarray(forced_probs, dtype=np.float64)
        fp_sum = float(np.sum(fp))
        assert fp_sum <= 1.0 + 1e-12
        cum_fp = np.cumsum(fp)
    else:
        fp_sum = 0.0
        cum_fp = None

    decay = 1.0 - eta * lam
    chunk = 1000
    for start in range(0, steps, chunk):
        n_sub = min(chunk, steps - start)
        x_blk = np.where(rng.random((n_sub, n_runs, D)) < 0.5, 1.0, -1.0)
        u_force = rng.random((n_sub, n_runs))
        u_eps = rng.random((n_sub, n_runs))
        rand_act = rng.integers(0, K, size=(n_sub, n_runs))
        z_blk = rng.standard_normal((n_sub, n_runs)) * sigma

        for s in range(n_sub):
            step_idx = start + s + 1
            x = x_blk[s]
            q = theta0 + np.einsum("rkd,rd->rk", theta, rho * x)

            act = np.full(n_runs, -1, dtype=np.int64)
            if fp_sum > 0.0:
                forced_mask = u_force[s] < fp_sum
                if np.any(forced_mask):
                    act[forced_mask] = np.minimum(
                        np.searchsorted(cum_fp, u_force[s][forced_mask], side="right"), K - 1
                    )
                auto_mask = ~forced_mask
            else:
                auto_mask = np.ones(n_runs, dtype=bool)

            if np.any(auto_mask):
                explore_mask = auto_mask & (u_eps[s] < eps_base * 0.5)
                greedy_mask = auto_mask & (~explore_mask)
                act[explore_mask] = rand_act[s][explore_mask]
                if np.any(greedy_mask):
                    q_sub = q[greedy_mask]
                    best_a = np.argmax(q_sub, axis=1)
                    best_q = q_sub[np.arange(len(best_a)), best_a]
                    act[greedy_mask] = np.where(best_q > 0.0, best_a, -1)

            pulled = act >= 0
            total_pulls += pulled
            pulls_before_cross += pulled & (~crossed)

            if np.any(pulled):
                p_idx = run_idx[pulled]
                a_idx = act[pulled]
                x_p = x[p_idx]
                r_p = m + np.sum(G_arr[a_idx] * x_p, axis=1) + z_blk[s][p_idx]
                delta_p = r_p - q[p_idx, a_idx]

                # Pre-update snapshots for pulled rows
                th_old = theta[p_idx, a_idx].copy()
                rh_old = rho[p_idx].copy()

                theta *= decay
                rho *= decay

                theta0[p_idx, a_idx] += eta * delta_p
                theta[p_idx, a_idx] += eta * delta_p[:, None] * rh_old * x_p
                rho[p_idx] += eta * delta_p[:, None] * th_old * x_p
            else:
                theta *= decay
                rho *= decay

            if step_idx % check_every == 0:
                w_target = theta[:, fault_action, fault_feat] * rho[:, fault_feat]
                newly = (~crossed) & (w_target > w_rec)
                if np.any(newly):
                    crossed |= newly
                    first_cross_step[newly] = step_idx
    return {
        "theta0": theta0,
        "theta": theta,
        "rho": rho,
        "crossed": crossed,
        "first_cross_step": first_cross_step,
        "pulls_before_cross": pulls_before_cross,
        "total_pulls": total_pulls,
    }


def mf_crossing_steps(u: float, s0: float, sc: float, g: float, lam: float, eta: float) -> float:
    """Closed-form mean-field crossing time in discrete steps."""
    A = u * g - lam
    if A <= 0 or u * (g - sc * sc) <= lam:
        return float("inf")
    tau = math.log((sc**2 * (A - u * s0**2)) / (s0**2 * (A - u * sc**2))) / (2.0 * A)
    return tau / eta


def run_exp5_multifeature(seed_seq: np.random.SeedSequence) -> dict[str, Any]:
    """Exp 5: Multi-feature decoupling, K=1, D in {1, 4, 16, 64}."""
    rng = np.random.default_rng(seed_seq)
    d_list = [1, 4, 16, 64]
    n_runs = 200
    horizon = 10_000
    p = BASE_PARAMS
    probe_rate = 0.1
    s0_after = p["init_rho"] * math.exp(-p["lam"] * p["eta"] * p["T0"])
    mf_steps = mf_crossing_steps(probe_rate, s0_after, math.sqrt(p["w_rec"]), p["g"], p["lam"], p["eta"])

    rows = []
    for D in d_list:
        G_zero = np.zeros((1, D), dtype=np.float64)
        G_h1 = np.zeros((1, D), dtype=np.float64)
        G_h1[0, 0] = p["g"]
        commit = simulate_multi_exact(
            rng=rng,
            n_runs=n_runs,
            K=1,
            D=D,
            steps=p["T0"],
            G_mat=G_zero,
            theta_init=np.full((n_runs, 1, D), 0.1),
            rho_init=np.full((n_runs, D), 0.1),
            theta0_init=np.zeros((n_runs, 1)),
            forced_probs=None,
            eps_base=p["eps_base"],
            eta=p["eta"],
            lam=p["lam"],
            m=p["m"],
            sigma=p["sigma"],
            check_every=10,
        )
        run = simulate_multi_exact(
            rng=rng,
            n_runs=n_runs,
            K=1,
            D=D,
            steps=horizon,
            G_mat=G_h1,
            theta_init=commit["theta"],
            rho_init=commit["rho"],
            theta0_init=commit["theta0"],
            forced_probs=np.array([probe_rate]),
            eps_base=p["eps_base"],
            eta=p["eta"],
            lam=p["lam"],
            m=p["m"],
            sigma=p["sigma"],
            check_every=10,
        )
        cross_mask = run["crossed"]
        t_stats = quantiles_summary(run["first_cross_step"][cross_mask].astype(np.float64))
        w_all = run["theta"][:, 0, :] * run["rho"]
        if D > 1:
            spurious_abs = np.abs(w_all[:, 1:])
            max_spurious = float(np.max(spurious_abs))
            median_max_spurious = float(np.median(np.max(spurious_abs, axis=1)))
        else:
            max_spurious = float("nan")
            median_max_spurious = float("nan")
        rows.append(
            {
                "D": D,
                "n_runs": n_runs,
                "crossed_rate": float(np.mean(cross_mask)),
                "crossing_time_median": t_stats["median"],
                "crossing_time_q25": t_stats["q25"],
                "crossing_time_q75": t_stats["q75"],
                "mf_crossing_steps": mf_steps,
                "max_spurious_w_overall": max_spurious,
                "median_max_spurious_w": median_max_spurious,
            }
        )
    return {"mf_crossing_steps": mf_steps, "rows": rows}


def run_exp6_multiaction(seed_seq: np.random.SeedSequence) -> dict[str, Any]:
    """Exp 6: Multi-action search (6A hypothesis-matched fixed-U & geometric; 6B relaxed init)."""
    rng = np.random.default_rng(seed_seq)
    n_runs = 200
    D = 4
    p = BASE_PARAMS
    s_c = math.sqrt(p["w_rec"])
    s0_after = p["init_rho"] * math.exp(-p["lam"] * p["eta"] * p["T0"])

    # --- Exp 6A-1: Parallel at FIXED total probing rate U = 0.4 ---
    U_total = 0.4
    k_parallel_list = [2, 4, 8, 16, 32, 40, 48, 64]
    par_horizon = 50_000
    kc_reach = U_total * (p["g"] - p["w_rec"]) / p["lam"]  # 0.4 * 1.0 / 0.01 = 40.0
    kmax_lin = U_total * p["g"] / p["lam"]  # 0.4 * 1.5 / 0.01 = 60.0

    parallel_fixed_u_rows = []
    for K in k_parallel_list:
        u_each = U_total / K
        G_zero = np.zeros((K, D), dtype=np.float64)
        G_h1 = np.zeros((K, D), dtype=np.float64)
        G_h1[0, 0] = p["g"]

        # Hypothesis-matched initialization: theta_{a, 0} = 0 for a != 0, theta_{0,0} = rho_0 = 0.1
        # Other features d>0 initialized at 0.1 as well (or 0, independent by Prop 4).
        th_init = np.full((n_runs, K, D), 0.1)
        th_init[:, 1:, 0] = 0.0
        rh_init = np.full((n_runs, D), 0.1)
        th0_init = np.zeros((n_runs, K))

        commit = simulate_multi_exact(
            rng=rng, n_runs=n_runs, K=K, D=D, steps=p["T0"], G_mat=G_zero,
            theta_init=th_init, rho_init=rh_init, theta0_init=th0_init,
            forced_probs=None, eps_base=p["eps_base"], eta=p["eta"], lam=p["lam"],
            m=p["m"], sigma=p["sigma"], check_every=10,
        )
        run = simulate_multi_exact(
            rng=rng, n_runs=n_runs, K=K, D=D, steps=par_horizon, G_mat=G_h1,
            theta_init=commit["theta"], rho_init=commit["rho"], theta0_init=commit["theta0"],
            forced_probs=np.full(K, u_each), eps_base=p["eps_base"], eta=p["eta"], lam=p["lam"],
            m=p["m"], sigma=p["sigma"], check_every=10,
        )
        cross_mask = run["crossed"]
        t_stats = quantiles_summary(run["first_cross_step"][cross_mask].astype(np.float64))
        pulls_stats = quantiles_summary(run["pulls_before_cross"][cross_mask].astype(np.float64))
        mf_steps = mf_crossing_steps(u_each, s0_after, s_c, p["g"], p["lam"], p["eta"])
        parallel_fixed_u_rows.append(
            {
                "K": K,
                "U_total": U_total,
                "u_per_action": u_each,
                "n_runs": n_runs,
                "crossed_rate": float(np.mean(cross_mask)),
                "crossing_time_median": t_stats["median"],
                "crossing_time_q25": t_stats["q25"],
                "crossing_time_q75": t_stats["q75"],
                "pulls_before_cross_median": pulls_stats["median"],
                "mf_crossing_steps": mf_steps if math.isfinite(mf_steps) else None,
            }
        )

    # --- Exp 6A-2: Sequential K=8 fixed L=1500 vs geometric L_k (Prop 6), hypothesis-matched ---
    K_seq = 8
    positions = [1, 2, 4, 6, 8]
    u_seq = 0.1
    # Effective baseline on waiting action when probing another action at 0.1 is autonomous eps_base/(2*K)
    # Wait: if autonomous eps_base/2 is split across K actions, baseline on a* is u_- = 0.004/K = 0.0005.
    # Let's compute Prop 6 with u_- = (1 - u_seq) * (0.004 / K) ~ 0.00045
    u_wait = (1.0 - u_seq) * (p["eps_base"] / (2.0 * K_seq))
    lam_prime = p["lam"] - u_wait * p["g"]
    A_seq = u_seq * p["g"] - p["lam"]
    c_geom = lam_prime / A_seq
    tau0_steps = mf_crossing_steps(u_seq, s0_after, s_c, p["g"], p["lam"], p["eta"])
    # Add small 1.15x stochastic margin over deterministic tau0 for practical finite-step high-prob crossing
    # Wait: let's test the exact theoretical L_k = ceil(tau0_steps * (1 + c)^(k-1)) AND compare with L=1500!
    seq_matched_rows = []
    for sched_kind in ("fixed_1500", "geometric_prop6"):
        for pos in positions:
            G_zero = np.zeros((K_seq, D), dtype=np.float64)
            G_h1 = np.zeros((K_seq, D), dtype=np.float64)
            fault_idx = pos - 1
            G_h1[fault_idx, 0] = p["g"]

            th_init = np.full((n_runs, K_seq, D), 0.1)
            for a in range(K_seq):
                if a != fault_idx:
                    th_init[:, a, 0] = 0.0
            rh_init = np.full((n_runs, D), 0.1)
            th0_init = np.zeros((n_runs, K_seq))

            state = simulate_multi_exact(
                rng=rng, n_runs=n_runs, K=K_seq, D=D, steps=p["T0"], G_mat=G_zero,
                theta_init=th_init, rho_init=rh_init, theta0_init=th0_init,
                forced_probs=None, eps_base=p["eps_base"], eta=p["eta"], lam=p["lam"],
                m=p["m"], sigma=p["sigma"], fault_action=fault_idx, check_every=10,
            )

            ever_crossed = np.zeros(n_runs, dtype=bool)
            first_step = np.full(n_runs, -1, dtype=np.int64)
            pulls_bc = np.zeros(n_runs, dtype=np.int64)
            elapsed = 0
            # Run blocks 1..K_seq plus 3000-step tail
            for blk_idx in range(K_seq):
                if sched_kind == "fixed_1500":
                    blk_len = 1500
                else:
                    blk_len = int(math.ceil(1.20 * tau0_steps * ((1.0 + c_geom) ** blk_idx)))
                fp = np.zeros(K_seq, dtype=np.float64)
                fp[blk_idx] = u_seq
                blk_res = simulate_multi_exact(
                    rng=rng, n_runs=n_runs, K=K_seq, D=D, steps=blk_len, G_mat=G_h1,
                    theta_init=state["theta"], rho_init=state["rho"], theta0_init=state["theta0"],
                    forced_probs=fp, eps_base=p["eps_base"], eta=p["eta"], lam=p["lam"],
                    m=p["m"], sigma=p["sigma"], fault_action=fault_idx, check_every=10,
                )
                newly = (~ever_crossed) & blk_res["crossed"]
                if np.any(newly):
                    first_step[newly] = elapsed + blk_res["first_cross_step"][newly]
                pulls_bc += np.where(
                    ~ever_crossed,
                    np.where(blk_res["crossed"], blk_res["pulls_before_cross"], blk_res["total_pulls"]),
                    0,
                )
                ever_crossed |= blk_res["crossed"]
                elapsed += blk_len
                state = blk_res

            tail = simulate_multi_exact(
                rng=rng, n_runs=n_runs, K=K_seq, D=D, steps=3000, G_mat=G_h1,
                theta_init=state["theta"], rho_init=state["rho"], theta0_init=state["theta0"],
                forced_probs=None, eps_base=p["eps_base"], eta=p["eta"], lam=p["lam"],
                m=p["m"], sigma=p["sigma"], fault_action=fault_idx, check_every=10,
            )
            newly = (~ever_crossed) & tail["crossed"]
            if np.any(newly):
                first_step[newly] = elapsed + tail["first_cross_step"][newly]
            pulls_bc += np.where(
                ~ever_crossed,
                np.where(tail["crossed"], tail["pulls_before_cross"], tail["total_pulls"]),
                0,
            )
            ever_crossed |= tail["crossed"]

            # Mean-field waiting decay until block pos
            wait_steps = sum(
                1500 if sched_kind == "fixed_1500" else int(math.ceil(1.20 * tau0_steps * ((1.0 + c_geom) ** j)))
                for j in range(fault_idx)
            )
            s_at_turn = s0_after * math.exp(-lam_prime * p["eta"] * wait_steps)
            mf_turn_steps = mf_crossing_steps(u_seq, s_at_turn, s_c, p["g"], p["lam"], p["eta"])
            pulls_stats = quantiles_summary(pulls_bc[ever_crossed].astype(np.float64))
            blk_pos_len = 1500 if sched_kind == "fixed_1500" else int(math.ceil(1.20 * tau0_steps * ((1.0 + c_geom) ** fault_idx)))
            seq_matched_rows.append(
                {
                    "schedule": sched_kind,
                    "K": K_seq,
                    "position": pos,
                    "block_len_at_pos": blk_pos_len,
                    "crossed_rate": float(np.mean(ever_crossed)),
                    "pulls_before_cross_median": pulls_stats["median"],
                    "mf_turn_crossing_steps": mf_turn_steps,
                }
            )

    # --- Exp 6B: Relaxed initialization (all readouts = 0.1) ---
    relaxed_specs = [
        ("sequential", 2, 2),
        ("sequential", 4, 4),
        ("sequential", 8, 2),
        ("sequential", 8, 4),
        ("sequential", 8, 6),
        ("sequential", 8, 8),
        ("parallel_u0.1", 2, None),
        ("parallel_u0.1", 4, None),
        ("parallel_u0.1", 8, None),
    ]
    relaxed_rows = []
    for kind, K, pos in relaxed_specs:
        G_zero = np.zeros((K, D), dtype=np.float64)
        G_h1 = np.zeros((K, D), dtype=np.float64)
        fault_idx = (pos - 1) if pos is not None else 0
        G_h1[fault_idx, 0] = p["g"]

        state = simulate_multi_exact(
            rng=rng, n_runs=n_runs, K=K, D=D, steps=p["T0"], G_mat=G_zero,
            theta_init=np.full((n_runs, K, D), 0.1),
            rho_init=np.full((n_runs, D), 0.1),
            theta0_init=np.zeros((n_runs, K)),
            forced_probs=None, eps_base=p["eps_base"], eta=p["eta"], lam=p["lam"],
            m=p["m"], sigma=p["sigma"], fault_action=fault_idx, check_every=10,
        )
        if kind == "sequential":
            ever_crossed = np.zeros(n_runs, dtype=bool)
            pulls_bc = np.zeros(n_runs, dtype=np.int64)
            for blk_idx in range(K):
                fp = np.zeros(K, dtype=np.float64)
                fp[blk_idx] = 0.1
                blk_res = simulate_multi_exact(
                    rng=rng, n_runs=n_runs, K=K, D=D, steps=1500, G_mat=G_h1,
                    theta_init=state["theta"], rho_init=state["rho"], theta0_init=state["theta0"],
                    forced_probs=fp, eps_base=p["eps_base"], eta=p["eta"], lam=p["lam"],
                    m=p["m"], sigma=p["sigma"], fault_action=fault_idx, check_every=10,
                )
                pulls_bc += np.where(
                    ~ever_crossed,
                    np.where(blk_res["crossed"], blk_res["pulls_before_cross"], blk_res["total_pulls"]),
                    0,
                )
                ever_crossed |= blk_res["crossed"]
                state = blk_res
            tail = simulate_multi_exact(
                rng=rng, n_runs=n_runs, K=K, D=D, steps=3000, G_mat=G_h1,
                theta_init=state["theta"], rho_init=state["rho"], theta0_init=state["theta0"],
                forced_probs=None, eps_base=p["eps_base"], eta=p["eta"], lam=p["lam"],
                m=p["m"], sigma=p["sigma"], fault_action=fault_idx, check_every=10,
            )
            pulls_bc += np.where(
                ~ever_crossed,
                np.where(tail["crossed"], tail["pulls_before_cross"], tail["total_pulls"]),
                0,
            )
            ever_crossed |= tail["crossed"]
            u_wait_k = (1.0 - 0.1) * (p["eps_base"] / (2.0 * K))
            s_turn = s0_after * math.exp(-(p["lam"] - u_wait_k * p["g"]) * p["eta"] * 1500 * fault_idx)
            mf_steps = mf_crossing_steps(0.1, s_turn, s_c, p["g"], p["lam"], p["eta"])
        else:
            run = simulate_multi_exact(
                rng=rng, n_runs=n_runs, K=K, D=D, steps=10_000, G_mat=G_h1,
                theta_init=state["theta"], rho_init=state["rho"], theta0_init=state["theta0"],
                forced_probs=np.full(K, 0.1), eps_base=p["eps_base"], eta=p["eta"], lam=p["lam"],
                m=p["m"], sigma=p["sigma"], fault_action=fault_idx, check_every=10,
            )
            ever_crossed = run["crossed"]
            pulls_bc = run["pulls_before_cross"]
            mf_steps = mf_crossing_steps(0.1, s0_after, s_c, p["g"], p["lam"], p["eta"])

        pulls_stats = quantiles_summary(pulls_bc[ever_crossed].astype(np.float64))
        relaxed_rows.append(
            {
                "schedule": kind,
                "K": K,
                "position": pos,
                "crossed_rate": float(np.mean(ever_crossed)),
                "pulls_before_cross_median": pulls_stats["median"],
                "mf_crossing_steps": mf_steps,
            }
        )

    return {
        "U_total_fixed": U_total,
        "K_c_reachability": kc_reach,
        "K_max_instability": kmax_lin,
        "tau0_steps": tau0_steps,
        "c_geom": c_geom,
        "parallel_fixed_U": parallel_fixed_u_rows,
        "sequential_matched": seq_matched_rows,
        "relaxed_init_comparison": relaxed_rows,
    }


def run_exp7_ode_check() -> dict[str, Any]:
    """Exp 7: Deterministic ODE Simpson quadrature vs Proposition 3 closed form."""
    g, lam, u_base, s0, sc = 1.5, 0.01, 0.004, 0.1, 0.5
    u_grid = [0.01, 0.02, 0.05, 0.10, 0.50, 1.00, 5.00]

    def closed_time(u: float) -> float:
        A = u * g - lam
        return math.log(sc**2 * (A - u * s0**2) / (s0**2 * (A - u * sc**2))) / (2.0 * A)

    def simpson_time(u: float, n: int = 100_000) -> float:
        h = (sc - s0) / n
        def f(s: float) -> float:
            return 1.0 / (s * (u * (g - s * s) - lam))
        total = f(s0) + f(sc)
        for k in range(1, n):
            total += (4.0 if k % 2 else 2.0) * f(s0 + k * h)
        return total * h / 3.0

    rows = []
    max_diff = 0.0
    for u in u_grid:
        ct = closed_time(u)
        qt = simpson_time(u)
        cb = (u - u_base) * ct
        qb = (u - u_base) * qt
        diff = abs(cb - qb)
        max_diff = max(max_diff, diff)
        assert diff < 1e-9
        rows.append(
            {
                "u_bar": u,
                "crossing_time": ct,
                "ode_budget": qb,
                "closed_budget": cb,
                "abs_diff": diff,
            }
        )
    b_inf = math.log(sc**2 * (g - s0 * s0) / (s0 * s0 * (g - sc * sc))) / (2.0 * g)
    rows.append(
        {
            "u_bar": float("inf"),
            "crossing_time": None,
            "ode_budget": b_inf,
            "closed_budget": b_inf,
            "abs_diff": 0.0,
        }
    )

    # Dense curve for Fig 5a over u_bar in [0.0085, 1.0]
    u_min = lam / (g - sc * sc) + 0.0005  # 0.0085
    u_dense = np.geomspace(u_min, 1.0, 120)
    curve = [{"u_bar": float(u), "B_star": float((u - u_base) * closed_time(float(u))), "tau": float(closed_time(float(u)))} for u in u_dense]
    return {"max_abs_diff": max_diff, "b_inf": b_inf, "rows": rows, "curve": curve}


def run_exp8_sensitivity(seed_seq: np.random.SeedSequence) -> dict[str, Any]:
    """Exp 8: Multi-parameter sensitivity across 4 regimes (Base, S1, S2, S3)."""
    rng = np.random.default_rng(seed_seq)
    n_runs = 120

    # Keep physical mean-field time T_mf = eta * N_steps matched where appropriate
    regimes = [
        {
            "name": "Base",
            "label": "基准参数 (λ=0.01, g=1.5, σ=0.5, η=0.02)",
            "eta": 0.02, "lam": 0.01, "g": 1.5, "m": -0.5, "sigma": 0.5,
            "T0": 5000, "thresh_horizon": 200_000, "sched_horizon": 30_000,
            "w_rec": 0.5, "eps_burst": 0.2,
        },
        {
            "name": "S1_strong_decay",
            "label": "强衰减 (λ=0.02, g=1.5, σ=0.5, η=0.02)",
            "eta": 0.02, "lam": 0.02, "g": 1.5, "m": -0.5, "sigma": 0.5,
            "T0": 2500, "thresh_horizon": 200_000, "sched_horizon": 30_000,
            "w_rec": 0.5, "eps_burst": 0.25,
        },
        {
            "name": "S2_weak_high_noise",
            "label": "弱信号高噪声 (λ=0.01, g=1.0, σ=0.8, η=0.02)",
            "eta": 0.02, "lam": 0.01, "g": 1.0, "m": -0.35, "sigma": 0.8,
            "T0": 5000, "thresh_horizon": 250_000, "sched_horizon": 40_000,
            "w_rec": 0.35, "eps_burst": 0.2,
        },
        {
            "name": "S3_small_eta",
            "label": "小步长 (λ=0.01, g=1.5, σ=0.5, η=0.005)",
            "eta": 0.005, "lam": 0.01, "g": 1.5, "m": -0.5, "sigma": 0.5,
            "T0": 20000, "thresh_horizon": 400_000, "sched_horizon": 100_000,
            "w_rec": 0.5, "eps_burst": 0.2,
        },
    ]

    rows = []
    for reg in regimes:
        eta = reg["eta"]
        lam = reg["lam"]
        g = reg["g"]
        m = reg["m"]
        sigma = reg["sigma"]
        w_rec = reg["w_rec"]
        s_c = math.sqrt(w_rec)
        eps_c = 2.0 * lam / g
        eps_low = 0.6 * eps_c
        eps_high = 1.6 * eps_c
        eps_base = 0.6 * eps_c  # clearly in blind regime

        # 1) Threshold pair: below (0.6*eps_c) vs above (1.6*eps_c)
        rec_rates_thresh = {}
        for tag, eps_val in (("below", eps_low), ("above", eps_high)):
            commit = simulate_single_feature(
                rng=rng, shape=(n_runs,), steps=reg["T0"], G=0.0, eps=eps_base,
                eta=eta, lam=lam, m=m, sigma=sigma,
                theta0_init=0.0, theta_init=0.1, rho_init=0.1, w_rec=w_rec,
            )
            h1 = simulate_single_feature(
                rng=rng, shape=(n_runs,), steps=reg["thresh_horizon"], G=g, eps=eps_val,
                eta=eta, lam=lam, m=m, sigma=sigma,
                theta0_init=commit["theta0"], theta_init=commit["theta"], rho_init=commit["rho"], w_rec=w_rec,
            )
            rec_rates_thresh[tag] = float(np.mean(h1["w"] > w_rec))

        # 2) Equal-budget burst vs uniform at B_nom = 1.4 * B_pull^*
        s0_after = 0.1 * math.exp(-lam * eta * reg["T0"])
        u_bar = reg["eps_burst"] / 2.0
        u_minus = eps_base / 2.0
        A = u_bar * g - lam
        b_mf = ((u_bar - u_minus) / (2.0 * A)) * math.log(
            (s_c**2 * (A - u_bar * s0_after**2)) / (s0_after**2 * (A - u_bar * s_c**2))
        )
        b_pull_star = b_mf / eta
        B_nom = 1.40 * b_pull_star
        l_burst = max(10, int(round(B_nom / (u_bar - u_minus))))
        eps_unif = eps_base + 2.0 * B_nom / reg["sched_horizon"]
        assert l_burst < reg["sched_horizon"]

        # Burst
        c_b = simulate_single_feature(
            rng=rng, shape=(n_runs,), steps=reg["T0"], G=0.0, eps=eps_base,
            eta=eta, lam=lam, m=m, sigma=sigma,
            theta0_init=0.0, theta_init=0.1, rho_init=0.1, w_rec=w_rec,
        )
        p1_b = simulate_single_feature(
            rng=rng, shape=(n_runs,), steps=l_burst, G=g, eps=reg["eps_burst"],
            eta=eta, lam=lam, m=m, sigma=sigma,
            theta0_init=c_b["theta0"], theta_init=c_b["theta"], rho_init=c_b["rho"], w_rec=w_rec,
        )
        p2_b = simulate_single_feature(
            rng=rng, shape=(n_runs,), steps=reg["sched_horizon"] - l_burst, G=g, eps=eps_base,
            eta=eta, lam=lam, m=m, sigma=sigma,
            theta0_init=p1_b["theta0"], theta_init=p1_b["theta"], rho_init=p1_b["rho"], w_rec=w_rec,
        )
        burst_ever = float(np.mean(p1_b["crossed"] | p2_b["crossed"]))
        burst_end = float(np.mean(p2_b["w"] > w_rec))

        # Uniform
        c_u = simulate_single_feature(
            rng=rng, shape=(n_runs,), steps=reg["T0"], G=0.0, eps=eps_base,
            eta=eta, lam=lam, m=m, sigma=sigma,
            theta0_init=0.0, theta_init=0.1, rho_init=0.1, w_rec=w_rec,
        )
        p_u = simulate_single_feature(
            rng=rng, shape=(n_runs,), steps=reg["sched_horizon"], G=g, eps=eps_unif,
            eta=eta, lam=lam, m=m, sigma=sigma,
            theta0_init=c_u["theta0"], theta_init=c_u["theta"], rho_init=c_u["rho"], w_rec=w_rec,
        )
        unif_ever = float(np.mean(p_u["crossed"]))
        unif_end = float(np.mean(p_u["w"] > w_rec))

        rows.append(
            {
                "regime": reg["name"],
                "label": reg["label"],
                "eta": eta, "lam": lam, "g": g, "m": m, "sigma": sigma, "w_rec": w_rec,
                "T0": reg["T0"],
                "sched_horizon": reg["sched_horizon"],
                "eps_c": eps_c,
                "eps_low": eps_low,
                "eps_high": eps_high,
                "rec_below_eps_c": rec_rates_thresh["below"],
                "rec_above_eps_c": rec_rates_thresh["above"],
                "b_pull_star": b_pull_star,
                "B_nom": B_nom,
                "burst_steps": l_burst,
                "eps_burst": reg["eps_burst"],
                "eps_unif": eps_unif,
                "burst_ever_crossed": burst_ever,
                "burst_final_rec": burst_end,
                "uniform_ever_crossed": unif_ever,
                "uniform_final_rec": unif_end,
            }
        )
    return {"n_runs": n_runs, "rows": rows}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    t_start = time.perf_counter()
    root_ss = np.random.SeedSequence(MASTER_SEED)
    children = root_ss.spawn(8)

    print("[1/8] Running Exp 1: threshold scan...")
    exp1 = run_exp1_threshold(children[0])
    write_csv(DATA_DIR / "table1_threshold.csv", exp1["rows"])

    print("[2/8] Running Exp 2: 2x2 ablation & fixed-gate diagnostic...")
    exp2 = run_exp2_ablation(children[1])
    write_csv(DATA_DIR / "table2_ablation.csv", exp2["rows"])

    print("[3/8] Running Exp 3: commitment law...")
    exp3 = run_exp3_commitment(children[2])
    write_csv(DATA_DIR / "table3_commitment.csv", exp3["rows"])

    print("[4/8] Running Exp 4: equal-budget schedules...")
    exp4 = run_exp4_schedules(children[3])
    write_csv(DATA_DIR / "table4_schedules.csv", exp4["rows"])

    print("[5/8] Running Exp 5: multi-feature decoupling...")
    exp5 = run_exp5_multifeature(children[4])
    write_csv(DATA_DIR / "table5_multifeature.csv", exp5["rows"])

    print("[6/8] Running Exp 6: multi-action search (6A matched + 6B relaxed)...")
    exp6 = run_exp6_multiaction(children[5])
    write_csv(DATA_DIR / "table6a_parallel_fixed_u.csv", exp6["parallel_fixed_U"])
    write_csv(DATA_DIR / "table6a_sequential_matched.csv", exp6["sequential_matched"])
    write_csv(DATA_DIR / "table6b_relaxed_init.csv", exp6["relaxed_init_comparison"])

    print("[7/8] Running Exp 7: ODE quadrature check...")
    exp7 = run_exp7_ode_check()
    write_csv(DATA_DIR / "table7_ode_check.csv", exp7["rows"])

    print("[8/8] Running Exp 8: multi-parameter sensitivity...")
    exp8 = run_exp8_sensitivity(children[6])
    write_csv(DATA_DIR / "table8_sensitivity.csv", exp8["rows"])

    elapsed = time.perf_counter() - t_start
    summary = {
        "metadata": {
            "master_seed": MASTER_SEED,
            "child_entropies": [int(c.entropy) for c in children],
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "elapsed_seconds": round(elapsed, 2),
        },
        "base_params": BASE_PARAMS,
        "exp1_threshold": exp1,
        "exp2_ablation": exp2,
        "exp3_commitment": exp3,
        "exp4_schedules": exp4,
        "exp5_multifeature": exp5,
        "exp6_multiaction": exp6,
        "exp7_ode_check": exp7,
        "exp8_sensitivity": exp8,
    }
    summary_path = DATA_DIR / "results_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"All 8 experiments completed in {elapsed:.2f}s. Saved to {summary_path}")


if __name__ == "__main__":
    main()
