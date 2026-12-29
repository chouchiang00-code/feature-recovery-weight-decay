"""Paired continuation of Experiment 2 from identical action values at the switch."""

from __future__ import annotations

import numpy as np

from run_experiments import BASE_PARAMS, DATA_DIR, simulate_single_feature, write_csv


SEED = 20261217
PAIRS = 300
HORIZON = 300_000


def main() -> None:
    p = BASE_PARAMS
    pre_seed, post_seed = np.random.SeedSequence(SEED).spawn(2)
    settings = dict(
        shape=(PAIRS,),
        eps=p["eps_base"],
        eta=p["eta"],
        lam=p["lam"],
        m=p["m"],
        sigma=p["sigma"],
        w_rec=p["w_rec"],
        check_every=p["check_every"],
    )
    state = simulate_single_feature(
        rng=np.random.default_rng(pre_seed),
        steps=p["T0"],
        G=0.0,
        theta0_init=p["init_theta0"],
        theta_init=p["init_theta"],
        rho_init=p["init_rho"],
        **settings,
    )

    def continue_run(fixed: bool) -> dict:
        # Restart the same exogenous stream for each arm of every pair. Policies
        # can still choose different actions after their first unequal update.
        return simulate_single_feature(
            rng=np.random.default_rng(post_seed),
            steps=HORIZON,
            G=p["g"],
            theta0_init=state["theta0"],
            theta_init=state["w"] if fixed else state["theta"],
            rho_init=1.0 if fixed else state["rho"],
            fixed_gate=fixed,
            **settings,
        )

    learned = continue_run(fixed=False)
    fixed = continue_run(fixed=True)
    rows = []
    for i in range(PAIRS):
        row = {
            "pair": i + 1,
            "bias_at_switch": state["theta0"][i],
            "weight_at_switch": state["w"][i],
            "learned_theta_at_switch": state["theta"][i],
            "learned_rho_at_switch": state["rho"][i],
        }
        for gate, result in (("learned", learned), ("fixed", fixed)):
            row[f"{gate}_final_w"] = result["w"][i]
            row[f"{gate}_first_check_above"] = int(result["first_cross_step"][i])
            row[f"{gate}_final_recovery"] = int(result["w"][i] > p["w_rec"])
        rows.append(row)
    write_csv(DATA_DIR / "paired_gate_control.csv", rows)
    for name, outcome in (("learned", learned), ("fixed", fixed)):
        print(name, "ever", int(outcome["crossed"].sum()), "final",
              int((outcome["w"] > p["w_rec"]).sum()), "median", np.median(outcome["w"]))


if __name__ == "__main__":
    main()
