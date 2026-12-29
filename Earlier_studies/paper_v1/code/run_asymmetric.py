"""Experiment 18. Distinct tanh units at matched initial predictions.

The names 'cap_cost' and 'sd_time' refer to the computed maximum-rate path.
At a given nonzero dispersion this is a prediction check, not an optimality test.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from math import ceil, floor, sqrt

from closed_loop_common import np, binary_summary, csv_out, log_protocol, paired
from closed_loop_theory import CASES
from run_tanh_control import trajectory
from scipy.integrate import solve_ivp
from scipy.special import ndtri

P = CASES[0]
W, D, N = 16, 33, 512
SEED, LEVEL = 2026121718, .90
PROFILES, STEPS = (.05, 1., 4.), (.01, .001)
DELTA = P.cap-P.base
ARMS = ("full", "equal_proxy", "uniform")


def initial(rho):
    a = np.exp(rho*np.linspace(-1., 1., W))
    a *= .08/np.linalg.norm(a)
    h = np.tanh(a)
    v = P.w0*h/(h@h)
    return np.r_[P.b0, v, a]


def parts(y):
    a, v = y[1+W:], y[1:1+W]
    h = np.tanh(a)
    s = 1.-h*h
    return v@h, np.r_[h, v*s], v, h, s


def mean(y, u, active=False):
    w, grad, *_ = parts(y)
    b, e = P.m-y[0], P.g-w
    d, avg = (.5-u, .5) if active else (0., u)
    return np.r_[avg*b+d*e, (d*b+avg*e)*grad-P.lam*y[1:]]


def matrices(y):
    w, g, v, h, s = parts(y)
    gap, bias, u = P.g-w, P.m-y[0], P.cap
    # w = sum_i v_i tanh(a_i). The innovations share one reward in each round.
    cross = np.diag(s)
    hess = np.block([[np.zeros((W, W)), cross], [cross, -2.*np.diag(v*h*s)]])
    J = np.zeros((D, D))
    J[0, 0] = -u
    J[1:, 1:] = u*(gap*hess-np.outer(g, g))-P.lam*np.eye(D-1)
    A = np.zeros((D, 2))
    A[0, 0], A[1:, 1] = 1., g
    var = gap**2+bias**2+P.sigma**2
    V = u*np.array([[var, 2*bias*gap], [2*bias*gap, var]])
    V -= u*u*np.outer([bias, gap], [bias, gap])
    return J, A@V@A.T


def derivatives_check(y):
    # Compute moments by conditioning on a safe action or four pull outcomes.
    # A symmetric two-point noise law exactly reproduces the first two moments.
    v, a = np.split(y[1:], 2)
    decay = np.r_[0., -P.lam*y[1:]]
    outcomes, weights = [decay], [1.-P.cap]
    for x in [-1., 1.]:
        h = np.tanh(a*x)
        for eps in [-P.sigma, P.sigma]:
            error = P.m+P.g*x+eps-y[0]-v@h
            outcomes.append(decay+error*np.r_[1., h, v*x*(1.-h*h)])
            weights.append(P.cap/4)
    J, V = matrices(y)
    direct = np.array(weights)@np.array(outcomes)
    centered = np.array(outcomes)-direct
    np.testing.assert_allclose(direct, mean(y, P.cap), atol=1e-12, rtol=0)
    np.testing.assert_allclose(centered.T@np.diag(weights)@centered, V,
                               atol=1e-12, rtol=0)
    num = np.column_stack([(mean(y+e, P.cap)-mean(y-e, P.cap))/2e-6
                           for e in 1e-6*np.eye(D)])
    return float(np.max(np.abs(J-num)))


def cap_path(rho):
    y0 = initial(rho)
    w0, _, v, h, _ = parts(y0)
    shares = v*h/w0
    np.testing.assert_allclose(w0, P.w0, atol=1e-13, rtol=0)

    def rhs(t, y):
        x = y[:D]
        cov = y[D:].reshape(D, D)
        J, V = matrices(x)
        return np.r_[mean(x, P.cap), (J@cov+cov@J.T+V).ravel()]

    def contact(t, y):
        return y[0]+parts(y[:D])[0]

    contact.terminal = True
    contact.direction = 1
    sol = solve_ivp(rhs, (0., 100.), np.r_[y0, np.zeros(D*D)], events=contact,
                    method="DOP853", rtol=2e-11, atol=1e-13, max_step=.25, dense_output=True)
    assert sol.success and sol.status == 1
    ts = float(sol.t_events[0][0])
    x = sol.y[:D, -1]
    n = np.r_[1., parts(x)[1]]
    speed = n@mean(x, P.cap)
    sd = sqrt(n@sol.y[D:, -1].reshape(D, D)@n)/speed
    obs = [speed, n@mean(x, P.cap, True), n@mean(x, P.base, True)]
    assert min(obs) > 0
    err = max(derivatives_check(sol.sol(t)[:D]) for t in (0., ts/2, ts))
    assert err < 1e-8
    # Numerically inspect the informative baseline continuation from the boundary.
    post = solve_ivp(lambda t, y: mean(y, P.base, True), (0., 1500.), x,
                     method="DOP853", rtol=2e-11, atol=1e-13, max_step=.50)
    assert post.success
    margin = np.sum(post.y[1:W+1]*np.tanh(post.y[1+W:]), axis=0)-np.abs(post.y[0])
    return dict(rho=rho, width=W, initial_w=w0, largest_share=np.max(shares),
                t_star=ts, cap_cost=ts*DELTA, sd_time=sd, contact_w=-x[0],
                speed=speed, active_cap=obs[1], active_base=obs[2],
                jacobian_error=err, min_margin_after_contact=np.min(margin[1:]),
                margin_at_1500=margin[-1])


def run(job):
    idx, cert, proxy, eta = job
    rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(idx,)))
    rho, ts = cert["rho"], cert["t_star"]
    def length(c):
        return floor((c["t_star"]+sqrt(eta)*c["sd_time"]*ndtri(LEVEL))/eta)
    a, b = length(cert), length(proxy)
    window, follow = ceil(1.5*ts/eta), ceil(5./eta)
    assert 0 < min(a, b) <= max(a, b) < window
    start = initial(rho)
    bias = np.full((3, N), P.b0)
    v = np.broadcast_to(start[1:1+W], (3, N, W)).copy()
    z = np.broadcast_to(start[1+W:], (3, N, W)).copy()
    h = np.tanh(z)
    w = np.sum(v*h, axis=2)
    first = np.full((3, N), -1)
    worst = np.full((3, N), np.inf)
    rate = np.array([P.cap, P.cap, P.base+DELTA*a/window])[:, None]
    for block in range(0, window+follow, 128):
        shape = min(128, window+follow-block), N
        contexts = np.where(rng.random(shape) < .5, -1., 1.)
        coins = rng.random(shape)
        noise = P.sigma*rng.standard_normal(shape)
        for j, x in enumerate(contexts):
            i = block+j
            if i == a:
                rate[0] = P.base
            if i == b:
                rate[1] = P.base
            if i == window:
                rate[2] = P.base
            pull = coins[j] < np.where(bias+w*x > 0., 1.-rate, rate)
            step = eta*pull*(P.m-bias+(P.g-w)*x+noise[j])
            bias += step
            grad = (step*x)[..., None]
            z = (1.-eta*P.lam)*z+grad*v*(1.-h*h)
            v = (1.-eta*P.lam)*v+grad*h
            np.tanh(z, out=h)
            w = np.einsum("ijk,ijk->ij", v, h)
            margin = w-np.abs(bias)
            first[(first < 0) & (margin > 0.)] = i+1
            if i+1 >= window:
                np.minimum(worst, margin, out=worst)
    assert np.isfinite(worst).all() and np.isfinite(margin).all()
    hold = worst > 0.
    final = margin > 0.
    entered = (first > 0) & (first <= window)
    meta = dict(rho=rho, eta=eta, n=N, window=window, follow=follow)
    records, result, compare = [], [], []
    for i, arm in enumerate(ARMS):
        steps = b if i == 1 else a
        head = dict(**meta, arm=arm, charged_steps=steps, B=eta*steps*DELTA)
        result.append(dict(**head, **binary_summary(entered[i], "by_window"),
                           **binary_summary(hold[i], "hold"), **binary_summary(final[i], "final")))
        records.extend(dict(**head, pair=k+1, first_correct=first[i,k],
                            min_margin=worst[i,k], hold=int(hold[i,k]),
                            final_margin=margin[i,k], final=int(final[i,k])) for k in range(N))
        if i:
            compare.append(dict(**meta, a=ARMS[0], b=arm,
                **paired(hold[0], hold[i], "delta_hold"),
                **paired(entered[0], entered[i], "delta_by_window")))
    return records, result, compare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    caps = [cap_path(rho) for rho in (0., *PROFILES)]
    equal = trajectory(W)
    for name in ("t_star", "sd_time", "contact_w", "speed"):
        np.testing.assert_allclose(equal[name], caps[0][name], atol=1e-8, rtol=0.)
    csv_out("asymmetric_cap.csv", caps)
    jobs = [(i*len(STEPS)+j, row, caps[0], eta)
            for i, row in enumerate(caps[1:]) for j, eta in enumerate(STEPS)]
    log_protocol("asymmetric_protocol.json", seed=SEED, width=W, n=N, p=LEVEL, params=vars(P),
                 profiles=PROFILES, steps=STEPS, arms=ARMS, initial="0.08 * unit(exp(rho*d))",
                 control="same slope 0.0064, output aligned with initial hidden response",
                 T="ceil(1.5*t_star/eta)", follow="ceil(5/eta)", cost="eta*charged_steps*Delta")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        batch = list(pool.map(run, jobs))
    csv_out("asymmetric_runs.csv", (s for rec, _, _ in batch for s in rec))
    csv_out("asymmetric_summary.csv", (s for _, res, _ in batch for s in res))
    csv_out("asymmetric_paired.csv", (s for _, _, comp in batch for s in comp))
    for _, result, _ in batch:
        print(result[0]["rho"], result[0]["eta"], "hold", *(r["hold_n"] for r in result))


if __name__ == "__main__":
    main()
