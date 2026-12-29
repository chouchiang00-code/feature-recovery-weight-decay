"""Experiments 12 and 13. Run python -B paper_v1/code/run_policy_transfer.py.

All rewards and transitions are simulated. For the digits environment the
features and labels come from sklearn.datasets.load_digits; no test outcome
enters the updates. Training uses the exact hand-coded tanh gradient.
"""
from __future__ import annotations
from closed_loop_common import (DIR, np, csv_out, log_protocol, binary_summary,
                                numeric_summary, paired, step_rate)
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import argparse
import hashlib
import time

SEED = 202612171213
ET, BASE, M, G, SIG = .02, .00625, -.65, 1.5, .5
ARMS = ("baseline", "early", "late", "uniform", "no_decay")
ENVS = ("bit", "majority", "parity", "digits", "branch")
SD0 = .075
CHECK = 250
COST = .35


class Net:
    """Independent scalar-output networks b+v^T tanh(Wx), without hidden bias."""
    def __init__(self, rng, n, k, d, bias):
        self.W = rng.normal(0, SD0, (n, k, d))
        self.v = rng.normal(0, SD0, (n, k))
        self.b = np.full(n, bias, float)

    def forward(self, x):
        h = np.einsum("nkd,nd->nk", self.W, x)
        np.tanh(h, out=h)
        return self.b + np.einsum("nk,nk->n", self.v, h), h

    def eval_set(self, x):
        """Scores of every run on the same finite set, not an SGD operation."""
        n, k = self.v.shape
        h = self.W.reshape(n*k, -1) @ x.T
        np.tanh(h, out=h)
        return self.b[:, None] + np.einsum("nk,nkj->nj", self.v, h.reshape(n, k, -1))

    def update(self, x, h, residual, pull, eta, lam):
        # All gradients are evaluated at the old parameters. Decay is global.
        take = np.flatnonzero(pull)
        if take.size:
            a = eta * residual[take]
            hp = h[take]
            gv = a[:, None] * hp
            hidden = a[:, None] * self.v[take] * (1.0 - hp * hp)
            gw = hidden[:, :, None] * x[take, None, :]
        self.W *= 1-eta*lam
        self.v *= 1-eta*lam
        if take.size:
            self.b[take] += a
            self.W[take] += gw
            self.v[take] += gv

    def check(self):
        for z in (self.W, self.v, self.b):
            if not np.all(np.isfinite(z)):
                raise ArithmeticError("non-finite network state")


def feature_sets(env):
    if env == "branch":
        return None, None, None, {"transition": [.1, .9], "entry_cost": COST}
    if env == "digits":
        from sklearn.datasets import load_digits
        import sklearn
        raw, labels = load_digits(return_X_y=True)
        cut = int(.70 * len(labels))
        train = [raw[:cut][labels[:cut] == i] for i in (0, 1)]
        test = [raw[cut:][labels[cut:] == i] for i in (0, 1)]
        center = .5 * sum(x.mean(axis=0) for x in train)
        scale = np.sqrt(.5 * sum(np.square(x-center).sum(axis=1).mean() for x in train) / 3)
        train, test = [[(x-center)/scale for x in part] for part in (train, test)]
        meta = {"sklearn": sklearn.__version__, "training_class_counts": list(map(len, train)),
                "test_class_counts": list(map(len, test)), "train_split_index": cut,
                "scale": float(scale), "data_sha256": hashlib.sha256(
                    raw.astype("<f8").tobytes() + labels.astype("<i8").tobytes()).hexdigest()}
    else:
        x = np.asarray(list(product([-1., 1.], repeat=3)))
        y = {"bit": x[:, 0], "majority": np.sign(x.sum(axis=1)),
             "parity": x.prod(axis=1)}[env]
        train = test = [x[y == sign] for sign in (-1, 1)]
        meta = {"training_class_counts": list(map(len, train))}
    # Draw the class first. Features are sampled uniformly within each class.
    x_train = np.vstack(train)
    x_eval = np.vstack(test)
    target = np.r_[np.full(len(test[0]), M-G), np.full(len(test[1]), M+G)]
    weights = np.r_[np.full(len(test[0]), .5/len(test[0])),
                    np.full(len(test[1]), .5/len(test[1]))]
    gamma = float(G/2 * np.linalg.norm(train[1].mean(axis=0) - train[0].mean(axis=0)))
    meta.update(gamma=gamma, origin_rate_base=BASE*gamma-.01, origin_rate_cap=.1*gamma-.01)
    return x_train, x_eval, target * weights, meta


def evaluate(nets, test, eval_rewards):
    if len(nets) == 1:
        q = nets[0].eval_set(test)
        actions = q > 0
        good = eval_rewards > 0
        values = actions @ eval_rewards
        acc = (actions == good).mean(axis=1)
        contrast = .5*(q[:, good].mean(axis=1)-q[:, ~good].mean(axis=1))
        return values, acc, contrast
    xs = np.array([[-1.], [1.]])
    q1, q2 = (z.eval_set(xs) for z in nets)
    g1, g2 = (q1 > 0), (q2 > 0)
    plus = np.array([.1, .9])
    continuation = (-COST + (1-plus)*g2[:, 0:1]*(M-G) + plus*g2[:, 1:2]*(M+G))
    value = .5*(g1*continuation).sum(axis=1)
    correct = np.array([False, True])
    acc = .5*((g1 == correct).mean(axis=1)+(g2 == correct).mean(axis=1))
    contrast = .5*(q1[:, 1]-q1[:, 0])
    return value, acc, contrast


def train_block(nets, rng, train, n_neg, steps, arm, commit, config, callback=None):
    n = config["n"]
    branch = len(nets) == 2
    decay = config["lambda"] if commit or arm != "no_decay" else 0.
    pulls = np.zeros(n, int)
    pulls2 = np.zeros(n, int)
    cost_if_visited = np.zeros(n, float)
    sampler_cost = 0.
    cum_return = np.zeros(n)
    # The stream layout and array sizes do not depend on which actions are taken.
    for start in range(0, steps, 128):
        size = min(128, steps-start)
        xcoin = rng.random((size, n)) < .5
        indices = rng.random((size, n))
        uniforms = rng.random((size, n))
        second = rng.random((size, n)) if branch else None
        rewards = rng.standard_normal((size, n))*SIG
        for i in range(size):
            t = start+i
            u = BASE if commit else step_rate(arm, t, config["duration"], config["window"],
                                               BASE, config["cap"])
            sampler_cost += (u-BASE)*(2 if branch else 1)
            signal = G if not commit else 0.
            xclass = xcoin[i]
            if not branch:
                row = (np.where(xclass, indices[i]*(len(train)-n_neg)+n_neg,
                                indices[i]*n_neg)).astype(np.int64)
                x = train[row]
                q, h = nets[0].forward(x)
                take = uniforms[i] < np.where(q > 0., 1-u, u)
                mu = M + signal * (2.*xclass-1)
                nets[0].update(x, h, mu+rewards[i]-q, take, ET, decay)
                pulls += take
                cum_return += mu*take
                cost_if_visited += u-BASE
            else:
                x = (2.*xclass-1)[:, None]
                # Hidden on an unvisited branch. Potential transitions are paired.
                y = (2.*(indices[i] < np.where(xclass, .9, .1))-1)[:, None]
                q1, h1 = nets[0].forward(x)
                q2, h2 = nets[1].forward(y)
                enter = uniforms[i] < np.where(q1 > 0., 1-u, u)
                finish = enter & (second[i] < np.where(q2 > 0., 1-u, u))
                mu = M + signal*y[:, 0]
                reward2 = mu + rewards[i]
                reward1 = -COST + finish*reward2
                nets[0].update(x, h1, reward1-q1, enter, ET, decay)
                nets[1].update(y, h2, reward2-q2, finish, ET, decay)
                pulls += enter
                pulls2 += finish
                cum_return += -COST*enter+mu*finish
                cost_if_visited += (u-BASE)*(1.+enter)
            if callback and t+1 >= config["window"] and (t+1-config["window"]) % CHECK == 0:
                callback(t+1)
    for z in nets:
        z.check()
    return pulls, pulls2, cum_return, cost_if_visited, sampler_cost


def run_arm(args):
    env, arm, seed, smoke = args
    rng0, rng_commit, rng_new = map(np.random.default_rng, seed.spawn(3))
    train, test, eval_rewards, meta = feature_sets(env)
    branch = env == "branch"
    n = 128 if env in ("digits", "branch") else 192
    cap, duration, window, commit, lam, width = ((.25, 8000, 32000, 2500, .009, 8) if branch
                                                 else (.10, 3000, 12000, 5000, .01, 16))
    tail = 5000
    if smoke:
        n, duration, window, commit, tail = 8, 50, 200, 100, 250
    n_neg = 0 if branch else meta["training_class_counts"][0]
    config = {"n": n, "cap": cap, "duration": duration, "window": window, "commit": commit,
              "tail": tail, "lambda": lam, "width": width}
    oracle = .5*(.9*(M+G)-COST if branch else M+G)
    nets = ([Net(rng0, n, width, 1, -COST), Net(rng0, n, width, 1, M)] if branch
            else [Net(rng0, n, width, train.shape[1], M)])
    train_block(nets, rng_commit, train, n_neg, commit, arm, True, config)
    initial = hashlib.sha256(b"".join(a.tobytes() for z in nets for a in (z.W, z.v, z.b))).hexdigest()
    meta.update(**config, oracle=oracle, state_sha256=initial)
    scores = []
    def checkpoint(t):
        val, accuracy, amplitude = evaluate(nets, test, eval_rewards)
        scores.append((t, val/oracle, accuracy, amplitude))
    checkpoint(0)
    p1, p2, cum, actual, cost = train_block(nets, rng_new, train, n_neg, window+tail,
                                             arm, False, config, checkpoint)
    assert len(scores) == 2 + tail//CHECK
    values, accs, amps = (np.array([a[j] for a in scores]) for j in (1, 2, 3))
    assert np.isfinite(values).all() and values.max() <= 1+1e-10
    ok = (values >= .9 - 1e-12)
    persistent = ok[1:].all(axis=0)
    head = {"env": env, "arm": arm, "n": n}
    summary = {**head, "scheduled_cost": round(cost, 8), **numeric_summary(actual, "cost_visited"),
               **binary_summary(ok[0], "initial"), **binary_summary(ok[1], "withdraw"),
               **binary_summary(persistent, "hold"), **binary_summary(ok[-1], "final"),
               **numeric_summary(values[-1], "value"), **numeric_summary(accs[-1], "accuracy"),
               **numeric_summary(amps[-1], "amplitude"), **numeric_summary(p1, "risky"),
               **numeric_summary(p2, "second_risky"), **numeric_summary(cum, "cum_reward")}
    runs = [{**head, "pair": i+1, "withdraw": int(ok[1, i]), "hold": int(persistent[i]),
             "final": int(ok[-1, i]), "value_start": values[0, i],
             "value_withdraw": values[1, i], "value_final": values[-1, i],
             "accuracy_final": accs[-1, i], "amplitude_start": amps[0, i],
             "amplitude_final": amps[-1, i], "risky": p1[i], "second_risky": p2[i],
             "cum_reward": cum[i], "cost_visited": actual[i],
             "success_bits": "".join("1" if b else "0" for b in ok[1:, i])}
            for i in range(n)]
    traces = [{**head, "step": row[0], **binary_summary(ok[j], "good"),
               **numeric_summary(values[j], "value"), **numeric_summary(amps[j], "amplitude")}
              for j, row in enumerate(scores)]
    print(env, arm, f"held {persistent.sum()}/{n}, final value {values[-1].mean():.3f}", flush=True)
    return meta, summary, runs, traces


def checks():
    # Independent central differences check every parameter of one hidden layer.
    rng = np.random.default_rng(1234)
    model = Net(rng, 3, 4, 3, M)
    x = rng.normal(size=(3,3))
    take = np.array([True, False, True])
    target = np.array([.1, .7, -.8])
    params = [model.b, model.v, model.W]
    snap = [v.copy() for v in params]
    def loss():
        q, _ = model.forward(x)
        return .5*((target[take]-q[take])**2).sum()+.005*((model.W**2).sum()+(model.v**2).sum())
    derivs = []
    for a in params:
        grad = np.zeros_like(a)
        for idx in np.ndindex(*a.shape):
            val = a[idx]
            a[idx] = val + 1e-6
            plus = loss()
            a[idx] = val - 1e-6
            minus = loss()
            a[idx] = val
            grad[idx] = (plus-minus) / 2e-6
        derivs.append(grad)
    q, h = model.forward(x)
    model.update(x, h, target-q, take, ET, .01)
    for old, new, grad in zip(snap, params, derivs):
        np.testing.assert_allclose((old-new)/ET, grad, atol=2e-9, rtol=2e-7)
    # An explicit parity solution embedded in the width-16 class.
    x = np.asarray(list(product([-1., 1.], repeat=3)))
    weights = x.prod(axis=1)/(2*np.tanh(3.)-6*np.tanh(1.))
    parity = np.tanh(x@x.T) @ weights
    np.testing.assert_allclose(parity, x.prod(axis=1), atol=1e-12)
    np.testing.assert_allclose((x.sum(axis=1)-parity)/2, np.sign(x.sum(axis=1)), atol=1e-12)
    print("Gradient and representability checks passed.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Small run, no files written")
    args = parser.parse_args()
    start = time.monotonic()
    checks()
    jobs = [(env, arm, np.random.SeedSequence(SEED, spawn_key=(i,)), args.smoke)
            for i, env in enumerate(ENVS) for arm in ARMS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_arm, jobs))
    paired_rows, protocols = [], {}
    for i, env in enumerate(ENVS):
        group = results[i*len(ARMS):(i+1)*len(ARMS)]
        protocols[env] = group[0][0]
        assert all(r[0]==protocols[env] for r in group)
        states = {arm: result[2] for arm, result in zip(ARMS, group)}
        for a, b in (("early","baseline"), ("early","uniform"), ("late","early"),
                     ("no_decay","baseline"), ("late","uniform")):
            row = {"env":env, "a":a, "b":b, "n":len(states[a])}
            for field in ("hold","withdraw","final","value_final"):
                row.update(paired([r[field] for r in states[a]],[r[field] for r in states[b]], field))
            paired_rows.append(row)
        costs = [g[1]["scheduled_cost"] for g in group[1:4]]
        assert max(costs)-min(costs)<1e-6
    if not args.smoke:
        csv_out("neural_summary.csv", [r[1] for r in results])
        csv_out("neural_runs.csv", (row for r in results for row in r[2]))
        csv_out("neural_checkpoints.csv", (row for r in results for row in r[3]))
        csv_out("neural_paired.csv", paired_rows)
        log_protocol("neural_protocol.json", seed=SEED, environments=protocols, eta=ET,
                     u_base=BASE, m=M, g=G, sigma=SIG, initial_sd=SD0, check_every=CHECK,
                     primary="greedy expected return >= 0.9 of optimum at every common check",
                     exposure="window closes for all arms at the start of follow-up",
                     learned_params="all weights and output bias; weight decay excludes bias")
    print(f"Finished in {time.monotonic()-start:.1f} seconds.")


if __name__=="__main__":
    main()
