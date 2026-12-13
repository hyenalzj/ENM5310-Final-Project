"""Inverse Burgers PINN. Work from the project directory. No network access needed."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

jax.config.update("jax_enable_x64", True)

OUT = Path("results")
LO, HI = np.log([1.0e-3, 5.0e-2])
M, S = np.log(1.0e-2), 1.5
WIDTH = 64
N_R = 2048
ADAM_STEPS = 800
ADAM_BATCH = 256
LB_STEPS = 1000
PILOT_WEIGHTS = (100.0, 1000.0, 10000.0)


# Scrambled Sobol points for uniform integration over the space-time domain.
def points(seed, n=N_R):
    """Use a power-of-two sequence size, with a reproducible independent scramble."""
    if n < 1 or n & (n - 1):
        raise ValueError("The Sobol sequence size must be a power of two.")
    a = qmc.Sobol(d=2, scramble=True, seed=int(seed)).random_base2(int(np.log2(n)))
    return jnp.asarray(a[:, 0]), jnp.asarray(2 * a[:, 1] - 1)


def init(seed):
    """Glorot-uniform network weights. The final scalar is log viscosity."""
    rng = np.random.default_rng(seed)
    dims = [3, WIDTH, WIDTH, WIDTH, 1]
    layers = []
    for p, h in zip(dims[:-1], dims[1:]):
        s = np.sqrt(6.0 / (p + h))
        layers.append((jnp.array(rng.uniform(-s, s, (p, h))), jnp.zeros(h)))
    return layers, jnp.array(M)


_, unpack = ravel_pytree(init(0))


def state(net, t, x):
    # A fixed coordinate feature expands the region near x=0 in input space.
    z = jnp.stack([2 * t - 1, x, jnp.arcsinh(20 * x) / jnp.arcsinh(20.0)])
    for w, b in net[:-1]:
        z = jnp.tanh(z @ w + b)
    w, b = net[-1]
    return -jnp.sin(jnp.pi * x) + t * (1 - x * x) * (z @ w + b)[0]


def residual(net, q, t, x):
    """Differentiate with respect to the two physical inputs, including the feature map."""
    u, (ut, ux) = jax.value_and_grad(state, argnums=(1, 2))(net, t, x)
    uxx = jax.grad(jax.grad(state, argnums=2), argnums=2)(net, t, x)
    return ut + u * ux - jnp.exp(q) * uxx


predict = jax.jit(jax.vmap(state, (None, 0, 0)))
resids = jax.jit(jax.vmap(residual, (None, None, 0, 0)))


def objective(flat, obs, coll, weight, prior):
    """Sum the Gaussian data cost, optional log prior and mean squared PDE penalty."""
    net, q = unpack(flat)
    t, x, y, sigma = obs
    e = predict(net, t, x) - y
    r = resids(net, q, *coll)
    return (
        0.5 * jnp.sum((e / sigma) ** 2)
        + 0.5 * prior * ((q - M) / S) ** 2
        + weight * jnp.mean(r**2)
    )


val_grad = jax.jit(jax.value_and_grad(objective))


@jax.jit
def adam_step(params, m, v, step, obs, coll, weight, prior):
    value, g = val_grad(params, obs, coll, weight, prior)
    m = 0.9 * m + 0.1 * g
    v = 0.999 * v + 0.001 * g * g
    delta = 1.0e-3 * (m / (1 - 0.9**step)) / (jnp.sqrt(v / (1 - 0.999**step)) + 1.0e-8)
    p = params - delta
    return p.at[-1].set(jnp.clip(p[-1], LO, HI)), m, v, value


def train(obs, seed, weight, prior, maxiter=LB_STEPS):
    """Use minibatch Adam, then a deterministic full-batch bounded optimization."""
    flat = ravel_pytree(init(seed))[0]
    coll = points(1000 + seed)
    rng = np.random.default_rng(2000 + seed)
    m = v = jnp.zeros_like(flat)
    # Compile before timing. Both warm-up outputs are discarded.
    dummy = tuple(a[:ADAM_BATCH] for a in coll)
    adam_step(flat, m, v, 1, obs, dummy, weight, prior)[0].block_until_ready()
    val_grad(flat, obs, coll, weight, prior)[0].block_until_ready()
    t0 = perf_counter()
    trace = []
    coll_np = tuple(np.asarray(a) for a in coll)
    for k in range(1, ADAM_STEPS + 1):
        idx = rng.choice(N_R, size=ADAM_BATCH, replace=False)
        batch = tuple(jnp.asarray(a[idx]) for a in coll_np)
        flat, m, v, val = adam_step(flat, m, v, k, obs, batch, weight, prior)
        if k % 100 == 0:
            f = float(val_grad(flat, obs, coll, weight, prior)[0])
            trace.append(["Adam", k, f, float(jnp.exp(flat[-1]))])
    it = 0

    def fg(z):
        f, grad = val_grad(z, obs, coll, weight, prior)
        return float(f), np.asarray(grad, dtype=float)

    def log_step(intermediate_result):
        nonlocal it
        it += 1
        if it % 100 == 0:
            trace.append(
                ["LBFGSB", it, intermediate_result.fun, np.exp(intermediate_result.x[-1])]
            )

    # All weights are unconstrained. The final entry of the flat vector is q.
    bounds = [(None, None)] * (len(flat) - 1) + [(LO, HI)]
    ans = minimize(
        fg,
        np.asarray(flat),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        callback=log_step,
        options=dict(maxiter=maxiter, maxcor=20, ftol=1.0e-13, gtol=1.0e-7, maxls=40),
    )
    elapsed = perf_counter() - t0
    if it % 100:
        trace.append(["LBFGSB", it, ans.fun, np.exp(ans.x[-1])])
    net, q = unpack(jnp.array(ans.x))
    row = dict(
        seconds=elapsed,
        iterations=ans.nit,
        evaluations=ans.nfev,
        status=ans.message,
        objective=ans.fun,
        nu=np.exp(float(q)),
    )
    return net, q, row, trace, ans.x


def pilot_one(data, weight):
    obs = tuple(jnp.asarray(data[k]) for k in ("pt", "px", "py")) + (0.03,)
    net, q, row, _, _ = train(obs, 97, weight, 1.0)
    e = np.asarray(predict(net, data["vt"], data["vx"])) - data["vy"]
    rr = np.asarray(resids(net, q, *points(8171, 4096)))
    val_rmse = float(np.sqrt(np.mean(e**2)))
    rms_r = float(np.sqrt(np.mean(rr**2)))
    # Scale validation error by noise, and residual by a unit advection scale.
    return dict(
        weight=weight, val_rmse=val_rmse, rms_r=rms_r, score=val_rmse / 0.03 + rms_r, **row
    )


def fit_case(data, case, mode, selected):
    """Keep the noisy fit separate from clean-grid and off-collocation scoring."""
    n = int(data["N"][case])
    seed = int(data["seed"][case])
    sigma = float(data["sigma"][case])
    obs = tuple(jnp.asarray(data[k][case, :n]) for k in ("t", "x", "y")) + (sigma,)
    prior = float(mode != "no_prior")
    weight = selected * {"weak": 0.1, "strong": 10.0, "main": 1.0, "no_prior": 1.0}[mode]
    net, q, row, trace, flat = train(obs, seed, weight, prior)
    tg, xg = np.meshgrid(data["tg"], data["xg"], indexing="ij")
    u = np.asarray(predict(net, tg.ravel(), xg.ravel())).reshape(tg.shape)
    truth = data["U"]
    e = u - truth
    # A common independent 8192-point set permits direct comparisons between fits.
    r_test = np.asarray(resids(net, q, *points(9187, 8192)))
    r_fit = np.asarray(resids(net, q, *points(1000 + seed)))
    fit = np.asarray(predict(net, *obs[:2])) - np.asarray(obs[2])
    row.update(
        nu_err=abs(row["nu"] / (0.01 / np.pi) - 1.0),
        rel_l2=np.linalg.norm(e) / np.linalg.norm(truth),
        rmse=np.sqrt(np.mean(e**2)),
        fit_rmse=np.sqrt(np.mean(fit**2)),
        residual=np.sqrt(np.mean(r_test**2)),
        train_rms_r=np.sqrt(np.mean(r_fit**2)),
    )
    row = dict(case=case, N=n, sigma=sigma, seed=seed, mode=mode, weight=weight, **row)
    run_dir = OUT / "fits"
    run_dir.mkdir(exist_ok=True)
    name = run_dir / f"{mode}_{case:02}"
    save_csv(name.with_suffix(".csv"), [row])
    np.savez_compressed(name.with_suffix(".npz"), U=u, params=flat)
    with name.with_suffix(".trace").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("optimizer", "step", "loss", "nu"))
        w.writerows(trace)
    return row


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def combine():
    rows = []
    for mode in ("main", "no_prior", "weak", "strong"):
        for i in range(12):
            p = OUT / "fits" / f"{mode}_{i:02}.csv"
            with p.open() as f:
                rows.append(next(csv.DictReader(f)))
    save_csv(OUT / "pinn.csv", rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "task", choices=["pilot", "select", "fit", "combine", "all"], nargs="?", default="all"
    )
    parser.add_argument("--index", type=int, default=None, help="Optional pilot weight index")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with np.load(OUT / "data.npz") as data:
        if args.task in ("pilot", "all"):
            for j, w in enumerate(PILOT_WEIGHTS):
                if args.index is not None and args.index != j:
                    continue
                row = pilot_one(data, w)
                save_csv(OUT / f"pilot_{j}.csv", [row])
                print(row, flush=True)
        if args.task in ("select", "all"):
            rows = []
            for j in range(len(PILOT_WEIGHTS)):
                with (OUT / f"pilot_{j}.csv").open() as f:
                    rows.append(next(csv.DictReader(f)))
            save_csv(OUT / "pilot.csv", rows)
            selected = float(min(rows, key=lambda r: float(r["score"]))["weight"])
            (OUT / "selected.json").write_text(json.dumps({"weight": selected}) + "\n")
            print("Selected residual weight", selected)
        if args.task in ("fit", "all"):
            selected = json.loads((OUT / "selected.json").read_text())["weight"]
            tasks = [(c, m) for m in ("main", "no_prior", "weak", "strong") for c in range(12)]
            for c, m in tasks[args.worker :: args.workers]:
                row = fit_case(data, c, m, selected)
                print(c, m, row["nu"], row["rel_l2"], row["seconds"], row["status"], flush=True)
        if args.task in ("combine", "all"):
            combine()


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
