"""Additional optimization on all three N=200, sigma=0.01 primary fits."""

from time import perf_counter
import csv
import numpy as np
from scipy.optimize import minimize
import jax.numpy as jnp
from threadpoolctl import threadpool_limits
import pinn as p


def extend(d, i):
    with (p.OUT / "fits" / f"main_{i:02}.csv").open() as f:
        start = next(csv.DictReader(f))
    z0 = np.load(p.OUT / "fits" / f"main_{i:02}.npz")["params"]
    seed = int(d["seed"][i])
    assert d["N"][i] == 200 and d["sigma"][i] == 0.01
    obs = tuple(jnp.asarray(d[k][i, :200]) for k in ("t", "x", "y")) + (0.01,)
    coll = p.points(1000 + seed)

    def fun(z):
        f, g = p.val_grad(z, obs, coll, float(start["weight"]), 1.0)
        return float(f), np.asarray(g)

    f0, _ = fun(z0)
    np.testing.assert_allclose(f0, float(start["objective"]), rtol=1e-6)
    mark = perf_counter()
    sol = minimize(
        fun,
        z0,
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None)] * (len(z0) - 1) + [(p.LO, p.HI)],
        options=dict(maxiter=1000, maxcor=20, ftol=1e-13, gtol=1e-7, maxls=40),
    )
    seconds = perf_counter() - mark
    net, q = p.unpack(jnp.array(sol.x))
    tg, xg = np.meshgrid(d["tg"], d["xg"], indexing="ij")
    u = np.asarray(p.predict(net, tg.ravel(), xg.ravel())).reshape(tg.shape)
    test = np.asarray(p.resids(net, q, *p.points(9187, 8192)))
    np.savez_compressed(p.OUT / "fits" / f"extended_{i:02}.npz", params=sol.x, U=u)
    return dict(
        case=i,
        seed=seed,
        objective_before=f0,
        objective_after=sol.fun,
        nu_before=float(start["nu"]),
        nu_after=np.exp(float(q)),
        err_before=float(start["nu_err"]),
        err_after=abs(np.exp(float(q)) * np.pi / 0.01 - 1),
        rel_l2_before=float(start["rel_l2"]),
        rel_l2_after=np.linalg.norm(u - d["U"]) / np.linalg.norm(d["U"]),
        r_before=float(start["residual"]),
        r_after=np.sqrt(np.mean(test**2)),
        seconds=seconds,
        status=sol.message,
        iterations=sol.nit,
    )


def main():
    rows = []
    with np.load(p.OUT / "data.npz") as d:
        for i in (6, 7, 8):
            rows.append(extend(d, i))
            print(rows[-1], flush=True)
    p.save_csv(p.OUT / "continuation.csv", rows)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
