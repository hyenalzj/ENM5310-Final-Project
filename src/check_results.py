"""Cross-check all saved estimators independently of the training run."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import jax.numpy as jnp
import pinn
from classical import NU_TRUE

ROOT = Path("results")
check = np.testing.assert_allclose


def check_gradient():
    """Compare JAX's gradient to two central finite differences at initialization."""
    pars = np.asarray(pinn.ravel_pytree(pinn.init(11))[0])
    t, x = pinn.points(64, 32)
    obs = (t, x, -jnp.sin(jnp.pi * x), 0.05)
    args = (obs, pinn.points(41, 128), 10000.0, 1.0)
    _, grad = pinn.val_grad(pars, *args)
    v = np.random.default_rng(319).normal(size=pars.shape)
    v /= np.linalg.norm(v)
    q_direction = np.zeros_like(v)
    q_direction[-1] = 1
    for direction in (v, q_direction):
        step = 1.0e-5
        plus = float(pinn.val_grad(pars + step * direction, *args)[0])
        minus = float(pinn.val_grad(pars - step * direction, *args)[0])
        check((plus - minus) / (2 * step), np.dot(grad, direction), rtol=1.0e-5, atol=1.0e-5)
    print("Two directional derivatives agree with central differences.")


def check_saved():
    d = np.load(ROOT / "data.npz")
    p = pd.read_csv(ROOT / "pinn.csv")
    c = pd.read_csv(ROOT / "classical.csv")
    a = pd.read_csv(ROOT / "continuation.csv")
    pilot = pd.read_csv(ROOT / "pilot.csv")
    weight = json.loads((ROOT / "selected.json").read_text())["weight"]
    check(pilot.score, pilot.val_rmse / 0.03 + pilot.rms_r)
    check(weight, pilot.loc[pilot.score.idxmin(), "weight"])
    assert len(c) == 12 and len(p) == 48 and len(a) == 3
    assert set(a.case) == {6, 7, 8}
    check(c.nu_err, abs(c.nu / NU_TRUE - 1))
    check(p.nu_err, abs(p.nu / NU_TRUE - 1))
    assert (p.nu.between(0.001 - 1e-11, 0.05 + 1e-11)).all()
    for j in (0, 1, 2, 6, 7, 8):
        n = d["N"][j]
        for tag in ("t", "x", "clean"):
            check(d[tag][j, :n], d[tag][j + 3, :n])
        check((d["y"] - d["clean"])[j, :n] * 5, (d["y"] - d["clean"])[j + 3, :n], atol=2e-14)
    ref = d["U"]
    uc = np.load(ROOT / "classical_fields.npz")["U"]
    for r in c.itertuples():
        err = uc[r.case] - ref
        check(
            [np.linalg.norm(err) / np.linalg.norm(ref), np.sqrt(np.mean(err**2))],
            [r.rel_l2, r.rmse],
            rtol=1e-8,
        )
    for mode, factor in dict(main=1.0, no_prior=1.0, weak=0.1, strong=10.0).items():
        subset = p[p["mode"] == mode].sort_values("case")
        for key in ["case", "N", "sigma", "seed"]:
            np.testing.assert_array_equal(subset[key], c[key])
        check(subset.weight, weight * factor)
        for row in subset.itertuples():
            i = row.case
            path = ROOT / "fits" / f"{mode}_{i:02}"
            with np.load(path.with_suffix(".npz")) as f:
                u, z = f["U"], f["params"]
            assert np.isfinite(z).all() and np.isfinite(u).all()
            check(np.exp(z[-1]), row.nu)
            check(u[:, [0, -1]], 0, atol=1e-12)
            check(u[0], -np.sin(np.pi * d["xg"]), atol=1e-12)
            err = u - ref
            check(
                [np.linalg.norm(err) / np.linalg.norm(ref), np.sqrt(np.mean(err**2))],
                [row.rel_l2, row.rmse],
                rtol=1e-8,
            )
            # Recreate the three objective terms from independent output columns.
            value = (
                row.N * row.fit_rmse**2 / (2 * row.sigma**2) + row.weight * row.train_rms_r**2
            )
            if mode != "no_prior":
                value += 0.5 * ((np.log(row.nu) - pinn.M) / pinn.S) ** 2
            check(value, row.objective, rtol=1e-8)
            end = pd.read_csv(path.with_suffix(".trace")).iloc[-1]
            check([end.nu, end.loss], [row.nu, row.objective])
            assert end.step == row.iterations
    for row in a.itertuples():
        z = np.load(ROOT / "fits" / f"extended_{row.case:02}.npz")
        check(
            [np.exp(z["params"][-1]), np.linalg.norm(z["U"] - ref) / np.linalg.norm(ref)],
            [row.nu_after, row.rel_l2_after],
        )
        check(row.err_after, abs(row.nu_after / NU_TRUE - 1))
    print(
        "Verified paired inputs, selected weight, 12 classical fields, 48 neural fits, and 3 continuations."
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        check_saved()
        check_gradient()
