"""Spatial-resolution and center-slope checks on the 12 archived primary fits.

Run from the project root after the original fits. No optimization is performed.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import classical as c
import pinn as p


def at_center(t, h):
    """Fourth-order x derivative of the Cole-Hopf solution at the symmetry plane."""
    v = c.cole_hopf(t[:, None], h * np.array([-2., -1., 1., 2.]), step=0.0625)
    return v @ np.array([1., -8., 8., -1.]) / (12 * h)


def metrics(u, truth, x):
    # As in the report, all time slices have equal weight. Only spatial
    # resolution changes. Trapezoid weights prevent oversampling the layer.
    err = u - truth
    def integral(a):
        integrate = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
        return np.sum(integrate(a**2, x=x, axis=1))
    return np.sqrt(integral(err) / integral(truth)), np.abs(err).max()


def conditional_check(net, nu, seed):
    """Freeze the fitted state. Vary viscosity in the residual alone, with no prior."""
    points = p.points(1000 + seed)
    # r(nu) = a - nu*b, where a = u_t + u*u_x and b = u_xx.
    r = np.asarray(p.resids(net, np.log(c.NU_TRUE), *points))
    r2 = np.asarray(p.resids(net, np.log(2 * c.NU_TRUE), *points))
    b = (r - r2) / c.NU_TRUE
    a = r + c.NU_TRUE * b
    opt = np.dot(a, b) / np.dot(b, b)
    # Partial derivative of mean(r^2) w.r.t. q=log(nu), omitting the weight.
    def dq(v):
        return -2 * v * np.mean((a - v * b) * b)
    return dict(nu_conditional=opt, dq_at_truth=dq(c.NU_TRUE), dq_at_fit=dq(nu))


def run():
    with np.load(p.OUT / "data.npz") as d:
        t, x, truth = d["tg"], d["xg"], d["U"]
    with (p.OUT / "classical.csv").open() as f:
        baseline = list(csv.DictReader(f))
    band = np.linspace(-0.05, 0.05, 401)
    left = x[x < band[0] - 1.e-10]
    right = x[x > band[-1] + 1.e-10]
    xf = np.r_[left, band, right]
    assert len(xf) == 781 and np.all(np.diff(xf) > 0)
    ref = c.forward(c.NU_TRUE, *c.REF)(t[:, None], xf)
    central = ref[:, len(left):len(left)+len(band)]
    np.testing.assert_allclose(central, c.cole_hopf(t[:, None], band), atol=1.e-5)
    tf, xx = np.meshgrid(t, xf, indexing="ij")
    times = np.array([0.5, 0.75])
    slopes = at_center(times, 1.e-5)
    np.testing.assert_allclose(slopes, at_center(times, 5.e-6), rtol=1.e-8)
    grad = jax.jit(jax.vmap(jax.grad(p.state, argnums=2), (None, 0, 0)))
    rows = []
    for i, b in enumerate(baseline):
        assert int(b["case"]) == i
        with np.load(p.OUT / "fits" / f"main_{i:02}.npz") as ck:
            net, q = p.unpack(jnp.asarray(ck["params"]))
            coarse = ck["U"]
        fine = np.asarray(p.predict(net, tf.ravel(), xx.ravel())).reshape(tf.shape)
        g = np.asarray(grad(net, times, np.zeros_like(times)))
        row = dict(case=i, N=b["N"], sigma=b["sigma"], seed=b["seed"],
                   nu_ratio=np.exp(float(q)) / c.NU_TRUE)
        row.update(conditional_check(net, np.exp(float(q)), int(b["seed"])))
        for label, gs, gr in zip(("050", "075"), g, slopes):
            row["ref_dx_" + label] = gr
            row["fit_dx_" + label] = gs
            row["slope_ratio_" + label] = abs(gr / gs)
        direct = c.forward(float(b["nu"]), *c.BASE)
        for key, u0, u1 in (("pinn", coarse, fine),
                            ("pde", direct(t[:, None], x), direct(t[:, None], xf))):
            row[key+"_l2_old"], row[key+"_max_old"] = metrics(u0, truth, x)
            row[key+"_l2_fine"], row[key+"_max_fine"] = metrics(u1, ref, xf)
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=p.OUT / "inner_check.csv")
    args = parser.parse_args()
    p.save_csv(args.out, run())
