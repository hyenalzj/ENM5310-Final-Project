"""Synthetic Burgers observations and a conservative PDE-constrained MAP fit.

All arrays are in float64. Run from the project folder. The data function
and fit function are separate so that neither estimator needs the truth
during parameter selection.
"""

import time
import csv
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from scipy.sparse import diags
from threadpoolctl import threadpool_limits

OUT = Path("results")
M_PRIOR, S_PRIOR = np.log(0.01), 1.5
QMIN, QMAX = np.log([1.0e-3, 5.0e-2])
NU_TRUE = 0.01 / np.pi
# M counts intervals on [0,1]. The solution on [-1,0] follows by odd symmetry.
REF = (2400, 2.0e-10)
BASE = (400, 2.0e-7)
FINE = (800, 2.0e-8)
TG, XG = np.linspace(0.0, 1.0, 101), np.linspace(-1.0, 1.0, 401)


def forward(nu, M, tol):
    """Integrate on a smooth mesh clustered near the internal layer x=0."""
    x = np.sinh(4.0 * np.linspace(0.0, 1.0, M + 1)) / np.sinh(4.0)
    h = np.diff(x)
    invwidth = 2.0 / (h[1:] + h[:-1])
    diffusion = nu / h

    def rhs(t, u):
        a = np.r_[0.0, u, 0.0]
        # Outward flux in the positive x direction at each cell face.
        f = (a[1:] ** 2 + a[:-1] ** 2) / 4.0 - diffusion * np.diff(a)
        return -np.diff(f) * invwidth

    def jac(t, u):
        lower = (diffusion[1:-1] + 0.5 * u[:-1]) * invwidth[1:]
        main = -(diffusion[:-1] + diffusion[1:]) * invwidth
        upper = (diffusion[1:-1] - 0.5 * u[1:]) * invwidth[:-1]
        return diags((lower, main, upper), (-1, 0, 1), format="csc")

    sol = solve_ivp(
        rhs,
        (0.0, 1.0),
        -np.sin(np.pi * x[1:-1]),
        method="BDF",
        jac=jac,
        rtol=tol,
        atol=tol / 100.0,
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(sol.message)

    def evaluate(t, x):
        """BDF dense output in t and local 4-node interpolation in xi."""
        t, x = np.broadcast_arrays(t, x)
        times, col = np.unique(t.ravel(), return_inverse=True)
        v = np.pad(sol.sol(times), ((1, 1), (0, 0)))
        xi = M * np.arcsinh(np.abs(x.ravel()) * np.sinh(4.0)) / 4.0
        left = np.clip(np.floor(xi).astype(int) - 1, 0, M - 3)
        z = xi - left
        a = -(z - 1) * (z - 2) * (z - 3) / 6.0 * v[left, col]
        a += z * (z - 2) * (z - 3) / 2.0 * v[left + 1, col]
        a -= z * (z - 1) * (z - 3) / 2.0 * v[left + 2, col]
        a += z * (z - 1) * (z - 2) / 6.0 * v[left + 3, col]
        return np.sign(x) * a.reshape(t.shape)

    return evaluate


def sites(n, seed):
    """Randomized Latin hypercube and an independent standard noise vector."""
    r_loc, r_noise = (
        np.random.default_rng(s) for s in np.random.SeedSequence([n, seed]).spawn(2)
    )
    t, z = [(r_loc.permutation(n) + r_loc.random(n)) / n for _ in range(2)]
    return t, 2 * z - 1, r_noise.standard_normal(n)


def generate():
    """Write paired, reproducible observations and a clean evaluation grid."""
    OUT.mkdir(exist_ok=True)
    start = time.perf_counter()
    exact = forward(NU_TRUE, *REF)
    d = dict(tg=TG, xg=XG, U=exact(TG[:, None], XG))
    for key, n, seed in [("p", 100, 101), ("v", 200, 102)]:
        t, x, noise = sites(n, seed)
        d[key + "t"], d[key + "x"], d[key + "y"] = t, x, exact(t, x) + 0.03 * noise
    for key in ["t", "x", "y", "clean"]:
        d[key] = np.full((12, 200), np.nan)
    cases = [(n, s, seed) for n in [50, 200] for s in [0.01, 0.05] for seed in [11, 22, 33]]
    for i, key in enumerate(["N", "sigma", "seed"]):
        d[key] = np.array([case[i] for case in cases])
    for k, (n, s, seed) in enumerate(cases):
        t, x, noise = sites(n, seed)
        clean = exact(t, x)
        for key, a in [("t", t), ("x", x), ("y", clean + s * noise), ("clean", clean)]:
            d[key][k, :n] = a
    np.savez_compressed(OUT / "data.npz", **d)
    print(f"Generated data in {time.perf_counter()-start:.2f} seconds.", flush=True)
    return d


def write_rows(path, rows):
    with (OUT / path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def profile(qgrid, setting, d):
    """Share a single forward scan across cases. No Jacobian correction
    is required since the prior and optimization both use q.
    """
    valid = np.isfinite(d["y"])
    # Evaluate each distinct (t, x) location once for both noise levels.
    sites_unique, idx = np.unique(
        np.stack([d["t"][valid], d["x"][valid]]), axis=1, return_inverse=True
    )
    idx = idx.ravel()
    J = np.empty((valid.shape[0], len(qgrid)))
    for i, q in enumerate(qgrid):
        prediction = forward(np.exp(q), *setting)(*sites_unique)
        errors = np.zeros_like(d["y"])
        errors[valid] = prediction[idx] - d["y"][valid]
        J[:, i] = (
            np.sum(errors**2, axis=1) / (2.0 * d["sigma"] ** 2)
            + 0.5 * ((q - M_PRIOR) / S_PRIOR) ** 2
        )
    return J


def refine(qgrid, values, setting, t, x, y, sigma):
    """Compare all scanned local minima, including both boundaries."""

    def objective(q):
        delta = forward(np.exp(q), *setting)(t, x) - y
        return 0.5 * np.sum((delta / sigma) ** 2) + 0.5 * ((q - M_PRIOR) / S_PRIOR) ** 2

    i = np.argmin(values)
    best = (values[i], qgrid[i])
    nfev = 0
    local = np.flatnonzero(
        (values <= np.r_[np.inf, values[:-1]]) & (values <= np.r_[values[1:], np.inf])
    )
    for i in local:
        interval = (qgrid[max(i - 1, 0)], qgrid[min(i + 1, len(qgrid) - 1)])
        sol = minimize_scalar(
            objective, bounds=interval, method="bounded", options={"xatol": 1.0e-7}
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        best = min(best, (sol.fun, sol.x))
        nfev += sol.nfev
    return best[1], best[0], nfev, len(local)


def fit_all(d, setting, points):
    start = time.perf_counter()
    qgrid = np.linspace(QMIN, QMAX, points)
    J = profile(qgrid, setting, d)
    shared = time.perf_counter() - start
    print(f"Mesh {setting}: {points}-point scan in {shared:.2f} s", flush=True)
    records, fields = [], []
    for i, (n, s, seed) in enumerate(zip(d["N"], d["sigma"], d["seed"])):
        t, x, y = [d[key][i, :n] for key in ("t", "x", "y")]
        start = time.perf_counter()
        q, value, nfev, nlocal = refine(qgrid, J[i], setting, t, x, y, s)
        nu = np.exp(q)
        elapsed = time.perf_counter() - start
        field = forward(nu, *setting)(TG[:, None], XG)
        fields.append(field)
        err = field - d["U"]
        status = "boundary" if q in (QMIN, QMAX) else "interior"
        records.append(
            dict(
                case=i,
                N=n,
                sigma=s,
                seed=seed,
                nu=nu,
                nu_err=abs(nu / NU_TRUE - 1.0),
                rel_l2=np.linalg.norm(err) / np.linalg.norm(d["U"]),
                rmse=np.sqrt(np.mean(err**2)),
                seconds=elapsed,
                status=status,
                q=q,
                J_min=value,
                nfev=nfev,
                nlocal=nlocal,
                scan_share_s=shared / len(J),
                fit_s=elapsed + shared / len(J),
            )
        )
    return records, np.stack(fields), qgrid, J, shared


def cole_hopf(t, x, step=0.125):
    """Independent quadrature check at the benchmark viscosity only.

    Extend the initial field periodically with period 2. In the heat-kernel
    convolution substitute y = x + 2 sqrt(nu t) z. The common prefactor and
    the trapezoid spacing cancel from the ratio. End terms are negligible.
    """
    t, x = np.broadcast_arrays(t, x)
    z = np.linspace(-16.0, 16.0, 1 + round(32.0 / step))
    val = np.empty(t.size)
    for a in range(0, t.size, 512):
        chunk = slice(a, a + 512)
        y = x.ravel()[chunk, None] + 2 * np.sqrt(NU_TRUE * t.ravel()[chunk, None]) * z
        w = np.exp(-z * z - np.cos(np.pi * y) / (2 * np.pi * NU_TRUE))
        val[chunk] = -np.sum(w * np.sin(np.pi * y), axis=1) / np.sum(w, axis=1)
    return val.reshape(t.shape)


def convergence(d, results_by_mesh):
    """Check field, noiseless sample predictions and inverse stability."""
    grid_check = cole_hopf(TG[:, None], XG)
    refined_grid = cole_hopf(TG[:, None], XG, step=0.0625)
    gap = np.max(np.abs(grid_check - refined_grid))
    assert gap < 1.0e-10, "Resolve the heat-kernel integral more finely."
    ok = np.isfinite(d["t"])
    t, x = d["t"][ok], d["x"][ok]
    exact = cole_hopf(t, x, step=0.0625)
    rows = []
    for M, tol in [BASE, (BASE[0], FINE[1]), FINE, REF]:
        f = forward(NU_TRUE, M, tol)
        grid = f(TG[:, None], XG)
        rows.append(
            dict(
                M=M,
                rtol=tol,
                atol=tol / 100.0,
                rel_l2_to_CH=np.linalg.norm(grid - refined_grid) / np.linalg.norm(refined_grid),
                max_to_CH=np.max(np.abs(grid - refined_grid)),
                max_obs_to_CH=np.max(np.abs(f(t, x) - exact)),
                rel_l2_to_reference=np.linalg.norm(grid - d["U"]) / np.linalg.norm(d["U"]),
                max_quadrature_change=gap,
            )
        )
    write_rows("mesh.csv", rows)
    fits = []
    for base, tight, fine in zip(*results_by_mesh):
        fits.append(
            dict(
                case=base["case"],
                N=base["N"],
                sigma=base["sigma"],
                seed=base["seed"],
                nu_base=base["nu"],
                nu_tight=tight["nu"],
                nu_fine=fine["nu"],
                time_shift=abs(base["nu"] - tight["nu"]) / NU_TRUE,
                space_shift=abs(tight["nu"] - fine["nu"]) / NU_TRUE,
                combined_shift=abs(base["nu"] - fine["nu"]) / NU_TRUE,
            )
        )
    write_rows("mesh_fits.csv", fits)
    print("Field and estimate checks finished.", flush=True)


def main():
    with threadpool_limits(limits=1):
        d = generate()
        base, fields, qgrid, J, shared = fit_all(d, BASE, 121)
        write_rows("classical.csv", base)
        np.savez_compressed(OUT / "classical_fields.npz", U=fields)
        np.savez_compressed(OUT / "profiles.npz", q=qgrid, J=J, shared_seconds=shared)
        # Repeat inference at a tighter time tolerance, then a finer mesh.
        tight = fit_all(d, (BASE[0], FINE[1]), 121)[0]
        fine = fit_all(d, FINE, 121)[0]
        convergence(d, [base, tight, fine])


if __name__ == "__main__":
    main()
