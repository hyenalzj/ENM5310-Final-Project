"""Post-fit local sensitivity of the *forward* solution to log viscosity.

Run this after classical.py. This benchmark-only calculation uses the known
coefficient, and no diagnostic quantity is passed to either estimator.
"""

from pathlib import Path
import csv

import numpy as np
from threadpoolctl import threadpool_limits

from classical import BASE, NU_TRUE, forward

OUT = Path("results")
BAND = 0.05
STEP = 1.0e-3


def log_sensitivity(t, x, step):
    """Central difference with respect to q = log(nu), at q = log(nu_star)."""
    hi = forward(NU_TRUE * np.exp(step), *BASE)(t, x)
    lo = forward(NU_TRUE * np.exp(-step), *BASE)(t, x)
    return (hi - lo) / (2.0 * step)


def analyze(data):
    valid = np.isfinite(data["t"])
    t, x = data["t"][valid], data["x"][valid]
    g = np.zeros_like(data["t"])
    g[valid] = log_sensitivity(t, x, STEP)
    check = np.zeros_like(g)
    check[valid] = log_sensitivity(t, x, STEP / 2.0)
    rows = []
    for i, (n, s, seed) in enumerate(zip(data["N"], data["sigma"], data["seed"])):
        t, x, grad = data["t"][i, :n], data["x"][i, :n], g[i, :n]
        inside = np.abs(x) < BAND
        # Additive expected information under iid Gaussian observation noise.
        # This omits the prior, so all shares refer to data information alone.
        info = (grad / s) ** 2
        half = (check[i, :n] / s) ** 2
        k = np.argmax(info)
        frac = info[inside].sum() / info.sum()
        rows.append(
            dict(
                case=i,
                N=n,
                sigma=s,
                seed=seed,
                sites_inside=int(inside.sum()),
                site_share=inside.mean(),
                info_total=info.sum(),
                info_inside=info[inside].sum(),
                info_outside=info[~inside].sum(),
                info_share=frac,
                rms_grad_inside=np.sqrt(np.mean(grad[inside] ** 2)),
                rms_grad_outside=np.sqrt(np.mean(grad[~inside] ** 2)),
                top_site_share=info[k] / info.sum(),
                top_site_t=t[k],
                top_site_x=x[k],
                half_step_share_change=abs(half[inside].sum() / half.sum() - frac),
                half_step_total_rel_change=abs(half.sum() / info.sum() - 1.0),
            )
        )
    return rows


def main():
    with threadpool_limits(limits=1), np.load(OUT / "data.npz") as data:
        rows = analyze(data)
    with (OUT / "sensitivity.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved local data-information diagnostics to results/sensitivity.csv.")


if __name__ == "__main__":
    main()
