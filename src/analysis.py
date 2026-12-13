"""Compute aggregate and PDE replay diagnostics, then draw the paper's figures."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, FixedLocator
from threadpoolctl import threadpool_limits
from classical import forward, BASE, NU_TRUE, M_PRIOR, S_PRIOR
from diagnostics import log_sensitivity, STEP

R = Path("results")
F = Path("figures")
F.mkdir(exist_ok=True)
NAVY, TEAL, ORANGE, GRAY, PURPLE = "#142F46", "#007C75", "#BC4B20", "#526779", "#6353A1"
LINE, EDGE = "#DCE5E9", "#859AA4"
C = [TEAL, ORANGE]
GROUPS = [(50, 0.01), (50, 0.05), (200, 0.01), (200, 0.05)]
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "mathtext.fontset": "dejavusans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": EDGE,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.titlepad": 7,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "legend.handlelength": 1.75,
        "axes.axisbelow": True,
        "savefig.facecolor": "white",
    }
)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(F / f"{name}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def numbers(ax, vals, which="y"):
    a = ax.yaxis if which == "y" else ax.xaxis
    a.set_major_locator(FixedLocator(vals))
    a.set_major_formatter(FuncFormatter(lambda x, p: f"{x:g}"))
    a.set_minor_locator(mpl.ticker.NullLocator())


def benchmark(d):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.72, 2.04), gridspec_kw={"wspace": 0.32})
    a.set_title("A   Field with 50 observations", loc="left")
    a.set(xlabel="Time  $t$", ylabel="Position  $x$")
    im = a.pcolormesh(
        d["tg"], d["xg"], d["U"].T, cmap="RdBu_r", vmin=-1, vmax=1, rasterized=True
    )
    a.scatter(d["t"][0, :50], d["x"][0, :50], s=10, ec="white", fc=NAVY, lw=0.55)
    a.set(xlim=(0, 1), ylim=(-1, 1), yticks=[-1, -0.5, 0, 0.5, 1])
    c = fig.colorbar(im, ax=a, pad=0.03, fraction=0.046, ticks=[-1, 0, 1])
    b.set_title("B   Log-viscosity sensitivity", loc="left")
    x = np.linspace(-0.08, 0.08, 481)
    for t, col, sty in zip((0.25, 0.40, 0.75), (GRAY, ORANGE, TEAL), (":", "--", "-")):
        g = log_sensitivity(t, x, STEP)
        b.plot(x, abs(g), color=col, ls=sty, lw=1.55, label=f"$t={t:.2f}$")
    b.set(
        xlim=(-0.08, 0.08),
        ylim=(0, 0.46),
        xlabel="Position  $x$",
        ylabel=r"$|\partial u/\partial \log\nu|$",
    )
    numbers(b, [-0.08, -0.04, 0, 0.04, 0.08], "x")
    b.grid(axis="y", color=LINE, lw=0.55)
    b.legend(
        loc="upper right", handlelength=1.3, borderaxespad=0.02, handletextpad=0.4, fontsize=7.2
    )
    save(fig, "benchmark")


def read_inputs():
    c = pd.read_csv(R / "classical.csv").sort_values("case")
    c["mode"] = "classical"
    p = pd.read_csv(R / "pinn.csv")
    p["fit_s"] = p["seconds"]
    assert set(p["mode"]) == {"main", "strong", "weak", "no_prior"}
    for _, sub in p.groupby("mode"):
        assert np.array_equal(
            sub.sort_values("case")[["case", "N", "sigma", "seed"]].values,
            c[["case", "N", "sigma", "seed"]].values,
        )
    df = pd.concat([c, p], ignore_index=True)
    assert len(df) == 60 and df[["nu", "nu_err", "rel_l2", "rmse", "fit_s"]].notna().all().all()
    np.testing.assert_allclose(df.nu_err, np.abs(df.nu / NU_TRUE - 1), atol=2.0e-12)
    s = df.groupby(["mode", "N", "sigma"], sort=False).agg(
        nu_err_mean=("nu_err", "mean"),
        nu_err_sd=("nu_err", "std"),
        rel_l2_mean=("rel_l2", "mean"),
        rel_l2_sd=("rel_l2", "std"),
        rmse_mean=("rmse", "mean"),
        rmse_sd=("rmse", "std"),
        fit_s_mean=("fit_s", "mean"),
    )
    s.to_csv(R / "summary.csv")
    return df


def replay(df, d):
    rows = []
    for i, p in df[df["mode"] == "main"].set_index("case").sort_index().iterrows():
        c = df[(df["mode"] == "classical") & (df.case == i)].iloc[0]
        n = int(p.N)
        exact = forward(p.nu, *BASE)
        e = exact(d["t"][i, :n], d["x"][i, :n]) - d["y"][i, :n]
        score = (
            np.sum(e**2) / (2 * p.sigma**2) + 0.5 * ((np.log(p.nu) - M_PRIOR) / S_PRIOR) ** 2
        )
        v = exact(d["tg"][:, None], d["xg"])
        u = np.load(R / "fits" / f"main_{i:02}.npz")["U"]
        np.testing.assert_allclose(
            np.linalg.norm(u - d["U"]) / np.linalg.norm(d["U"]), p.rel_l2
        )
        gap = np.linalg.norm(v - u) / np.linalg.norm(d["U"])
        rows.append(
            dict(
                case=i,
                N=n,
                sigma=p.sigma,
                seed=int(p.seed),
                nu=p.nu,
                fit_rmse=p.fit_rmse,
                pde_fit_rmse=np.sqrt(np.mean(e**2)),
                gap_l2=gap,
                delta_J=score - c.J_min,
            )
        )
    table = pd.DataFrame(rows)
    assert (table.delta_J >= -1.0e-5).all()
    table.to_csv(R / "reprojection.csv", index=False)
    return table


def estimates(df):
    fig, axes = plt.subplots(1, 2, figsize=(6.72, 2.1), gridspec_kw={"wspace": 0.31})
    for a, col, title, scale in zip(
        axes,
        ["nu", "rel_l2"],
        ["A   Viscosity estimate  ($10^{-3}$)", "B   Relative field error  (%)"],
        [1000, 100],
    ):
        a.set_title(title, loc="left")
        for i, (n, s) in enumerate(GROUPS):
            block = df[(df.N == n) & (df.sigma == s)]
            for j, seed in enumerate([11, 22, 33]):
                sub = block[block.seed == seed].set_index("mode")
                x = i + (j - 1) * 0.16
                y = sub.loc[["classical", "main"], col].values * scale
                a.plot([x, x], y, lw=1.05, c="#A8BBC5", zorder=1)
                for value, color, m in zip(y, C, ["o", "D"]):
                    a.scatter(x, value, s=19, c=color, marker=m, lw=0.45, ec="white", zorder=3)
        a.set(
            xticks=range(4),
            xticklabels=["50\n0.01", "50\n0.05", "200\n0.01", "200\n0.05"],
            xlim=(-0.53, 3.53),
        )
        a.set_yscale("log")
        a.grid(axis="y", color=LINE, lw=0.6)
        a.axvline(1.5, c=EDGE, lw=0.6, ls=":")
        a.set_xlabel("Sample size $N$  /  noise $\\sigma$", labelpad=4)
    axes[0].axhline(NU_TRUE * 1000, c=NAVY, lw=1, ls="--")
    axes[0].set_yscale("linear")
    visible = df[df["mode"].isin(["classical", "main"])]
    axes[0].set_ylim(min(2, visible.nu.min() * 900), max(8.25, visible.nu.max() * 1070))
    lower = min(0.038, visible.rel_l2.min() * 85)
    upper = max(9.8, visible.rel_l2.max() * 120)
    axes[1].set_ylim(lower, upper)
    numbers(
        axes[1],
        [
            t
            for t in [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]
            if lower < t < upper
        ],
    )
    fig.legend(
        handles=[
            Line2D([], [], color=TEAL, marker="o", ls="None", label="PDE fit", ms=5),
            Line2D([], [], color=ORANGE, marker="D", ls="None", label="Inverse PINN", ms=4.5),
            Line2D([], [], color=NAVY, ls="--", label="True viscosity", lw=1.0),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.17),
        ncol=3,
    )
    save(fig, "estimates")


def fields(d):
    i = 6
    u0 = d["U"]
    uc = np.load(R / "classical_fields.npz")["U"][i]
    up = np.load(R / "fits" / f"main_{i:02}.npz")["U"]
    fig = plt.figure(figsize=(6.72, 3.6))
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.12], wspace=0.32, hspace=0.53)
    for k, (u, title) in enumerate(
        zip([u0, uc, up], ["A   Reference", "B   PDE estimate", "C   PINN estimate"])
    ):
        ax = fig.add_subplot(grid[0, k])
        ax.set_title(title, loc="left", fontsize=8.3)
        ax.pcolormesh(d["tg"], d["xg"], u.T, cmap="RdBu_r", vmin=-1, vmax=1, rasterized=True)
        ax.set(xlim=(0, 1), ylim=(-0.05, 0.05), xticks=[0, 0.5, 1], yticks=[-0.05, 0, 0.05])
        if not k:
            ax.set_ylabel("Position  $x$")
        ax.axvline(0.75, ls="--", color=NAVY, lw=0.8)
    a = fig.add_subplot(grid[1, 0])
    a.set_title("D   Slice at $t=0.75$", loc="left", fontsize=8.3)
    for u, col, sty, lbl in zip(
        [u0, uc, up], [NAVY, TEAL, ORANGE], ["-", "--", ":"], ["Reference", "PDE", "PINN"]
    ):
        a.plot(d["xg"], u[75], color=col, lw=1.6, ls=sty, label=lbl)
    a.set(
        xlim=(-0.05, 0.05),
        xticks=[-0.05, 0, 0.05],
        ylim=(-1.1, 1.1),
        yticks=[-1, 0, 1],
        xlabel="Position  $x$",
        ylabel="State  $u$",
    )
    a.legend(
        loc="lower left",
        borderaxespad=0.05,
        fontsize=6.5,
        labelspacing=0.2,
        handlelength=1.3,
        handletextpad=0.45,
    )
    b = fig.add_subplot(grid[1, 1:])
    b.set_title("E   Largest absolute error across space", loc="left", fontsize=8.3)
    for u, col in zip([uc, up], [TEAL, ORANGE]):
        b.semilogy(d["tg"][1:], np.max(np.abs(u - u0), axis=1)[1:], color=col, lw=1.4)
    b.set(xlim=(0, 1), xlabel="Time  $t$", ylabel="Max. error")
    b.grid(axis="y", color=LINE)
    save(fig, "fields")


def profiles(df, reproj):
    z = np.load(R / "profiles.npz")
    fig, axes = plt.subplots(1, 2, figsize=(6.72, 1.92), gridspec_kw={"wspace": 0.30})
    for k, (a, i) in enumerate(zip(axes, (6, 9))):
        c = df[(df["mode"] == "classical") & (df.case == i)].iloc[0]
        r = reproj[reproj.case == i].iloc[0]
        a.set_title(f'{"AB"[k]}   $N=200$,  $\\sigma={c.sigma:.2f}$', loc="left")
        a.plot(np.exp(z["q"]) * 1.0e3, 1 + z["J"][i] - c.J_min, c=NAVY, lw=1.5)
        a.axvline(NU_TRUE * 1.0e3, c=GRAY, ls="--", lw=0.95)
        a.scatter(
            c.nu * 1.0e3,
            1,
            s=29,
            c=TEAL,
            ec="white",
            linewidth=0.5,
            zorder=4,
            label="PDE minimum",
        )
        a.scatter(
            r.nu * 1.0e3,
            1 + r.delta_J,
            c=ORANGE,
            marker="D",
            s=24,
            ec="white",
            linewidth=0.5,
            zorder=4,
            label="PINN viscosity",
        )
        a.set(
            yscale="log",
            xscale="log",
            xlim=(0.94, 53),
            ylim=(0.7, (1 + np.max(z["J"][i] - c.J_min)) * 1.4),
            xlabel=r"Viscosity  ($10^{-3}$)",
            ylabel=r"$1 + J(q)-J(\hat q_{\rm PDE})$",
        )
        a.grid(axis="y", color=LINE, lw=0.6)
        numbers(a, [1, 2, 3, 5, 10, 20, 50], "x")
    save(fig, "profiles")


def robustness(df):
    fig, axes = plt.subplots(1, 2, figsize=(6.72, 2.1), gridspec_kw={"wspace": 0.31})
    modes = ["weak", "main", "strong", "no_prior"]
    for a, col, title, scale in zip(
        axes,
        ("nu_err", "residual"),
        ["A   Viscosity error  (%)", "B   Test residual RMS"],
        [100, 1],
    ):
        a.set_title(title, loc="left")
        for j, (mode, color) in enumerate(zip(modes, [GRAY, ORANGE, GRAY, PURPLE])):
            z = df[df["mode"] == mode].sort_values("case")
            v = z[col].to_numpy() * scale
            a.scatter(
                j + np.linspace(-0.22, 0.22, len(v)),
                v,
                c=color,
                s=14,
                lw=0.3,
                ec="white",
                alpha=0.85,
            )
            a.plot([j - 0.31, j + 0.31], [np.median(v)] * 2, lw=1.7, color=NAVY, zorder=4)
        a.set_yscale("log")
        a.set(
            xticks=range(4),
            xticklabels=["0.1×", "1×", "10×", "1×\nno prior"],
            xlim=(-0.53, 3.53),
        )
        a.set_xlabel("Residual weight multiplier")
        a.axvline(2.5, color=EDGE, ls=":", lw=0.8)
        a.grid(axis="y", color=LINE, lw=0.55)
        ticks = np.array([1.0, 2.0, 5.0])[None, :] * 10.0 ** np.arange(-5.0, 5.0)[:, None]
        bot, top = a.get_ylim()
        numbers(a, ticks[(ticks >= bot) & (ticks <= top)])
    save(fig, "robustness")


def main():
    with np.load(R / "data.npz") as d, threadpool_limits(limits=1):
        df = read_inputs()
        reproj = replay(df, d)
        benchmark(d)
        estimates(df)
        fields(d)
        profiles(df, reproj)
        robustness(df)
    print("Saved summary and replay tables and five figures.")


if __name__ == "__main__":
    main()
