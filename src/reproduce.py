"""Create a new experiment directory from the shipped Python sources."""

import argparse
import subprocess
import shutil
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("reproduction"))
    ap.add_argument("--workers", type=int, default=1)
    opts = ap.parse_args()
    if not 1 <= opts.workers <= 48:
        ap.error("Use a worker count between 1 and 48.")
    work = opts.out.resolve()
    work.mkdir(parents=True, exist_ok=False)
    src = Path(__file__).resolve().parent
    for name in [
        "classical",
        "pinn",
        "diagnostics",
        "continuation",
        "analysis",
        "check_results",
        "budget", "pilot_check", "uninterrupted", "inner_check", "layer_plot",
        "budget_analysis", "check_budget",
    ]:
        shutil.copy2(src / (name + ".py"), work)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        JAX_PLATFORMS="cpu",
        MPLBACKEND="Agg",
    )

    def run(*args):
        subprocess.run([sys.executable, "-u", *args], cwd=work, env=env, check=True)

    run("classical.py")
    run("diagnostics.py")
    run("pinn.py", "pilot")
    run("pinn.py", "select")
    if opts.workers == 1:
        run("pinn.py", "fit")
    else:
        tasks = []
        cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
        for i in range(opts.workers):
            cmd = [
                sys.executable,
                "-u",
                "pinn.py",
                "fit",
                "--worker",
                str(i),
                "--workers",
                str(opts.workers),
            ]
            if cpus and shutil.which("taskset"):
                cmd = ["taskset", "-c", str(cpus[i % len(cpus)]), *cmd]
            tasks.append(subprocess.Popen(cmd, cwd=work, env=env))
        codes = [t.wait() for t in tasks]
        if any(codes):
            raise RuntimeError(f"Check individual training jobs: {codes}")
    run("pinn.py", "combine")
    run("continuation.py")
    run("analysis.py")
    run("check_results.py")
    run("pilot_check.py")
    run("inner_check.py")
    # Every restarted case is a single optimization, even when it is traced
    # past the common checkpoint. The pair in the first two slots runs longest.
    jobs = [("budget.py",case) for case in (6,9,0,3,2,5,1,4,7,8,11,10)]
    jobs += [("uninterrupted.py",6),("uninterrupted.py",9)]
    from concurrent.futures import ThreadPoolExecutor
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []

    def worker(j):
        for script,case in jobs[j::opts.workers]:
            cmd = [sys.executable,"-u",script,"--cases",str(case)]
            if cpus and shutil.which("taskset"):
                cmd = ["taskset","-c",str(cpus[j % len(cpus)]),*cmd]
            subprocess.run(cmd,cwd=work,env=env,check=True)
    with ThreadPoolExecutor(max_workers=opts.workers) as pool:
        list(pool.map(worker,range(min(opts.workers,len(jobs)))))
    run("budget_analysis.py")
    run("check_budget.py")
    print("New experiment written to", work)


if __name__ == "__main__":
    main()
