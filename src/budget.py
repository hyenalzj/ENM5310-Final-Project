"""Restart each saved primary PINN once and measure sensitivity to iteration budget.

Run from the extracted project directory. No test quantity affects the optimization.
The default schedule evaluates all 12 at 6,000 cumulative L-BFGS-B steps and
follows the N=200, seed 11 pair to 13,000 in the same uninterrupted restart.
"""
import argparse
import csv
import time
import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
import pinn as p
import jax.numpy as jnp


def restart(case, total=None, every=100):
    out = p.OUT / 'budget'
    out.mkdir(exist_ok=True)
    path = p.OUT / 'fits' / f'main_{case:02}'
    with path.with_suffix('.csv').open() as f:
        fit = next(csv.DictReader(f))
    with np.load(path.with_suffix('.npz')) as src:
        z0 = src['params']
    n, seed, start = [int(fit[k]) for k in ('N', 'seed', 'iterations')]
    sigma, weight = [float(fit[k]) for k in ('sigma', 'weight')]
    if total is None:
        total = 13000 if n == 200 and seed == 11 else 6000
    if total <= start or every < 1:
        raise ValueError('The total must exceed the primary budget. Use a positive trace interval.')
    with np.load(p.OUT / 'data.npz') as d:
        assert (n, seed, sigma) == tuple(d[k][case] for k in ('N', 'seed', 'sigma'))
        obs = tuple(jnp.asarray(d[k][case, :n]) for k in ('t', 'x', 'y')) + (sigma,)
        T, X = np.meshgrid(d['tg'], d['xg'], indexing='ij')
        ref = d['U']
    coll = p.points(1000 + seed)
    def fg(z):
        f, g = p.val_grad(z, obs, coll, weight, 1.0)
        return float(f), np.asarray(g)
    f0, _ = fg(z0)
    np.testing.assert_allclose(f0, float(fit['objective']), rtol=1e-6)
    np.testing.assert_allclose(np.exp(z0[-1]), float(fit['nu']), rtol=1e-9)
    tic = time.monotonic()
    i = start
    marks = set(range(2000, total+1, 1000)) | {start, total}
    eval_points = p.points(9187, 8192)
    written = set()
    with (out / f'trace_{case:02}.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case','N','sigma','seed','step','objective','nu','signed_pct',
                         'rel_l2','fit_rmse','test_residual','elapsed_s'])
        def record(step, val, z, force=False):
            if step in written or (step % every and step not in marks and not force):
                return
            nu = np.exp(z[-1])
            extra = ['', '', '']
            if step in marks or force:
                net, q = p.unpack(jnp.asarray(z))
                U = np.asarray(p.predict(net,T.ravel(),X.ravel())).reshape(T.shape)
                e = np.asarray(p.predict(net, *obs[:2])) - np.asarray(obs[2])
                r = np.asarray(p.resids(net, q, *eval_points))
                extra = [np.linalg.norm(U-ref) / np.linalg.norm(ref), np.sqrt(np.mean(e**2)),
                         np.sqrt(np.mean(r**2))]
                if step in (6000, total) or force:
                    np.savez_compressed(out / f'params_{case:02}_{step}.npz', params=z)
                print(case, step, val, nu, extra[0], round(time.monotonic() - tic,2), flush=True)
            writer.writerow([case,n,sigma,seed,step,val,nu,100*(nu*np.pi/0.01 - 1),
                             *extra,time.monotonic()-tic])
            written.add(step)
            stream.flush()
        record(i,f0,z0)
        def callback(intermediate_result):
            nonlocal i
            i += 1
            record(i,intermediate_result.fun,intermediate_result.x)
        sol = minimize(fg,z0,method='L-BFGS-B',jac=True,callback=callback,
                       bounds=[(None,None)]*(len(z0)-1)+[(p.LO,p.HI)],
                       options=dict(maxiter=total-start,maxcor=20,ftol=1e-13,gtol=1e-7,maxls=40))
        assert i == start + sol.nit
        record(i,sol.fun,sol.x,force=True)
        # A trace row may have been written already if the run stopped early.
        if i != total:
            np.savez_compressed(out / f'params_{case:02}_{i}.npz', params=sol.x)
    p.save_csv(out / f'status_{case:02}.csv', [dict(case=case,start=start,target=total,
        final=i,extra_steps=sol.nit,extra_evaluations=sol.nfev,status=sol.message,
        success=sol.success,grad_inf=np.linalg.norm(sol.jac,ord=np.inf))])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=int, nargs='+', default=list(range(12)), choices=range(12))
    parser.add_argument('--total', type=int, help='Override the scheduled cumulative cap for selected cases')
    parser.add_argument('--every', type=int, default=100)
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api='blas'):
        for case in args.cases:
            restart(case, args.total, args.every)
