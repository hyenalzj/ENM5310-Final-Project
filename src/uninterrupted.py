"""Check whether clearing L-BFGS-B memory changes the result for the seed 11 pair."""
from threadpoolctl import threadpool_limits
import numpy as np
import jax.numpy as jnp
import csv
import argparse
import pinn as p
from classical import NU_TRUE


def fit(case):
    with (p.OUT / 'fits' / f'main_{case:02}.csv').open() as f:
        main = next(csv.DictReader(f))
    with np.load(p.OUT/'data.npz') as d:
        n,seed,sigma = int(d['N'][case]),int(d['seed'][case]),float(d['sigma'][case])
        assert (n,seed) == (200,11)
        obs = tuple(jnp.asarray(d[k][case,:n]) for k in ('t','x','y')) + (sigma,)
        t,x = np.meshgrid(d['tg'],d['xg'],indexing='ij')
        ref = d['U']
    net,q,row,trace,z = p.train(obs,seed,float(main['weight']),1.,maxiter=6000)
    u = np.asarray(p.predict(net,t.ravel(),x.ravel())).reshape(ref.shape)
    hist = [dict(optimizer=opt,step=k,objective=f,nu=nu) for opt,k,f,nu in trace]
    first = next(rec for rec in hist if rec['optimizer']=='LBFGSB' and rec['step']==1000)
    result = dict(case=case,N=n,sigma=sigma,seed=seed,original_nu=float(main['nu']),
                  continuous_1k=first['nu'],**row,signed_pct=100*(row['nu']/NU_TRUE-1),
                  rel_l2=np.linalg.norm(u-ref)/np.linalg.norm(ref))
    path = p.OUT / 'budget'
    path.mkdir(exist_ok=True)
    p.save_csv(path / f'continuous_{case:02}.csv', [result])
    p.save_csv(path / f'continuous_{case:02}.trace', hist)
    np.savez_compressed(path / f'unbroken_{case:02}.npz',params=z)
    print(result,flush=True)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cases',nargs='+',type=int,choices=[6,9],default=[6,9])
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        for idx in args.cases:
            fit(idx)
