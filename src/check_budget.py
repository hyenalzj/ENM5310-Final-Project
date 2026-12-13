"""Independent checks on restarts, information, pilot grid and uninterrupted controls."""
from pathlib import Path
import numpy as np
import pandas as pd
import jax.numpy as jnp
from threadpoolctl import threadpool_limits
from classical import NU_TRUE
from layer_plot import evaluate
from budget_analysis import read_runs
import pinn

R = Path('results')
B = R / 'budget'
check = np.testing.assert_allclose


def one(case,record,archive,expect):
    with np.load(archive) as f:
        params = f['params']
    with np.load(R / 'data.npz') as d:
        n,seed,sigma = int(d['N'][case]),int(d['seed'][case]),float(d['sigma'][case])
        obs = tuple(jnp.asarray(d[k][case,:n]) for k in ('t','x','y'))+(sigma,)
        u,truth = evaluate(params,d['tg'],d['xg']),d['U']
    weight = pd.read_csv(R/'fits'/f'main_{case:02}.csv').iloc[0].weight
    v = float(pinn.objective(jnp.asarray(params),obs,pinn.points(1000+seed),weight,1.))
    check(float(record['nu']),np.exp(params[-1]),rtol=1.e-8)
    check(float(record['objective']),v,rtol=5.e-6)
    check(float(record['rel_l2']),np.linalg.norm(u-truth)/np.linalg.norm(truth),rtol=2.e-6)
    if expect:
        net,q = pinn.unpack(jnp.array(params))
        rms = np.sqrt(np.mean(np.asarray(pinn.resids(net,q,*pinn.points(9187,8192)))**2))
        check(float(record['test_residual']),rms,rtol=2.e-6)
        fit = np.asarray(pinn.predict(net,*obs[:2]))-np.asarray(obs[2])
        check(float(record['fit_rmse']),np.sqrt(np.mean(fit**2)),rtol=2.e-6)


def validate():
    t = read_runs()
    for case in range(12):
        for step in ([6000,13000] if case in (6,9) else [6000]):
            z = t.loc[(t.case==case)&(t.step==step)].iloc[0]
            one(case,z,B/f'params_{case:02}_{step}.npz',True)
    for case in (6,9):
        cont = pd.read_csv(B/f'continuous_{case:02}.csv').iloc[0]
        tr = pd.read_csv(B/f'continuous_{case:02}.trace')
        at = tr[(tr.optimizer=='LBFGSB') & (tr.step==1000)].iloc[0]
        check([at.nu,tr.nu.iloc[-1]],[cont.continuous_1k,cont.nu])
        check(cont.signed_pct,100*(cont.nu/NU_TRUE-1),atol=1.e-7)
        one(case,cont,B/f'unbroken_{case:02}.npz',False)
        if not np.isclose(cont.original_nu,cont.continuous_1k,rtol=1.e-7,atol=0):
            print(f'Case {case}: optimizer trajectory already differs at 1k. Interpret separately.')
    info = pd.read_csv(R/'information_scale.csv')
    check(info.scale_pct,100/np.sqrt(info.info_total))
    pilot = pd.read_csv(R/'pilot_comparison.csv')
    check(pilot.weight,[100,1000,10000,100000])
    check(pilot.score,pilot.val_rmse/.03+pilot.rms_r)
    print('Checked 12 paired traces, 14 extended checkpoints, two uninterrupted controls,')
    print('the local information scale and the pilot boundary experiment.')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        validate()
