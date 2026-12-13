"""Analyze finite-budget restarts without tuning/selecting on viscosity error.

The default schedule for the paper uses step 6,000 for all twelve comparisons.
Only the two designated N=200, seed 11 fits have 13,000-step records. This
script fails loudly if required checkpoints or records are missing. It needs
CSV records and original primary checkpoints, but no JAX or retraining.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from analysis import plt, NAVY, ORANGE, TEAL, GRAY, LINE, PURPLE, R, save
from classical import NU_TRUE, S_PRIOR
from layer_plot import layer

B = R / 'budget'
IDS = ['case','N','sigma','seed']


def read_runs():
    all_traces = []
    data = pd.read_csv(R/'pinn.csv')
    main = data.loc[data['mode']=='main'].set_index('case').sort_index()
    prior = pd.read_csv(R/'continuation.csv').set_index('case')
    for i in range(12):
        a = pd.read_csv(B / f'trace_{i:02}.csv')
        status = pd.read_csv(B / f'status_{i:02}.csv').iloc[0]
        init = main.loc[i]
        assert a.case.eq(i).all() and status['case']==i
        for k in IDS[1:]:
            np.testing.assert_allclose(a[k],init[k])
        assert status['final']==a.step.iloc[-1]==status['start']+status['extra_steps']
        target = 13000 if i in (6,9) else 6000
        if a.step.iloc[-1] != target:
            raise ValueError(f'Case {i} stopped at {a.step.iloc[-1]}. Report this separately. '
                             'The paper schedule needs all pre-specified checkpoints.')
        np.testing.assert_array_equal(a.step,np.arange(1000,target+1,100))
        assert (a.objective.diff().dropna() <= 1.e-7).all()
        np.testing.assert_allclose(a.signed_pct,100*(a.nu/NU_TRUE-1),atol=1.e-9)
        for key,other in [('nu','nu'),('objective','objective'),('rel_l2','rel_l2'),
                          ('fit_rmse','fit_rmse'),('test_residual','residual')]:
            np.testing.assert_allclose(a[key].iloc[0], init[other],rtol=1.e-5)
        if i in prior.index:
            np.testing.assert_allclose(a.loc[a.step==2000,'nu'],prior.loc[i,'nu_after'],rtol=1.e-5)
        a['abs_pct'] = a.signed_pct.abs()
        a['field_pct'] = 100*a.rel_l2
        all_traces.append(a)
    t = pd.concat(all_traces,ignore_index=True)
    c = pd.read_csv(R/'classical.csv').sort_values('case')
    c['pde_signed_pct'] = 100*(c.nu/NU_TRUE-1)
    t = t.merge(c[IDS+['pde_signed_pct']],how='left',on=IDS,validate='m:1')
    t['pde_abs_pct'] = t.pde_signed_pct.abs()
    t['pde_lower'] = t.pde_abs_pct < t.abs_pct
    assert t.loc[t.step%1000==0,['field_pct','fit_rmse','test_residual']].notna().all().all()
    return t


def diagnostics(t):
    paired = t.query('step==1000')[IDS+['pde_signed_pct','signed_pct']].copy()
    paired = paired.merge(pd.read_csv(R/'sensitivity.csv')[IDS+['info_total']],on=IDS,validate='1:1')
    paired['scale_pct'] = 100/np.sqrt(paired.info_total)
    paired['prior_curvature_pct'] = 100/(1 + S_PRIOR**2 * paired.info_total)
    for method,key in [('pde','pde_signed_pct'),('pinn','signed_pct')]:
        paired[method+'_scaled_error'] = np.abs(np.log1p(paired[key]/100))*np.sqrt(paired.info_total)
    drift = []
    for i in range(12):
        tr = pd.read_csv(R / 'fits' / f'main_{i:02}.trace')
        tr = tr[tr.optimizer=='LBFGSB'].set_index('step')
        drift.append(100*(tr.loc[1000,'nu']/tr.loc[900,'nu']-1))
    paired['last_100_pct'] = drift
    paired.to_csv(R/'information_scale.csv',index=False)
    ins = pd.read_csv(R/'inner_check.csv')
    np.testing.assert_allclose(ins.nu_ratio,1+paired.signed_pct/100)
    conditional = 100*(ins.nu_conditional/(ins.nu_ratio*NU_TRUE)-1).abs()
    print('Conditional viscosity deviation, median and max (%)',conditional.median(),conditional.max())
    print('Change over steps 900-1000, median (%)',np.median(drift))
    pilot = pd.concat([pd.read_csv(R/'pilot.csv'),pd.read_csv(R/'pilot_check.csv')],ignore_index=True)
    np.testing.assert_allclose(pilot.score,pilot.val_rmse/.03+pilot.rms_r)
    pilot['signed_pct'] = 100*(pilot.nu/NU_TRUE-1)
    pilot['post_hoc'] = pilot.weight.eq(1.e5)
    pilot.to_csv(R/'pilot_comparison.csv',index=False)


def summary(t):
    g = t[(t.step%1000)==0].copy()
    g.to_csv(R/'budget_checkpoints.csv',index=False)
    metrics = g.groupby(['step','N','sigma']).agg(
        count=('case','size'),pde_mean=('pde_abs_pct','mean'),pinn_mean=('abs_pct','mean'),
        pinn_sd=('abs_pct','std'),field_mean=('field_pct','mean'),field_sd=('field_pct','std'),
        pde_lower=('pde_lower','sum'))
    metrics.to_csv(R/'budget_by_condition.csv')
    at = g[g.step<=6000].groupby('step').agg(
        count=('case','size'),pde_median=('pde_abs_pct','median'),pinn_median=('abs_pct','median'),
        field_median=('field_pct','median'),pde_lower=('pde_lower','sum'),
        overestimates=('signed_pct',lambda v: (v>0).sum()))
    assert at['count'].eq(12).all()
    at.to_csv(R/'budget_by_step.csv')
    print(at.round(4).to_string())


def controls(t):
    out = []
    for i in (6,9):
        cont = pd.read_csv(B / f'continuous_{i:02}.csv').iloc[0]
        run = t[(t.case==i)&(t.step==6000)].iloc[0]
        shared = np.isclose(cont.original_nu, cont.continuous_1k, atol=0,rtol=1.e-7)
        if cont.iterations != 6000:
            raise ValueError('One uninterrupted fit did not reach the scheduled endpoint.')
        out.append(dict(case=i,sigma=run.sigma,same_1k_nu=bool(shared),
                        restarted_pct=run.signed_pct,continuous_pct=cont.signed_pct,
                        pde_pct=run.pde_signed_pct,restarted_objective=run.objective,
                        continuous_objective=cont.objective))
    df = pd.DataFrame(out)
    df.to_csv(R/'budget_controls.csv',index=False)
    print(df.round(4).to_string(index=False))


def plot(t):
    fig,(a,b) = plt.subplots(1,2,figsize=(6.72,2.15),gridspec_kw={'wspace':.35})
    a.set_title('A   All 12 comparisons',loc='left')
    common = t[t.step<=6000].groupby('step').abs_pct
    x = np.array(sorted(common.groups))/1000
    a.fill_between(x,common.quantile(.25).values,common.quantile(.75).values,
                   facecolor='#F8DFCF',edgecolor='none',label='PINN middle 50%')
    a.plot(x,common.median().values,color=ORANGE,lw=1.8,label='PINN median')
    a.axhline(t.loc[t.step==1000,'pde_abs_pct'].median(),color=TEAL,lw=1.4,ls='--',label='PDE median')
    a.set(xlabel='L-BFGS-B steps (thousands)',ylabel='Absolute error (%)',xlim=(1,6),
          xticks=np.arange(1,7),ylim=(0,None))
    a.grid(axis='y',lw=.55,color=LINE)
    a.legend(loc='upper right',fontsize=7,handlelength=1.6,labelspacing=.3)
    b.set_title(r'B   $N=200$, seed 11',loc='left')
    for i,color in ((6,PURPLE),(9,ORANGE)):
        part = t[t.case==i]
        b.plot(part.step/1000,part.signed_pct,lw=1.55,c=color,
               label=rf'$\sigma={part.sigma.iloc[0]:.2f}$')
        b.axhline(part.pde_signed_pct.iloc[0],lw=.95,ls='--',c=color)
    b.axhline(0,c=NAVY,lw=.65)
    b.set(xlabel='L-BFGS-B steps (thousands)',ylabel='Signed error (%)',xlim=(1,13),
          xticks=[1,3,5,7,9,11,13])
    b.grid(axis='y',lw=.55,color=LINE)
    b.legend(loc='upper right',fontsize=7.5)
    save(fig,'budget')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        trace = read_runs()
        diagnostics(trace)
        summary(trace)
        controls(trace)
        layer()
        plot(trace)
