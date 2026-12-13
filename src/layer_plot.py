"""Refined spatial-error maps for case 6 and a cross-case slope diagnostic."""
import numpy as np
import pandas as pd
from matplotlib.colors import PowerNorm
from threadpoolctl import threadpool_limits
from analysis import plt, NAVY, ORANGE, TEAL, GRAY, LINE, R, save
import classical as c


def evaluate(params, t, x):
    """Independent NumPy evaluation on a tensor grid in chunks."""
    offset, net = 0, []
    for a,b in ((3,64),(64,64),(64,64),(64,1)):
        w = params[offset:offset+a*b].reshape(a,b)
        offset += a*b
        net.append((w,params[offset:offset+b]))
        offset += b
    assert offset+1 == len(params)
    tt,xx = np.meshgrid(t,x,indexing='ij')
    u = np.empty(tt.size)
    for i in range(0,len(u),2048):
        s = slice(i,i+2048)
        ti,xi = tt.ravel()[s],xx.ravel()[s]
        h = np.c_[2*ti-1,xi,np.arcsinh(20*xi)/np.arcsinh(20)]
        for w,b in net[:-1]:
            h = np.tanh(h @ w+b)
        w,b = net[-1]
        u[s] = -np.sin(np.pi*xi)+ti*(1-xi**2)*(h @ w+b).ravel()
    return u.reshape(tt.shape)


def layer():
    z = pd.read_csv(R / 'inner_check.csv').set_index('case')
    with np.load(R / 'fits' / 'main_06.npz') as f:
        params = f['params']
    nu = pd.read_csv(R / 'classical.csv').set_index('case').loc[6,'nu']
    t,x = np.linspace(0,1,101), np.linspace(-.05,.05,401)
    ref = c.forward(c.NU_TRUE,*c.REF)(t[:,None],x)
    solver = c.forward(nu,*c.BASE)(t[:,None],x)
    net = evaluate(params,t,x)
    fig,axes = plt.subplots(2,2,figsize=(6.72,3.83),gridspec_kw={'hspace':.64,'wspace':.41})
    for i,(field,name) in enumerate(((solver,'A   PDE error'),(net,'B   PINN error'))):
        a = axes[0,i]
        a.set_title(name,loc='left')
        a.set(xlim=(0,1),ylim=(-.05,.05),xticks=[0,.25,.5,.75,1],
              yticks=[-.05,0,.05],ylabel='Position  $x$',xlabel='Time  $t$')
        image = a.pcolormesh(t,x,abs(field-ref).T,cmap='YlOrRd',norm=PowerNorm(.5, vmin=0, vmax=.22),
                             shading='auto',rasterized=True)
        a.axvline(.5, color=NAVY,lw=.8,ls='--',alpha=.72)
        fig.colorbar(image,ax=a,pad=.03,aspect=19,ticks=[0,.01,.05,.1,.2])
    a = axes[1,0]
    a.set_title(r'C   Velocity at $t=0.50$',loc='left')
    for u,col,style,name in [(ref,NAVY,'-','Reference'),(solver,TEAL,'--','PDE'),(net,ORANGE,'-','PINN')]:
        a.plot(x,u[50],c=col,ls=style,label=name,lw=1.5)
    a.set(xlim=(-.02,.02),ylim=(-1.1,1.1),xticks=[-.02,-.01,0,.01,.02],
          yticks=[-1,0,1],xlabel='Position  $x$',ylabel='Velocity  $u$')
    a.legend(loc='lower left',borderaxespad=.06,labelspacing=.2,handlelength=1.6,fontsize=6.8)
    b=axes[1,1]
    b.set_title('D   Center slope and viscosity',loc='left')
    b.plot([.7,2.8],[.7,2.8],ls='--',lw=.9,c=GRAY)
    b.grid(axis='y',color=LINE,lw=.6)
    for k,marker,col in [('050','o',ORANGE),('075','D',TEAL)]:
        b.scatter(z['slope_ratio_'+k],z['nu_ratio'],s=17,marker=marker,ec='white',
                  lw=.45,color=col,label=f'$t={int(k)/100:.2f}$',zorder=3)
    b.set(xlim=(.7,2.8),ylim=(.7,2.8),xticks=[1,1.5,2,2.5],yticks=[1,1.5,2,2.5],
          xlabel=r'Center slope ratio $|u_{\star,x}|/|u_{\theta,x}|$',
          ylabel=r'$\hat{\nu}/\nu_\star$')
    b.legend(loc='upper left',borderaxespad=.06,labelspacing=.23,handletextpad=.1,fontsize=7)
    save(fig,'layer')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        layer()
