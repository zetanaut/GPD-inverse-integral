#!/usr/bin/env python3
"""Re-evaluate closure errors and generate PRC v8 Figs. 3–5 from checkpoint tensors.

The styling follows the paper and the authors' GPD-inverse-integral v0.3.0
analysis/make_figures.py. Every curve is evaluated anew. Archived predictions
and release arrays serve only as checks.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from closure_data import read, match, real_cases, coarse, true, charge, slices, T_VALUES

plt.rcParams.update({'font.family':'DejaVu Serif','mathtext.fontset':'stix',
    'font.size':9,'axes.labelsize':10,'axes.titlesize':9,'legend.fontsize':8,
    'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.65,'lines.linewidth':1.4,
    'pdf.fonttype':42,'savefig.dpi':300})
BLUE,ORANGE,GREEN='#20639b','#d05a20','#278265'
HP=r'$H^{(+)}$'
TUNIT=r'$t\ [{\rm GeV}^2]$'

def save(fig,target):
    fig.savefig(target.with_suffix('.pdf'),bbox_inches='tight',pad_inches=.035,
                metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)

def labels(ax,key,xlab,ylab):
    ax.text(.025,.96,'('+key+')',transform=ax.transAxes,va='top',fontsize=10)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.grid(alpha=.16,lw=.5)
    ax.set_axisbelow(True)

def cff_panel(ax,d):
    a,b=d['surface_check_truth'],d['surface_check_reference']
    for j,(m,c,lab) in enumerate([('o',BLUE,r'$\mathrm{Re}\,\mathcal{H}$'),
                                  ('^',ORANGE,r'$\mathrm{Im}\,\mathcal{H}$')]):
        ax.scatter(a[:,j],b[:,j],s=6,alpha=.5,color=c,marker=m,label=lab,
                   edgecolors='none')
    lo,hi=min(a.min(),b.min()),max(a.max(),b.max())
    ax.plot([lo,hi],[lo,hi],color='.35',lw=.8,ls=':')
    ax.legend(loc='lower right')
    ax.set_title('512 test points')
    labels(ax,'d',r'$\mathrm{Input\ CFF}$',r'$\mathrm{Predicted\ CFF}$')

def fig3(out,field,cff):
    x=np.linspace(-.999,.999,401)
    z=np.linspace(.12,.45,121)
    t=np.linspace(-1.35,-.38,121)
    data={'x':x,'xi_slice':z,'t_slice':t,'t_values':T_VALUES}
    for name,fun in (('truth',true),('fit',field)):
        for key,v in zip(('x','xi','t'),slices(fun,x,z,t)):
            data[key+'_'+name]=v
    np.savez_compressed(out/'fig3_slices.npz',**data)
    fig,axes=plt.subplots(2,2,figsize=(6.95,5.35),layout='constrained')
    a,b,c,d=axes.flat
    pos=x>=0
    for j,(tt,color,symbol) in enumerate(zip(T_VALUES,(BLUE,ORANGE,GREEN),('o','s','^'))):
        a.plot(x[pos],data['x_truth'][j,pos],c=color,marker=symbol,markevery=24,
               ms=3,mew=.7,label=rf'$t={tt:g}$')
        a.plot(x[pos],data['x_fit'][j,pos],c=color,ls='--')
    a.set_title(r'$\xi=0.275$, input (solid), reconstruction (dashed)')
    a.legend(loc='upper right',title=r'$t$ in GeV$^2$',title_fontsize=8)
    labels(a,'a',r'$x$',HP)
    m=z<=.42
    b.plot(z[m],data['xi_truth'][m],c='black',label='Input')
    b.plot(z[m],data['xi_fit'][m],c=BLUE,ls='--',label='Reconstruction')
    b.set_title(r'$x=0.5,\ t=-0.8\ {\rm GeV}^2$')
    b.legend(loc='lower left')
    labels(b,'b',r'$\xi$',HP)
    c.plot(t,data['t_truth'],c='black')
    c.plot(t,data['t_fit'],c=BLUE,ls='--')
    c.set_title(r'$x=0.5,\ \xi=0.275$')
    labels(c,'c',TUNIT,HP)
    cff_panel(d,cff)
    save(fig,out/'fig01_exact_closure')

def fig4(out,field,stats,release):
    x=np.linspace(0.,1.,121)
    t=np.linspace(-1.35,-.38,41)
    xi=.275
    inp=charge(true(x,xi,t[:,None]))
    fit=charge(field(x,xi,t[:,None]))
    diff=fit-inp
    np.savez_compressed(out/'fig4_surfaces.npz',x=x,xi=xi,t=t,truth=inp,ideal=fit,residual=diff)
    if release is not None:
        with np.load(release/'sampled_surfaces.npz',allow_pickle=False) as r:
            for k,v in [('x',x),('xi',xi),('t',t),('truth',inp)]:
                match(r[k],v)
            stats['max_surface_difference']=float(np.max(abs(r['ideal']-fit)))
    fig,axs=plt.subplots(1,3,figsize=(6.95,2.65),layout='constrained')
    levels=np.linspace(min(0.,inp.min(),fit.min()),max(inp.max(),fit.max()),25)
    span=max(float(np.max(abs(diff))),1.e-15)
    for j,(ax,f,title) in enumerate(zip(axs,[inp,fit,diff],
                        ['(a) Input','(b) Reconstruction','(c) Reconstruction − input'])):
        if j<2:
            mesh=ax.contourf(x,t,f,levels=levels,cmap='viridis')
        else:
            residual=ax.contourf(x,t,f,levels=np.linspace(-span,span,25),cmap='RdBu_r')
        ax.set_title(title)
        ax.set_xlabel(r'$x$')
        ax.axvline(xi,color='white' if j<2 else '.35',ls=':',lw=.8)
    axs[0].set_ylabel(TUNIT)
    for obj,axes,shrink,label in [(mesh,list(axs[:2]),.75,HP),(residual,axs[2],.85,r'$\Delta H^{(+)}$')]:
        bar=fig.colorbar(obj,ax=axes,location='bottom',shrink=shrink,pad=.05,label=label)
        bar.locator=MaxNLocator(nbins=4)
        bar.formatter=FormatStrFormatter('%.3g')
        bar.update_ticks()
    save(fig,out/'fig02_exact_surface')

def fig5(out,d):
    fig,axs=plt.subplots(2,3,figsize=(6.95,4.65),layout='constrained')
    for row,seed in enumerate((31,43)):
        for j,t in enumerate(T_VALUES):
            ax=axs[row,j]
            ax.plot(d['x'],d['input'][j],color='black',label='Input')
            ax.plot(d['x'],d[f'exact_{seed}'][j],color=BLUE,ls='--',label='Fit to exact CFFs')
            ax.plot(d['x'],d[f'noisy_{seed}'][j],color=ORANGE,ls='-.',label='Fit to fluctuated CFFs')
            ax.axvline(.275,color='.65',ls=':',lw=.6)
            ax.set_title(rf'$t={t:g}\ {{\rm GeV}}^2$')
            labels(ax,chr(ord('a')+row*3+j),r'$x$',HP if j==0 else '')
    h,l=axs[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc='outside lower center',ncol=3,frameon=False)
    save(fig,out/'fig03_exact_noisy')

def crosscheck_release(folder,out):
    """Compare all plotted closure slices and both complex CFF grids to v0.3.0."""
    err={}
    with np.load(out/'fig5_positive_x.npz',allow_pickle=False) as d:
        for mode in ('exact','noisy'):
            for seed in (31,43):
                name=f'exp_Re_{mode}_Z1_s{seed}'
                with np.load(folder/(name+'.npz'),allow_pickle=False) as z:
                    pos=z['x']>=0
                    match(d['x'],z['x'][pos])
                    match(d['input'],z['x_truth'][:,pos])
                    err[name]=match(d[f'{mode}_{seed}'],z['x_fit'][:,pos])
    with np.load(folder/'ideal_L0_Z1_s31.npz',allow_pickle=False) as z:
        with np.load(out/'fig3_slices.npz',allow_pickle=False) as d:
            err['ideal_slices']=max(float(np.max(abs(d[k]-z[k]))) for k in d.files if k!='t_values')
        with np.load(out/'fig3_CFF.npz',allow_pickle=False) as d:
            for kind,role in [('fit','ideal_L0'),('holdout','surface_check')]:
                match(d[role+'_truth'],-z['cff_'+kind+'_truth'])
                err['ideal_'+kind]=float(np.max(abs(d[role+'_reference']+z['cff_'+kind+'_pred'])))
    return err

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    root=args.repo
    release=root/'analysis/data'
    geometry=read(root/'analysis/config/GEOMETRY.json')
    config=read(root/'analysis/config/STUDY.json')['network']
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    records={'error_units':'fractions','CFF_convention':'paper Eq. (3), both components negated once from legacy operators'}
    z5,records['fig5']=real_cases(root,config,geometry)
    np.savez_compressed(out/'fig5_positive_x.npz',**z5)
    fig5(out,z5)
    field,data,stats=coarse(root,config,geometry)
    records['fig3_4']=stats
    np.savez_compressed(out/'fig3_CFF.npz',**data)
    fig3(out,field,data)
    fig4(out,field,stats,release)
    records['release_max_abs_differences']=crosscheck_release(release,out)
    status='Recomputed from the original tensors in the v0.3.0 release'
    ok=stats.get('matches_saved_predictions_and_field_norm',False) and stats.get('max_surface_difference',0.)<1.e-8
    ok=ok and all(v<1.e-8 for v in records.get('release_max_abs_differences',{}).values())
    records.update(status=status,matches_saved_outputs=ok)
    (out/'closure_checks.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
    print(status)
    print('Matches archived predictions and metrics:',ok)
    print('Fig. 3(d) relative errors, percent:',np.array(stats['surface_check']['Re_Im_relative_L2'])*100)
    for name,v in records['fig5'].items():
        print(f"Table II, {name}, full-grid error {100*v['relative_L2']['all']:.6f}%")
    if not ok:
        raise SystemExit('Missing or inconsistent ideal solution. Read closure_checks.json before proceeding.')

if __name__=='__main__':
    main()
