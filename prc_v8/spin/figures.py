"""Draw manuscript figures directly from fitted amplitudes and supplied data."""
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from bmj import full_response
base=Path(__file__).resolve().parent
out=base/'results';note=base/'note';note.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
 'pdf.fonttype':42,'mathtext.fontset':'stix','axes.labelcolor':'#14283d','xtick.color':'#243b51','ytick.color':'#243b51',
 'axes.edgecolor':'#627484','axes.linewidth':.65,'xtick.major.width':.6,'ytick.major.width':.6,
 'xtick.major.size':3,'ytick.major.size':3,'axes.titlesize':9.5})
params={'spin_both':('Reference fit','#006297','-',1.55),'spin_profile':('Alternative profile','#b3500c','--',1.35),
'spin_wide':('Weaker CFF constraint','#833d87',(0,(4,1.3,1,1.3)),1.25),'onlyH':(r'$\mathcal{H}$ alone','#b3500c','--',1.3),
'spin_hold':('E12 helicity data omitted','#007d67',(0,(5,1.3,1.1,1.3)),1.2)}
def trace(k):
    l,c,a,w=params[k]
    return dict(color=c,ls=a,lw=w,label=l,zorder=6 if k=='spin_both' else 4)
def decorate(ax):
    ax.grid(axis='y',lw=.55,color='#e2e8ed')
    ax.set_axisbelow(True)
def lines(keys):return [Line2D([0],[0],**trace(k)) for k in keys]
def legend(f,items):
    f.legend(handles=items,loc='upper center',bbox_to_anchor=(.5,1),ncol=len(items),frameon=False,fontsize=8.7,handlelength=2.2,handletextpad=.47,columnspacing=1.35,borderaxespad=.2)
def pred(tag):return pd.read_csv(out/(tag+'_CFF.csv'))
def angular():
    keys=['spin_both','onlyH']
    raw=pd.read_csv(out/'spin_both_angular.csv')
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.67))
    fig.subplots_adjust(left=.094,right=.978,wspace=.35,bottom=.19,top=.685)
    for i,(idx,title) in enumerate([(116,'CLAS'),(180,'Hall A, E07-007'),(32,'Hall A, E12-06-114')]):
        d=raw[raw.source_set==idx];s=d.iloc[0];ax=axes[i]
        xx=np.arange(361)
        a=full_response(s.k,s.q_squared,s.x_b,s.t,np.deg2rad(xx))[0]
        for tag in keys:
            co=pred(tag).set_index('source_set').loc[idx,['ImH','ImE','ImHt']].values.astype(float)
            ax.plot(xx,1000*(a@co),**trace(tag))
        decorate(ax)
        ax.axhline(0,color='#aab7c5',lw=.65,zorder=1)
        obj=ax.errorbar(d.phi_deg,d.xsec_diff*1000,yerr=d.xsec_diff_err*1000,fmt='o',markersize=2.9,color='#16283b',mew=.5,elinewidth=.7,capsize=1.6,zorder=8,label='Measured')
        ax.set_title('('+chr(97+i)+')  '+title+'\n'+r'$x_B=%.3f,\ Q^2=%.2f\,\mathrm{GeV}^2$'%(s.x_b,s.q_squared),fontsize=9.1,pad=5)
        ax.set_xlim(0,360);ax.set_xticks(np.arange(0,361,90))
        ax.set_xlabel(r'$\phi$ (degrees)',labelpad=1)
    axes[0].set_ylabel(r'$d_{LU}$ (pb/GeV$^4$)',labelpad=1)
    legend(fig,[obj]+lines(keys));fig.savefig(note/'spin_data.pdf');plt.close(fig)
def projection():
    keys=['onlyH','spin_hold','spin_both']
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.74),gridspec_kw={'width_ratios':[3,4,2]},sharey=True)
    fig.subplots_adjust(left=.068,right=.981,bottom=.22,top=.75,wspace=.10)
    d=pred('spin_both')
    ix=np.flatnonzero(d.experiment.str.startswith('E12'))
    assert len(ix)==45
    for j,(l,r,title) in enumerate([(0,15,'.37'),(15,35,'.49'),(35,45,'.61')]):
        ax=axes[j];i=ix[l:r];n=len(i);p=np.arange(n)
        decorate(ax)
        qg=d.Q2_GeV2.values[i].reshape(-1,5).mean(1)
        assert np.all(np.diff(-d.t_GeV2.values[i].reshape(-1,5),axis=1)>0)
        for vert in range(5,n,5):ax.axvline(vert-.5,color='#c1cfd7',lw=.55)
        for k in keys:
            v=pred(k).pred_eff.to_numpy()[i]
            for m in range(0,n,5):ax.plot(p[m:m+5],v[m:m+5],**trace(k))
        obj=ax.errorbar(p,d.data_eff.values[i],yerr=d.sigma_eff.values[i],color='#263646',fmt='o',ms=3.3,mew=.6,capsize=1.6,lw=.7,label='Hall A projection',zorder=7)
        ax.set_xticks(np.arange(2,n,5),[f'{f:.2f}' for f in qg])
        ax.set_xlim(-.65,n-.35)
        ax.set_title('('+chr(97+j)+')   '+r'$x_B\simeq 0'+title+r'$',fontsize=10.4)
        if j==0:ax.set_ylabel(r'$h_{\rm eff}$',fontsize=11,labelpad=2)
    axes[0].set_ylim(0,6.45);axes[0].set_yticks([0,2,4,6])
    fig.text(.525,.03,r'Mean $Q^2$ in each group (GeV$^2$)',ha='center',va='bottom')
    legend(fig,[obj]+lines(keys));fig.savefig(note/'projection.pdf');plt.close(fig)
def shapes():
    keys=['spin_both','spin_profile','spin_wide']
    data={k:pd.read_csv(out/(k+'_curves.csv')) for k in keys}
    band=pd.read_csv(out/'GPD_spin_curves.csv')
    fig,axes=plt.subplots(2,3,figsize=(7.2,4.15),sharex=True)
    fig.subplots_adjust(left=.081,right=.982,wspace=.30,hspace=.49,top=.816,bottom=.116)
    for i,ax in enumerate(axes.ravel()):
        sel=slice(i*301,(i+1)*301)
        d=band.iloc[sel];x=d.x.values;v=d.Hplus.values;sig=d.std_continued.values
        decorate(ax)
        ax.axvline(d.xi.iloc[0],color='#647687',ls=':',lw=.9,zorder=2)
        ax.fill_between(x,v-sig,v+sig,fc='#9bcfe7',ec='none',alpha=.82,zorder=3)
        for k in keys:ax.plot(x,data[k].iloc[sel].Hplus.values,**trace(k))
        ax.set_title('('+chr(97+i)+')  '+r'$\xi=%.3f,\ t=%.3f$'%(d.xi.iloc[0],d.t_GeV2.iloc[0]),pad=3,fontsize=9.6)
        ax.set_xlim(0,1);ax.set_xticks([0,.25,.5,.75,1],['0','.25','.5','.75','1'])
        if i>2:ax.set_xlabel(r'$x$',labelpad=0,fontsize=11)
        if i%3==0:ax.set_ylabel(r'$H^{(+)}$',labelpad=1,fontsize=11)
    legend(fig,lines(keys)+[Patch(color='#9bcfe7',label='Replica spread')])
    fig.savefig(note/'distributions.pdf');plt.close(fig)
if __name__=='__main__':
    angular();projection()
    if (out/'GPD_spin_curves.csv').exists():shapes()
