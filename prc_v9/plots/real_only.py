"""Plot earlier real-CFF fits at the kinematics of the joint solution. No fitting."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
here = Path(__file__).resolve().parent
table=np.genfromtxt(here/'matched_slices.csv',delimiter=',',names=True)
rows=table.reshape(6,301)
mpl.rcParams.update({"font.family":"DejaVu Sans","mathtext.fontset":"stix","pdf.fonttype":42,
                     "font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#627484","axes.linewidth":.65,
                     "xtick.major.width":.65,"ytick.major.width":.65,
                     "xtick.major.size":3,"ytick.major.size":3,
                     "axes.labelcolor":"#14283d","xtick.color":"#243b51","ytick.color":"#243b51"})
fig, axes = plt.subplots(1,3,figsize=(7.18,2.42),sharey=True)
fig.subplots_adjust(left=.094,right=.98,top=.723,bottom=.184,wspace=.16)
for i,(ax,idx) in enumerate(zip(axes,(0,3,5))):
    row=rows[idx]; xi,t=row["xi"][0],row["t_GeV2"][0]
    x=row["x"];np.testing.assert_allclose(x,np.linspace(0,1,301))
    ax.set_xlim(0,1); ax.set_ylim(-.63,.016)
    ax.set_yticks([-.6,-.4,-.2,0]); ax.set_xticks([0,.25,.5,.75,1],["0",".25",".5",".75","1"])
    ax.set_axisbelow(True); ax.grid(axis="y",lw=.52,color="#e0e7ef")
    ax.set_xlabel("$x$",fontsize=11,labelpad=0)
    ax.set_title(r"(%s)  $\xi=%.3f,\ \ t=%.3f$"%(chr(97+i),xi,t),fontsize=9.7,pad=5)
    ax.axvline(xi,ls=":",color="#657884",lw=.92)
    for col,lab,c,l,w in [
      ('H_local',r'Local $\mathrm{Re}\,\mathcal{H}$','#b3500c',(0,(5,2)),1.6),
      ('H_mean','Mean CFF','#163a5b','-',1.65),
      ('H_example_a','Individual CFF draws','#007663',(0,(3,1.4,1,1.4)),1.18),
      ('H_example_b','_nolegend_','#007663',(0,(3,1.4,1,1.4)),1.18)]:
        assert np.all(row[col][1:-1]<0)
        ax.plot(x,row[col],label=lab,color=c,ls=l,lw=w)
axes[0].set_ylabel(r"$H^{(+)}$",fontsize=11,labelpad=1)
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=3,
           bbox_to_anchor=(.52,1),borderaxespad=.20,handlelength=2.6,frameon=False,fontsize=8.8)
fig.savefig(here.parent/'figures'/'real_only.pdf',metadata={"CreationDate":None})
