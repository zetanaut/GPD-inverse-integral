"""Analytic LO example for the manuscript. Run with Python 3, NumPy and Matplotlib."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

out = Path(__file__).resolve().parent
xi, a = .275, 6.
x = np.linspace(0., 1., 1201)
phi = x*(1-x*x)**2
shift = a*phi*(xi**2-x**2)*(1-3*x**2)
change = 2*a*x**2*(1-x*x)**2*(1-3*x*x)
xg, wg = np.polynomial.legendre.leggauss(20)
g = (xg+1)/2
for skew in np.linspace(.02,.98,31):
    d = a*g*(1-g*g)**2*(skew**2-g*g)*(1-3*g*g)
    np.testing.assert_allclose(np.dot(wg, g*d/(skew**2-g*g)),0.,atol=1e-13,rtol=0.)
np.savetxt(out/"lo_example.csv", np.c_[x,phi,phi+shift,change], delimiter=",",
           fmt="%.12g", header="x,H0,H1,delta_integrand",comments="")
mpl.rcParams.update({"font.family":"DejaVu Sans","mathtext.fontset":"stix","pdf.fonttype":42,
                     "font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#627484","axes.linewidth":.65,
                     "xtick.major.width":.65,"ytick.major.width":.65,
                     "xtick.major.size":3,"ytick.major.size":3,
                     "axes.labelcolor":"#14283d","xtick.color":"#243b51","ytick.color":"#243b51"})
fig, ax = plt.subplots(1,2,figsize=(7.18,2.23))
fig.subplots_adjust(left=.089,right=.974,bottom=.213,top=.85,wspace=.36)
blue,orange,ink = "#006297","#b3500c","#152f42"
for i,p in enumerate(ax):
    p.set_xlim(0,1); p.set_xticks(np.arange(5)/4,["0","0.25","0.50","0.75","1"])
    p.set_axisbelow(True);p.grid(axis="y",lw=.5,color="#e0e7ef")
    p.set_xlabel("$x$",fontsize=11,labelpad=1)
    p.set_title(["(a)   Trial distributions", "(b)   Change in the real integrand"][i],
                pad=6,color=ink,fontsize=9.6)
ax[0].set_ylim(0,.50)
ax[0].yaxis.set_major_locator(MultipleLocator(.1))
ax[0].set_ylabel(r"$H^{(+)}(x,\xi,t)$",fontsize=11,labelpad=3)
ax[0].plot(x,phi,color=blue,lw=1.65,label=r"$H_0$")
ax[0].plot(x,phi+shift,color=orange,lw=1.55,ls=(0,(5,2.25)),label=r"$H_0+\delta H$")
ax[0].legend(frameon=False,loc="upper left",borderaxespad=.05,fontsize=9.6,
             labelspacing=.14,handletextpad=.45,handlelength=2.25)
ax[0].axvline(xi,ymax=.486,ls=":",lw=1,color="#607684")
ax[0].scatter([xi],[xi*(1-xi*xi)**2],s=18,zorder=5,fc=ink,ec="white",lw=.6)
ax[0].text(xi+.018,.066,r"$x=\xi$",color=ink,va="top",fontsize=10)
ax[1].set_ylim(-1.04,1.04);ax[1].set_yticks([-1,-.5,0,.5,1])
ax[1].set_ylabel(r"$2x\,\delta H/(\xi^2-x^2)$",fontsize=11,labelpad=2)
ax[1].axhline(0,lw=.7,c="#607684")
ax[1].fill_between(x,0,change,where=change>=0,color="#97cbe2",alpha=.72,interpolate=True)
ax[1].fill_between(x,0,change,where=change<=0,color="#efba95",alpha=.8,interpolate=True)
ax[1].plot(x,change,color=ink,lw=1.25)
ax[1].text(.319,.306,"+",ha="center",va="center",color="#103752",fontsize=14)
ax[1].text(.780,-.344,"−",ha="center",va="center",color="#743517",fontsize=14)
target=out.parent/"figures"/"lo_example.pdf"
target.parent.mkdir(exist_ok=True)
fig.savefig(target,metadata=dict(CreationDate=None))
print("Net change in the real part",np.dot(wg, g*d/(skew**2-g*g)))
print("Maximum and minimum of the plotted integrand",change.max(),change.min())
