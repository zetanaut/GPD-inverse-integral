"""Draw the NLO comparison using the two CSV files beside this program.

Run with Python 3.12, NumPy and Matplotlib. Example:
    python figure_sources/cff_comparison.py --out figs/cff_comparison.pdf

The input tables preserve the published-convention CFF columns from
prc_v8/benchmark/results/GPD_spin_CFFs.csv and the 24 rows for the selected
setting in spin_both_angular.csv. The latter's calc column is used for
verification only. Neither CFF is sign-flipped here. The real-amplitude-only
solution is continued into the helicity observable assuming H dominance.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, INK = "#006297", "#b3500c", "#16283b"
GREY, LIGHT = "#80919e", "#e2e8ed"


def beam(E, Q2, x, t, phi_deg):
    """Twist-two interference response per unit Im H, Im E, Im Htilde.

    BMJ (arXiv:1212.6674), adapted from prc_v8/spin/bmj.py, with Kelly
    elastic form factors. Trento angle in degrees. Output in nb/GeV^4.
    """
    M, MU = 0.93827208816, 2.79284734463
    ALPHA, NB = 1 / 137.035999177, 0.389379e6
    phi = np.deg2rad(phi_deg)
    E,Q2,x,t,phi=np.broadcast_arrays(*[np.asarray(z,float) for z in [E,Q2,x,t,phi]])
    u=t/Q2
    a=np.pi-phi
    y=Q2/(2*M*x*E)
    e=4*M*M*x*x/Q2
    r=np.sqrt(1+e)
    tmin=-Q2*(2*(1-x)*(1-r)+e)/(4*x*(1-x)+e)
    p=(t-tmin)/Q2
    yy=1-y-e*y*y/4
    K=np.sqrt(-p*yy*((1-x)*r+p*(e+4*x*(1-x))/4))
    J=(1-y-e*y/2)*(1+u)-(1-x)*(2-y)*u
    P1=-(J+2*K*np.cos(a))/(y*(1+e))
    P2=1+u-P1
    tau=-t/(4*M*M)
    ge=(1-.24*tau)/(1+10.98*tau+12.82*tau**2+21.97*tau**3)
    gm=MU*(1+.12*tau)/(1+10.97*tau+18.86*tau**2+6.55*tau**3)
    F1=(ge+tau*gm)/(1+tau)
    F2=(gm-ge)/(1+tau)
    V=x*gm/(2-x+x*u)
    # BMJ LU. Only S^A_1 and S^A_2 differ from the BM10 LU basis.
    s1=8*K*y*(2-y)/(1+e)*(1+(1-x+(r-1)/2)*p/(1+e))
    s1v=-8*K*y*(2-y)*x*u/(1+e)**2*(r-1+(1+r-2*x)*u)
    s1a=8*K*y*(2-y)*u/(1+e)*(1-(1-2*x)*(1-2*x+r)*p/(2*(1+e)))
    s2=-4*yy*y*p/r**3*((e-x*(r-1))-(1+r-2*x)*(2*x+e)*p/(2*r))
    s2v=-4*yy*y*x*u/(1+e)**2*(1-(1-2*x)*u)*(r-1+(1-2*x+r)*u)
    s2a=-8*yy*y*u*p/(1+e)**2*(1-x/2+3*e/4)*(1+r-2*x)*(1+(4*x*(1-x)+e)*u/(4-2*x+3*e))
    h1=np.sin(a)
    h2=np.sin(2*a)
    S=s1*h1+s2*h2
    SV=s1v*h1+s2v*h2
    SA=s1a*h1+s2a*h2
    norm=NB*ALPHA**3/(8*np.pi*Q2**2*r*y*t*P1*P2)
    return np.column_stack((norm*(F1*S+V*SV),norm*(tau*F2*S+V*SV),norm*V*(S+SA)))


def inputs():
    cff = np.genfromtxt(HERE / "comparison_cffs.csv", delimiter=",", names=True)
    lu = np.genfromtxt(HERE / "comparison_lu.csv", delimiter=",", names=True)
    if len(cff) != 160 or len(lu) != 24:
        raise ValueError("Expected 160 CFF settings and 24 helicity measurements")
    h, = cff[cff["source_set"] == lu["source_set"][0]]
    for column, value in [("source_set", h["source_set"]), ("q_squared", h["Q2_GeV2"]),
                          ("x_b", h["xB"]), ("t", h["t_GeV2"]), ("k", 5.7572)]:
        np.testing.assert_allclose(lu[column], value, rtol=0, atol=1e-12)
    np.testing.assert_allclose(cff["xi"], cff["xB"] / (2 - cff["xB"]))
    if not ((cff["ImH_v7"] < 0).all() and (cff["ImH"] > 0).all()):
        raise ValueError("Check the convention in the CFF table")
    kin = lu["k"][0], h["Q2_GeV2"], h["xB"], h["t_GeV2"]
    re_only = np.array([h["ImH_v7"], 0, 0])
    joint = np.array([h["ImH"], h["ImE"], h["ImHt"]])
    np.testing.assert_allclose(beam(*kin, lu["phi_deg"]) @ joint, lu["calc"],
                               rtol=0, atol=1e-12)
    phi = np.arange(361)
    # Convert the two calculated cross sections to pb/GeV^4.
    response = 1000 * beam(*kin, phi)
    return cff, h, lu, phi, response @ re_only, response @ joint


def draw(output):
    cff, h, lu, phi, re_only, joint = inputs()
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": INK, "axes.edgecolor": "#627484", "axes.linewidth": .65,
        "xtick.color": "#243b51", "ytick.color": "#243b51",
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 3, "ytick.major.size": 3, "mathtext.fontset": "stix",
        "axes.titlesize": 9.5, "axes.labelsize": 10, "text.color": INK,
    })
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.61),
                                 gridspec_kw={"width_ratios": [1.07, .89, 1.12]})
    fig.subplots_adjust(left=.074, right=.977, top=.792, bottom=.187, wspace=.46)
    for ax, title in zip((a, b, c), ["(a)  All settings", "(b)  Complex amplitude",
                                     "(c)  Beam helicity"]):
        ax.set_title(title, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=.5, color=LIGHT)
        ax.axhline(0, color=GREY, lw=.65, zorder=1)
    a.plot(cff["xi"], cff["ImH_v7"], "s", mec=ORANGE, mfc="none", mew=.7, ms=3.1)
    a.plot(cff["xi"], cff["ImH"], "o", color=BLUE, mec="white", mew=.25, ms=3.35)
    a.set(xlim=(.085, .465), ylim=(-10.4, 7.1), xticks=[.1, .2, .3, .4],
          yticks=[-9, -6, -3, 0, 3, 6])
    a.set_xlabel(r"$\xi$", labelpad=1, fontsize=11)
    a.set_ylabel(r"$\mathrm{Im}\,\mathcal{H}$", labelpad=0)
    center, sigma = h["ReH_source"], h["sigma_reported"]
    b.axvspan(center - sigma, center + sigma, color=LIGHT, zorder=0)
    b.axvline(center, color=GREY, lw=.8, ls=":", zorder=1)
    b.plot(h["ReH_v7"], h["ImH_v7"], "s", mfc="white", mec=ORANGE, mew=1.3, ms=6.2)
    b.plot(h["ReH"], h["ImH"], "o", color=BLUE, mec="white", mew=.6, ms=7.3)
    b.set(xlim=(-.977, -.63), ylim=(-4.25, 4.25), xticks=[-.9, -.8, -.7],
          yticks=[-4, -2, 0, 2, 4])
    b.set_xlabel(r"$\mathrm{Re}\,\mathcal{H}$", labelpad=1)
    b.set_ylabel(r"$\mathrm{Im}\,\mathcal{H}$", labelpad=0)
    c.plot(phi, re_only, ls="--", lw=1.4, color=ORANGE)
    c.plot(phi, joint, lw=1.5, color=BLUE)
    data = c.errorbar(lu["phi_deg"], 1000 * lu["xsec_diff"],
                      yerr=1000 * lu["xsec_diff_err"], fmt="o", ms=3,
                      color=INK, mew=.5, elinewidth=.7, capsize=1.45,
                      label="Hall A data", zorder=6)
    c.set(xlim=(0, 360), xticks=[0, 90, 180, 270, 360], ylim=(-28, 28),
          yticks=[-20, -10, 0, 10, 20])
    c.set_xlabel(r"$\phi$ (degrees)", labelpad=1, fontsize=9)
    c.set_ylabel(r"$d_{LU}$ (pb/GeV$^4$)", labelpad=2, fontsize=9)
    handles = [
        Line2D([], [], color=ORANGE, marker="s", ms=4.8, mfc="white", ls="--",
               lw=1.4, label=r"Fit to $\mathrm{Re}\,\mathcal{H}$ alone"),
        Line2D([], [], color=BLUE, marker="o", ms=5.1, lw=1.5, label="Joint fit"),
        Patch(fc=LIGHT, label=r"Local $\mathrm{Re}\,\mathcal{H} \pm \sigma$"),
        data]
    fig.legend(handles=handles, ncol=4, frameon=False, loc="upper center",
               bbox_to_anchor=(.5, 1), fontsize=8.7, handlelength=2.1,
               columnspacing=1.5, handletextpad=.55, borderaxespad=.17)
    fig.savefig(output, metadata={"Creator": "Matplotlib", "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("cff_comparison.pdf"))
    draw(parser.parse_args().out)
