"""Both helicity-conserving responses according to arXiv:1212.6674 Eqs. 83–88 and Appendix B."""
import pandas as pd
from target import *

def full_response(E,Q2,x,t,phi,nmax=3):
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
    h2=np.sin(2*a)*(nmax>=2)
    S=s1*h1+s2*h2
    SV=s1v*h1+s2v*h2
    SA=s1a*h1+s2a*h2
    norm=NB*ALPHA**3/(8*np.pi*Q2**2*r*y*t*P1*P2)
    lu=np.column_stack((norm*(F1*S+V*SV),norm*(tau*F2*S+V*SV),norm*V*(S+SA)))
    ul=target(E,Q2,x,t,phi,bmj=True,nmax=nmax,bmj_cff=True)
    return lu,ul

def enrich(d,nmax):
    z=d.copy()
    kin=z.E,z.Q2,z.xB,z.t,np.radians(z.phi_deg)
    lu,ul=full_response(*kin,nmax=nmax)
    z[['LU_H','LU_E','LU_Ht']]=lu
    z[['UL_H','UL_E','UL_Ht','UL_Et']]=ul
    return z
