"""Twist-two helicity-conserving diagnostic (electron, phi is Trento in radians).

Same nb/GeV^4 normalization as helicity.py. BM10 arXiv:1005.5209
Eqs. 2.27-2.35, App. A.2.1. Optional lepton weights from BMJ
arXiv:1212.6674 Appendix B.2, retaining BM10 CFF combinations.
"""
import numpy as np
from pathlib import Path
import sys
sys.dont_write_bytecode=True
here=Path(__file__).resolve().parent
from helicity import M, NB, ALPHA, MU, response

def target(E,Q2,x,t,phi,*,bmj=False,nmax=3,bmj_cff=False):
    E,Q2,x,t,phi=np.broadcast_arrays(*[np.asarray(z,float) for z in [E,Q2,x,t,phi]])
    u=t/Q2
    a=np.pi-phi
    y=Q2/(2*M*x*E)
    e=4*M*M*x*x/Q2
    r=np.sqrt(1+e)
    tmin=-Q2*(2*(1-x)*(1-r)+e)/(4*x*(1-x)+e)
    p=(t-tmin)/Q2
    yy=1-y-e*y*y/4
    kt2=-p*((1-x)*r+p*(e+4*x*(1-x))/4)
    K=np.sqrt(kt2*yy)
    J=(1-y-e*y/2)*(1+u)-(1-x)*(2-y)*u
    P1=-(J+2*K*np.cos(a))/(y*(1+e))
    P2=1+u-P1
    if not np.all((P1<0)&(P2>0)&(y>0)&(yy>0)&(t<0)&(x>0)&(x<1)):
        raise ValueError("outside accepted kinematics")
    tau=-t/(4*M*M)
    ge=(1-.24*tau)/(1+10.98*tau+12.82*tau**2+21.97*tau**3)
    gm=MU*(1+.12*tau)/(1+10.97*tau+18.86*tau**2+6.55*tau**3)
    F1=(ge+tau*gm)/(1+tau)
    F2=(gm-ge)/(1+tau)
    b=x/(2-x+x*u)
    V=b*gm
    # LP lepton harmonics
    c=2-2*y+y*y+e*y*y/2
    c1=1+r-2*x
    S1=4*K*c/r**6*(1+r)*(2*r-1+c1*u/(1+r)) + 8*K*yy/r**6*(1.5*e+(1-r-e/2-x*(3-r))*u)
    SV1=8*K*c/r**4*u*(1-(1-2*x)*c1*p/(2*r*r)) + 8*K*yy/r**6*u*(4-(3+r)*x+5*e/2-u*(1-r+(-1 if bmj else 1)*e/2-2*x*(3*(1-x)-r)))
    SA1=-8*K*c/r**6*x*u*(r-1+c1*u) + 8*K*yy/r**6*x*u*(3+r-(3-r-6*x)*u)
    d=4*(2-y)*yy/r**5
    term1,term2=4*kt2/r,c1*(1+r+x*u)*p
    S2=-d*((term1+term2) if bmj else (term1*term2))
    SV2=d*u*((1-2*x)*4*kt2/r-(3-r-2*x+e/x)*x*p)
    SA2=d*x*u*(4*kt2-c1*(1-(1-2*x)*u)*p)/(r if bmj else 1.)
    S3=-4*K*yy/r**6*c1*e*p/(1+r)
    SV3=4*K*yy/r**6*(4*(1-x)*x+e)*u*p
    SA3=-8*K*yy/r**6*c1*x*u*p
    h1,h2,h3=np.sin(a),np.sin(2*a)*(nmax>=2),np.sin(3*a)*(nmax>=3)
    S=S1*h1+S2*h2+S3*h3
    SV=SV1*h1+SV2*h2+SV3*h3
    SA=SA1*h1+SA2*h2+SA3*h3
    norm=NB*ALPHA**3/(8*np.pi*Q2**2*r*y*t*P1*P2)
    H=V*(S+SV)
    Et=-b*(x*(1-u)/2*F1-tau*F2)*S+V*x/2*SA
    Ht=((1+M*M*x*b*(3+u)/Q2)*F1-2*u*b*(1-2*x)*F2)*S+V*(1+2*M*M*x/Q2)*SA
    if bmj_cff:
        Ht=(2*F1*( (1-x)*(1+x*u)+x/2 +x*x*M*M*(3+u)/Q2 )/(2-x+x*u)-V*(1-2*x)*u)*S+V*(1+2*M*M*x/Q2)*SA
    return np.column_stack((norm*H,norm*x*(1-u)/2*H,norm*Ht,norm*Et))

def augment(d):
    z=d.copy()
    kin=z.E,z.Q2,z.xB,z.t,np.radians(z.phi_deg)
    lu=response(*kin)
    z[['LU_H','LU_E','LU_Ht']]=lu
    for kind,opt in [('',{}),('bmj_',dict(bmj=True)),('one_',dict(nmax=1))]:
        z[[kind+'UL_'+key for key in ['H','E','Ht','Et']]]=target(*kin,**opt)
    return z

if __name__=='__main__':
    import pandas as pd
    d=pd.read_csv(here/'inputs/clas_table_v.csv')
    z=augment(d)
    z.to_csv(here/'results/clas_response.csv',index=False)
    for key in ['H','Ht']:
        print(key)
        for kind in ['','bmj_','one_']:
            print(kind,np.quantile(z[kind+'UL_'+key]/z.LU_H,[0,.10,.50,.90,1.]))
