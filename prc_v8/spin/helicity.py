"""BKM electron helicity half-difference at twist two, unpolarized target.

Inputs are E (GeV), Q² (GeV²), xB, negative t (GeV²), phi in rad (Trento).
Output for each phi is [A_H, A_E, A_Htilde] in nb/GeV^4 per unit imaginary
CFF. Delta_sigma = A_H ImH + A_E ImE + A_Htilde ImHtilde. Drops effective
twist-three and double-helicity-flip terms, includes both retained harmonics.
BM 2010 arXiv:1005.5209 Eqs. 1.1, 2.27, 2.28, 2.30–32 and App. A.1.1.
Kelly (2004) PRC 70, 068202 for elastic proton form factors.
"""
import numpy as np
M=0.93827208816
ALPHA=1/137.035999177
MU=2.79284734463
NB=0.389379e6

def response(E,Q2,x,t,phi,kelly=True):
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
    if not np.all((P1<0)&(P2>0)&(y>0)&(yy>0)&(t<0)&(x>0)&(x<1)):
        raise ValueError("outside accepted kinematics")
    tau=-t/(4*M*M)
    if kelly:
        ge=(1-.24*tau)/(1+10.98*tau+12.82*tau**2+21.97*tau**3)
        gm=MU*(1+.12*tau)/(1+10.97*tau+18.86*tau**2+6.55*tau**3)
    else:
        ge=1/(1-t/.710649)**2
        gm=MU*ge
    F1=(ge+tau*gm)/(1+tau)
    F2=(gm-ge)/(1+tau)
    V=x*gm/(2-x+x*u)
    # S_{++}(n) helicity lambda=+1 and sin(n phi_BKM).
    s1=8*K*y*(2-y)/(1+e)*(1+(1-x+(r-1)/2)*p/(1+e))
    s1v=-8*K*y*(2-y)*x*u/(1+e)**2*(r-1+(1+r-2*x)*u)
    s1a=8*K*y*(2-y)*u/(1+e)*(1-(1-2*x)*(1-2*x+r)*p/(2*r))
    s2=-4*yy*y*p/r**3*((e-x*(r-1))-(1+r-2*x)*(2*x+e)*p/(2*r))
    s2v=-4*yy*y*x*u/(1+e)**2*(1-(1-2*x)*u)*(r-1+(1-2*x+r)*u)
    s2a=-4*yy*y*u*p/(1+e)**2*(4-2*x+3*e+(4*x*(1-x)+e)*u)
    h1=np.sin(a)
    h2=np.sin(2*a)
    S=s1*h1+s2*h2
    SV=s1v*h1+s2v*h2
    SA=s1a*h1+s2a*h2
    norm=NB*ALPHA**3/(8*np.pi*Q2**2*r*y*t*P1*P2)
    return np.column_stack((norm*(F1*S+V*SV),norm*(tau*F2*S+V*SV),norm*V*(S+SA)))

def compress(delta,sigma,A):
    """Sufficient statistics for ImH with other imaginary CFFs fixed at zero."""
    s=np.asarray(sigma,float)
    if not (np.all(np.isfinite(s)) and s.min()>0):
        raise ValueError('Bad error')
    y=np.asarray(delta,float)/s
    X=np.asarray(A,float)/s[:,None]
    if not (np.isfinite(y).all() and np.isfinite(X).all()):
        raise ValueError('Bad data')
    g=X.T@X
    b=X.T@y
    h=b[0]/g[0,0]
    c=np.sum((y-h*X[:,0])**2)
    return dict(ImH_eff=h,sigma_ImH=1/np.sqrt(g[0,0]),A_H_W_A_H=g[0,0],
        A_H_W_data=b[0],data_W_data=y@y,chi2_floor=c,
        proj_ImE=g[0,1]/g[0,0],proj_ImHt=g[0,2]/g[0,0],
        A_H_W_A_E=g[0,1],A_H_W_A_Ht=g[0,2],A_E_W_A_E=g[1,1],
        A_E_W_A_Ht=g[1,2],A_Ht_W_A_Ht=g[2,2],A_E_W_data=b[1],A_Ht_W_data=b[2])
