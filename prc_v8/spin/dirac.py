"""Numerical electron DVCS–BH interference with proton and lepton spin projectors.

Conventions and normalization
-----------------------------
* E in GeV, Q2 in GeV², x = x_B, negative t in GeV², real photon phi in
  radians (Trento). Proton at rest, q1 along -z, initial lepton k_x > 0.
* Default columns H, E, Htilde, Etilde use unit imaginary CFFs and zero real parts.
  Results are per unit CFF in nb/GeV^4 for the corresponding helicity
  half-difference, with Kelly proton electromagnetic form factors.
* The helicity-conserving (++ and --) virtual Compton amplitudes are retained.
  The massless electron and on-shell proton traces are evaluated directly.
  No expansion of the leptonic angular weights is used.
* See Belitsky, Müller and Ji (BMJ), arXiv:1212.6674, Secs. 2.1, 2.3 and
  App. A, and BM10 arXiv:1005.5209, Eq. 1.1 for phase space. Electron charge,
  photon phase and CFF sign match the BMJ positive LU sin(phi) coefficient
  for positive Im H in the Bjorken limit and the positive LL BH convention.
"""
import numpy as np

M = 0.93827208816
ALPHA = 1/137.035999177
MU = 2.79284734463
NB = 0.389379e6

# Dirac representation and metric (+---).
I = np.eye(4)
eta = np.array([1,-1,-1,-1])
zero = np.zeros((2,2))
gamma = [np.diag([1.,1.,-1.,-1.])]
for sigma in [np.array([[0,1],[1,0]]), np.array([[0,-1j],[1j,0]]), np.diag([1,-1])]:
    gamma.append(np.block([[zero,sigma],[-sigma,zero]]))
gamma = np.stack(gamma)
g5 = 1j*gamma[0]@gamma[1]@gamma[2]@gamma[3]
g = gamma*eta[:,None,None]

def slash(p):
    return np.einsum('...i,ijk->...jk',p,g)

def dot(p,q):
    return np.sum(p*q*eta,axis=-1)

def tr(A):
    return np.trace(A,axis1=-2,axis2=-1)

def spin_response(E,Q2,x,t,phi,*,even=False,bh=False):
    """Return interference responses (LU, UL), arrays of shape (n,4).

    With even=True return (UU, LL) interference for unit real parts.
    With bh=True return BH alone (UU, LL), arrays of shape (n,).
    """
    E,Q2,x,t,phi=[v.ravel() for v in np.broadcast_arrays(*[np.asarray(z,float)
                                      for z in [E,Q2,x,t,phi]])]
    z=np.zeros_like(x)
    a=np.pi-phi
    y=Q2/(2*M*x*E)
    nu=E*y
    r=np.sqrt(1+4*x*x*M*M/Q2)
    kz=-(E+x*M)/r
    k=np.column_stack((E,np.sqrt(E**2-kz**2),z,kz))
    q1=np.column_stack((nu,z,z,-nu*r))
    p1=np.array([M,0.,0.,0.])
    w=nu+t/(2*M)
    c=(nu+(Q2+t)/(2*w))/(nu*r)
    s=np.sqrt(1-c*c)
    C,S=np.cos(a),np.sin(a)
    q2=w[:,None]*np.column_stack((z+1,-s*C,-s*S,-c))
    delta=q1-q2
    kp=k-q1
    p2=p1+delta
    p=p1+p2
    q=(q1+q2)*.5
    for vec,m2 in [(k,0.),(kp,0.),(q2,0.),(p2,M*M),(delta,t)]:
        np.testing.assert_allclose(dot(vec,vec),m2,atol=1e-10)
    # Plus photon polarizations. The phases coincide in the forward direction.
    eps1=np.array([0.,1.,-1j,0.])/np.sqrt(2)
    eps2=np.exp(-1j*a[:,None])*np.column_stack((z,c*C+1j*S,c*S-1j*C,-s))/np.sqrt(2)
    np.testing.assert_allclose(dot(q2,eps2),0.,atol=1e-10)

    # BH emission before/after scattering. The lepton propagator denominators
    # are combined outside the trace. Open indices label the BH current.
    u=k-q2
    v=k-delta
    v2,u2=dot(v,v),dot(u,u)
    b=(g@slash(v)[:,None]@slash(eps2)[:,None]*u2[:,None,None,None]
       +slash(eps2)[:,None]@slash(u)[:,None]@g*v2[:,None,None,None])
    lepton=slash(k)[:,None]@b@slash(kp)[:,None]@slash(eps1.conj())
    factor=(x*y**3/(2*Q2**3))[:,None]
    LU_lepton=tr(g5@lepton)*factor
    UL_lepton=tr(lepton)*factor

    # Elastic electromagnetic vertex and vector/axial Compton bilinears
    # after applying the on-shell Gordon identity. The target-spin projector
    # for Lambda=+1 uses the BKM/BMJ longitudinal rest-frame unit vector.
    tau=-t/(4*M*M)
    ge=(1-.24*tau)/(1+10.98*tau+12.82*tau**2+21.97*tau**3)
    gm=MU*(1+.12*tau)/(1+10.97*tau+18.86*tau**2+6.55*tau**3)
    F2=(gm-ge)/(1+tau)
    J=gm[:,None,None,None]*gamma-(p*F2[:,None])[:,:,None,None]*I/(2*M)
    spin=np.array([0.,0.,0.,1.])
    V=slash(q)/dot(q,p)[:,None,None]
    vertex=np.stack((V,V-I/(2*M),V@g5,
                 (dot(q,delta)/(2*M*dot(q,p)))[:,None,None]*g5),axis=1)
    hadron=(slash(p1)+M*I)@J@(slash(p2)+M*I)[:,None]
    def project(pol,lep):
        projected=tr((pol@hadron)[:,None]@vertex[:,:,None])/2
        return np.einsum('nhj,nj->nh',projected,lep)

    if bh:
        # Two transverse physical polarizations sum the unobserved final photon.
        # For each, the adjoint matrix is gamma^0 times dagger times gamma^0.
        def bh_piece(eps):
            em=(g@slash(v)[:,None]@slash(eps)[:,None]/v2[:,None,None,None]
                +slash(eps)[:,None]@slash(u)[:,None]@g/u2[:,None,None,None])
            adj=gamma[0]@np.swapaxes(em.conj(),-1,-2)@gamma[0]
            return (slash(k)[:,None]@em@slash(kp)[:,None])[:,:,None]@adj[:,None]
        bh_lepton=bh_piece(eps2)+bh_piece(eps2.conj())
        bh_hadron=hadron[:,:,None]@J[:,None]
        def bh_square(Lpol,Hpol):
            e=tr(Lpol@bh_lepton)/2
            h=tr(Hpol@bh_hadron)/2
            return np.einsum('nij,nij->n',e,h).real/t**2
        phase=NB*ALPHA**3*x*y*y/(8*np.pi*Q2**2*r)
        return phase*bh_square(I,I),phase*bh_square(g5,g5@slash(spin))

    # Include both photon helicities and twice the real part of the product.
    # Re(i z) = -Im(z) for the column with unit imaginary CFF.
    norm=NB*ALPHA**3/(8*np.pi*Q2**2*r*y*t*(u2*v2/Q2**2))
    if even:
        return (4*norm[:,None]*project(I,UL_lepton).real,
                4*norm[:,None]*project(g5@slash(spin),LU_lepton).real)
    return (-4*norm[:,None]*project(I,LU_lepton).imag,
            -4*norm[:,None]*project(g5@slash(spin),UL_lepton).imag)
