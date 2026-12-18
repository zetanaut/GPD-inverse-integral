"""Independent moments, quadrature cross-checks and a direct amplitude at Q²=2 GeV²."""
from model import *
from scipy.special import beta as B
def mdiag(state,tlist,order,power=2):
    xf=np.linspace(.02,.98,41);xd=.02+.96*(np.arange(80)+.5)/80
    z=np.r_[xf,xd];u,w=gauss(order)
    wts=[];J=[]
    for N in (2,4,6,8):
        J.append(design(z,N)@np.linalg.pinv(design(xf,N)))
        c1=2*w*u**(N-1)*(N+1)*(N+3)*(N+5)/16
        c2=2*w*u**(N-2)*(N-1)*(N+1)*(N+3)/16
        wts.append(np.stack([c1,c1,c2],axis=1))
    J=np.stack(J);wts=np.stack(wts)
    def lin(z,k):return z@state[k+'.weight'].T+state[k+'.bias']
    x=np.r_[u,-u]
    h=np.tanh(lin(x[:,None],'input'))
    env=.5*(1-u*u)**power
    bias=lin(h,'blocks.0')
    resid=[]
    for t in tlist:
        c=np.c_[(z**2-.18)/.18,(np.full(len(z),t)-meta['t_mean'])/meta['t_std']]
        h1=h
        for i in (0,1):
            cn='conditioners.'+str(i)
            g,b=np.split(lin(np.tanh(lin(c,cn+'.0')),cn+'.2'),2,axis=1)
            h1=h1+.5*np.tanh((1+g)[:,None,:]*(bias if i==0 else lin(h1,'blocks.1'))+b[:,None,:])
        p,n=np.split(lin(h1,'output'),2,axis=1)
        f=env[None,:,None]*(p+n*np.array([-1,-1,1]))
        ms=np.einsum('pxc,bxc->pbc',wts,f)
        resid.append(ms-np.einsum('pbf,pfc->pbc',J,ms[:,:len(xf)]))
    resid=np.stack(resid)
    r0=np.mean(resid[:,:,:41]**2,axis=(1,2,3))**.5
    r1=np.mean(resid[:,:,41:]**2,axis=(1,2,3))**.5
    return np.sqrt(np.mean(r0**2)),np.sqrt(np.mean(r1**2)),np.max(r1),tlist[np.argmax(r1)]
g=GJR
def moments_pdf(power):
 p = g[:,1];q=g[:,2]
 return g[:,0]*(B(p+power,q+1)+g[:,3]*B(p+power+.5,q+1)+g[:,4]*B(p+power+1,q+1))
def check_dd(n,xi,order):
 # independent comparison of Eq(5) and DD integrating over alpha,beta then x
 x,w=gauss(order)
 coords=np.c_[xi[:,None]*x,xi[:,None]+(1-xi[:,None])*x]
 weights=np.c_[xi[:,None]*w,(1-xi[:,None])*w]
 seg=dd(coords,xi[:,None],n=n,order=80)
 for j in range(2,9,2):
  nm=np.zeros((len(xi),3))
  for k in range(0,j,2):
   cf=B((k+1)/2,n+1)/B(.5,n+1)
   f=np.array([sum([math.comb(k,a)*(-1)**a*moments_pdf(j-k-1+a)[c] for a in range(k+1)]) for c in range(5)])
   uv,dv,dlt,sea,glu=f;qu=uv+sea-dlt;ds=dv+1.5*sea+dlt
   nm+=cf*xi[:,None]**k*np.array([(qu+ds)*math.comb(j-1,k),(qu-.5*ds)*math.comb(j-1,k),glu*math.comb(j-2,k)])
  num=np.sum(seg*weights[...,None]*coords[...,None]**(j-np.array([1,1,2])),axis=1)
  assert np.max(abs(num/nm-1))<1e-8
def kernels(z,xi):
 l=np.log((z+xi)/(2*xi))
 a=.35691594851514724
 return np.array([-1/(z+xi),a/(3*np.pi)/(z+xi)*(9-3*(z+xi)/(z-xi)*l-l**2),a/(8*np.pi)/(z*z-xi*xi)*(2*(z+3*xi)/(z-xi)*l-(z+xi)/(z-xi)*l**2)])
def full(z,xi):
 return kernels(z,xi)+kernels(-z,xi)*np.array([-1,-1,1])[:,None]
def integrate(model,xi,order):
 x,w=gauss(order)
 z=x+.08j*4*x*(1-x)
 dz=1+.08j*4*(1-2*x)
 C=np.sum(full(z,xi)*dz*w,axis=1)
 x=np.r_[xi*(1-x**3),xi+(1-xi)*x**3];w=np.r_[3*xi*w*(x[:len(w)]*0+gauss(order)[0]**2),3*(1-xi)*w*gauss(order)[0]**2]
 v=model(np.r_[xi,x]); hp=(v[:,0]+v[:,1])*2/9
 fg=np.array([hp,hp,v[:,2]*4/3])
 jump=np.sum(w*full(x+1e-26j,xi)*(fg[:,1:]-fg[:,0,None]),axis=1)
 return C*fg[:,0]+jump
