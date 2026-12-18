"""Forward-anchored FiLM extraction for the Jefferson Lab H(+) study.
Spacelike CFFs use the BMK convention throughout. q and g are input at 2 GeV^2.
"""
from pathlib import Path
from functools import lru_cache
import math, json
import numpy as np
import pandas as pd
from scipy.special import roots_legendre,beta
here=Path(__file__).resolve().parent
data=here/'inputs'
out=here/'results'
out.mkdir(exist_ok=True)
meta=json.loads((data/'setup.json').read_text())
o=pd.read_csv(data/'real.csv',float_precision='round_trip')
a=pd.read_csv(data/'helicity.csv',float_precision='round_trip')
a['i']=o.set_index('source_set').index.get_indexer(a.source_set)
assert len(o)==160 and (a.i>=0).all() and len(a)==1746
with np.load(data/'v7_network.npz',allow_pickle=False) as p:
 state={k:p[k] for k in p.files}
h0=np.c_[state['output.weight'],state['output.bias']].reshape(-1)
with np.load(data/'nlo.npz',allow_pickle=False) as p:
 banks={k:p[k] for k in p.files}
xxi=o.xi.to_numpy(); tt=o.t_GeV2.to_numpy();ib=o.bank.to_numpy()
y=o.ReH_source.to_numpy();s=o.sigma_reported.to_numpy()
t13=np.array(meta['t_nodes']);t79=np.unique(tt)
first=np.array([np.flatnonzero(ib==i)[0] for i in range(102)])
assert len(t79)==79 and np.all(xxi[first][ib]==xxi)
GJR=np.array([[.5889,.3444,3.7312,-.1740,17.997],[.2585,.2951,4.8682,-1.0552,26.536],[7.2847,1.2773,18.756,-6.3187,18.306],[.2295,-.1573,8.8819,.8704,8.2179],[1.3667,-.1050,3.3358,0.,0.]])
def pdf_channels(x):
    """Glück, Jimenez-Delgado, Reya, arXiv:0709.0614, Eq. 5 and Table 2.
    Standard NLO MSbar, nf=3, s=sbar=(ubar+dbar)/4."""
    x=np.asarray(x)
    uv,dv,delta,sea,g=[c*x**p*(1-x)**q*(1+r*np.sqrt(x)+z*x) for c,p,q,r,z in GJR]
    u=(uv+sea-delta)/x
    ds=(dv+1.5*sea+delta)/x
    return np.stack((u+ds,u-.5*ds,g),axis=-1)
def pdf_integrals():
    def integ(m):
        return np.array([c*(beta(p+m,q+1)+r*beta(p+m+.5,q+1)+z*beta(p+m+1,q+1)) for c,p,q,r,z in GJR])
    uv,dv,delta,sea,g=integ(1)
    U=uv+sea-delta;DS=dv+1.5*sea+delta
    return np.r_[integ(0)[:2],U+DS,g,U+DS+g,(4*U+DS)/9]
@lru_cache(None)
def gauss(k):
    u,w=roots_legendre(k)
    return (1+u)/2,w/2
def dd(x,xi,n=3,order=64):
    """Quark-odd and gluon-even Radyushkin double distributions at t=0.
    x>=0, xi>0. The opposite-beta pieces are combined before integration."""
    u,w=gauss(order)
    x,xi=np.broadcast_arrays(np.asarray(x),np.asarray(xi))
    shape=x.shape
    x=x.reshape(-1);xi=xi.reshape(-1)
    assert n>=1 and np.all((xi>0)&(xi<1)&(x>=0)&(x<=1))
    val=np.zeros((len(x),3))
    for left in range(0,len(x),768):
        sel=slice(left,left+768)
        xx=x[sel,None];z=xi[sel,None]
        lo=np.abs((xx-z)/np.where(xx>=z,1-z,1+z))
        hi=(xx+z)/(1+z)
        def one(start,stop,both):
            width=np.maximum(stop-start,0)
            b=start+width*u**4
            b=np.where(width==0,.5,b)
            gap=z*(1-b)
            up=np.maximum(1-((xx-b)/gap)**2,0)
            q=g=up**n
            if both:
                down=np.maximum(1-((xx+b)/gap)**2,0)
                q=4*xx*b/gap**2*sum(up**(n-j-1)*down**j for j in range(n))
                g=up**n+down**n
            fac=w*(4*width*u**3)/(gap*beta(.5,n+1))
            f=pdf_channels(b)
            return np.column_stack([(fac*(g if j==2 else q)*f[...,j]).sum(1) for j in range(3)])
        val[sel]=one(0,np.where(xx<z,lo,0),True)+one(lo,hi,False)
    return val.reshape(shape+(3,))
def features(x,xi,t):
    """Exact v7 hidden activations after odd/even projection, before linear readout."""
    x=np.asarray(x);xi=np.asarray(xi);t=np.asarray(t)
    assert x.ndim==2 and len(x)==xi.size==t.size
    def layer(u,k):return u@state[k+'.weight'].T+state[k+'.bias']
    z=np.c_[(xi**2-.18)/.18,(t-meta['t_mean'])/meta['t_std']]
    h=np.tanh(layer(np.concatenate((x,-x),1)[...,None],'input'))
    for j in range(2):
        p,q=np.split(layer(np.tanh(layer(z,f'conditioners.{j}.0')),f'conditioners.{j}.2'),2,axis=-1)
        h+=.5*np.tanh((1+p[:,None])*layer(h,f'blocks.{j}')+q[:,None])
    pos,neg=np.split(h,2,axis=1)
    f=np.concatenate((.5*(pos-neg),np.zeros(x.shape+(1,))),axis=-1)
    g=np.concatenate((.5*(pos+neg),np.ones(x.shape+(1,))),axis=-1)
    return tuple(e*((1-x*x)**2)[...,None] for e in (f,g))
def matrix(x,xi,t):
    odd,even=features(x,xi,t)
    return np.stack((odd,odd,even),axis=2)
def forward_fields(x,xi,t,h,anchor,n=3,B=2.,order=64):
    """F= N(x,xi,t) + exp(B*t)[DD(x,xi)-N(x,0,0)] for xi>0."""
    N=matrix(x,xi,t)
    read=h.reshape(3,25)
    val=np.einsum('bxch,ch->bxc',N,read)
    if anchor:
        a0=matrix(x,0*xi,0*t)
        if np.any(xi<0):
            raise ValueError("Use nonnegative skewness.")
        base=np.zeros_like(val)
        fwd=xi==0
        if np.any(fwd):
            if np.any(x[fwd]<=0):raise ValueError("Forward PDF requires x>0.")
            base[fwd]=pdf_channels(x[fwd])
        if np.any(~fwd):base[~fwd]=dd(x[~fwd],xi[~fwd,None],n,order)
        val+=np.exp(B*t[:,None,None])*(base-np.einsum('bxch,ch->bxc',a0,read))
    return val
def cff_matrix(which='nominal',n=3,order=64):
    x=banks[which+'_x']
    w=banks[which+'_weights']
    K=np.einsum('racy,rych->rach',w[ib],matrix(x[ib],xxi,tt)).reshape(len(o),2,-1)
    N0=np.einsum('racy,rych->rach',w,matrix(x,xxi[first]*0,tt[first]*0)).reshape(len(x),2,-1)
    DF=dd(x,xxi[first,None],n,order)
    D=np.einsum('racy,ryc->ra',w,DF)
    return K,N0[ib],D[ib]
def design(xi,m):return np.column_stack([(xi/.6)**(2*k) for k in range(m//2+1)])
def moments(tlist,order=64):
    """Return 75-square Gram matrices for the moment residuals in (12) and
    the additional midpoint check. The analytic DD and forward subtraction
    lie in the allowed polynomial subspaces and cancel out of the residuals."""
    xf=np.linspace(.02,.98,41);xd=.02+.96*(np.arange(80)+.5)/80
    z=np.r_[xf,xd];u,w=gauss(order)
    x=np.c_[z[:,None]*u,z[:,None]+(1-z[:,None])*u]
    wt=np.c_[z[:,None]*w,(1-z[:,None])*w]
    M=np.zeros((2,75,75))
    for t in tlist:
        feat=features(x,z,np.full_like(z,t))
        for spin in [2,4,6,8]:
            P=design(z,spin)@np.linalg.pinv(design(xf,spin))
            for c in [0,2]:
                p=spin-1-int(c==2)
                scale=16./((p+2)*(p+4)*(p+6)) if c==0 else 16./((p+1)*(p+3)*(p+5))
                f=np.einsum('bx,bxh->bh',2*wt*x**p,feat[int(c==2)])/scale
                d=f-P@f[:len(xf)]
                sl=slice(25*c,25*(c+1))
                for j,h in enumerate((d[:len(xf)],d[len(xf):])):
                    M[j,sl,sl]+=h.T@h/len(h)
    M[:,25:50,25:50]=M[:,:25,:25]
    return M/(12*len(tlist))
def responses(frame):
    """Sufficient statistics for helicity differences in H dominance."""
    ix=frame.i.to_numpy()
    w=1/frame.xsec_diff_err.to_numpy()**2
    k=frame.iH.to_numpy()
    v=np.bincount(ix,w*k**2,minlength=160)
    g=np.bincount(ix,w*k*frame.xsec_diff.to_numpy(),minlength=160)
    sel=v>0
    return np.where(sel)[0],g[sel]/v[sel],1/np.sqrt(v[sel])
def rms(z):return np.sqrt(np.mean(np.square(z)))
A=a[a.experiment.str.endswith('Hall A')];Bdata=a[a.experiment.str.endswith('Hall B')]
assert (len(A),len(Bdata),A.i.nunique(),Bdata.i.nunique())==(324,1422,15,78)
if __name__=='__main__':
    print('sum rules u,d,int xΣ, int Hg, total, H+ moment',pdf_integrals())
    print('PDF at .4',pdf_channels(.4))
    for name,d in [('Hall A',A),('Hall B',Bdata)]:
        i,v,e=responses(d);print(name, v.min(),v.max(),np.median(e),'positive',sum(v>0))
    for bname in ['nominal','reference']:
        k,f,b=cff_matrix(bname)
        print('replay',abs(k@h0-o[['ReH_v7','ImH_v7']].to_numpy()).max(axis=0),'DD',b.min(0),b.max(0))
        print('static DD Q0 cff',b[np.flatnonzero(o.Q2_GeV2==2)])
        np.savez(here/(bname+'.npz'),K=k,F=f,D=b)
    m=moments(t13)
    print('moment',np.sqrt(h0@m@h0))
    np.save(here/'M.npy',m)
