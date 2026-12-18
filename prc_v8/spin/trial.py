from model import *
from scipy.optimize import minimize,least_squares
from scipy.linalg import solve
def qcqp(L,b,M,radius):
    # minimize ||Lw-b||^2, subject to two ellipsoids. Work in two dual coordinates.
    Q=L.T@L
    C=np.array([1.e6*M[1],np.eye(75)/radius**2])
    rhs=L.T@b
    def weight(z):
        return solve(Q+np.einsum('i,ijk->jk',z,C),rhs,assume_a='pos')
    def slack(h):
        return 1-h@C@h
    def dual(z):
        h=weight(z)
        return rhs@h+z.sum(),slack(h)
    opt=minimize(dual,[.05,.1],method='L-BFGS-B',jac=True,bounds=[(1.e-10,None)]*2,
                 options={'ftol':1.e-14,'gtol':1.e-9,'maxiter':300,'maxls':80})
    lm=opt.x;active=lm>1.e-8
    if active.any():
        def test(z):
            zz=lm.copy();zz[active]=np.exp(z)
            return slack(weight(zz))[active]
        r=least_squares(test,np.log(lm[active]),max_nfev=200,ftol=1e-12,xtol=1e-12,gtol=1e-12)
        lm[active]=np.exp(r.x)
    h=weight(lm)
    assert min(slack(h))>-1e-6 and np.max(abs(lm*slack(h)))<1e-5,(lm,slack(h))
    return h,lm
def maps(K,F,D,B):
    if B is None:return K,np.zeros_like(D)
    s0=np.exp(B*tt[:,None])
    return K-s0[:,:,None]*F,s0*D
def fit(L,G,M,train=Bdata,cap=1.,alpha=0.,delta=0.):
    U=(L[:,0]/s[:,None]);b=(y-G[:,0])/s
    if train is not None:
        d=train.copy()
        d['iH']=d.iH+alpha*d.iHt+delta*d.iE
        ix,v,err=responses(d)
        U=np.vstack([U,L[ix,1]/err[:,None]])
        b=np.r_[b,(v-G[ix,1])/err]
    H=np.linalg.cholesky(U.T@U/len(U)+M[0]+np.eye(75)*1e-12)
    return qcqp(H.T,np.linalg.solve(H,U.T@b/len(U)),M,np.linalg.norm(h0)*cap)
def summary(p,h,M,alpha=0.,delta=0.):
    r,im=p.T
    z={'Re_RMS':rms((r-y)/s)}
    for name,d in [('B',Bdata),('A',A)]:
        f=d.copy()
        f['iH']=f.iH+alpha*f.iHt+delta*f.iE
        ix,v,err=responses(f)
        z[name+'_proj']=rms((im[ix]-v)/err)
        z[name+'_RMS']=rms((im[f.i]*f.iH-f.xsec_diff)/f.xsec_diff_err)
    return {**z,'n_positive':int((im>0).sum()),'Im_example':im[6],'min_Im':im.min(),'max_Im':im.max(),'M_midpoint':np.sqrt(h@M[1]@h),'norm':np.linalg.norm(h)}
if __name__=='__main__':
    K,F,D=[np.load(here/'nominal.npz')[k] for k in ['K','F','D']]
    M=np.load(here/'M.npy')
    tab=[{'name':'v7',**summary(K@h0,h0,M)}]
    for B in [None,1.,2.,3.]:
        L,G=maps(K,F,D,B)
        if B:tab.append({'name':f'DD {B}',**summary(G,0*h0,M)})
        for name,t in [('R',None),('RB',Bdata),('RA',A),('RAB',a)]:
            for cap in ([1.,2.,4.] if name=='RB' else [1.]):
                h,lm=fit(L,G,M,train=t,cap=cap)
                tab.append({'name':f'{name} {B} {cap}',**summary(L@h+G,h,M)})
    print(pd.DataFrame(tab).round(4).to_string(index=False))
