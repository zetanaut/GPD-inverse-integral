from joint import *
import validate
from scipy.linalg import cholesky,solve_triangular
def quadratic(order=112):
    # Gram matrix per t and over independent skewness points.
    u,w=gauss(order);xi=np.linspace(.02,.98,41)
    z=np.r_[xi,.02+.96*(np.arange(80)+.5)/80]
    X=np.broadcast_to(u,(len(z),len(u)))
    mats=[]
    for t in np.union1d(t13,t79):
        odd,even=physical.tapered(X,z,np.full_like(z,t))
        q=np.zeros((75,75))
        for m in (2,4,6,8):
            D=design(z,m);r=D[41:]@np.linalg.pinv(D[:41])
            for ch,h in [(0,odd),(2,even)]:
                v=2*w*u**(m-1-(ch==2))
                scale=(m+1)*(m+3)*(m+5)/16 if ch==0 else (m-1)*(m+1)*(m+3)/16
                g=np.einsum('x,zxh->zh',v*scale,h)
                d=g[41:]-r@g[:41]
                sl=slice(25*ch,25*(ch+1))
                q[sl,sl]+=d.T@d/(80*12)
        q[25:50,25:50]=q[:25,:25]
        mats.append(q)
    return np.stack(mats)
def scale_constraints(n,b):
    grid=np.r_[np.linspace(.0003,.9997,155),.9999]
    X=xxi[:,None]+(1-xxi[:,None])*grid
    bound,valid=physical.overlap(X,xxi,tt)
    u=np.exp(b*tt[:,None,None])
    fixed=u*dd(X,xxi[:,None],n=n,order=64)
    C=matrix(X,xxi,tt)-u[...,None]*matrix(X,0*xxi,0*tt)
    J=physical.J
    # Linear constraints for U, D+S, Hg at each physical setting.
    return ((J[None,:,:,None]*C[valid][:,None,:,:])/bound[valid][:,:,None,None]).reshape(-1,75),((fixed[valid]@J.T)/bound[valid]).ravel()
class Solve:
    def __init__(self,tag,source=None,extra=None):
        physical.on(6)
        p=self.p=Profile(tag,extra)
        self.tag=tag
        p.check()
        self.source=source or tag
        with np.load(out/(self.source+'_wide.npz')) as u:use(u)
        self.original=state.copy()
        K,F,D=cff_matrix(n=p.n)
        L,G=maps(K,F,D,p.b)
        self.L=L
        self.G=G
        self.h0=h=np.c_[state['output.weight'],state['output.bias']].ravel()
        self.C,self.c0=scale_constraints(p.n,p.b)
        self.Q=quadratic(176)/(.00084**2)
        self.K1,self.G1=maps(*cff_matrix('reference',n=p.n),p.b)
        dr=(L-self.K1).reshape(-1,75)*1.e4
        goal=(self.G1-G).ravel()*1.e4
        self.rows=rows=np.vstack([L[:,0]/s[:,None],p.root@L[:,1]])
        self.target=target=np.r_[(y-G[:,0])/s,p.rhs-p.root@G[:,1]]
        self.V=V=.01*np.eye(75)+rows.T@rows/len(rows)+.2*(dr.T@dr)/len(dr)
        self.b0=.01*h+rows.T@target/len(rows)+.2*(dr.T@goal)/len(dr)
        self.W=solve_triangular(cholesky(V),np.eye(len(h)))
        self.Rcoef=L[:,0]/s[:,None]/len(rows)
        self.Dcoef=L[:,1]/len(rows)
    def fitted(self,w):
        st=self.original.copy()
        st['output.weight']=w.reshape(3,25)[:,:24]
        st['output.bias']=w.reshape(3,25)[:,24]
        return st
    def solve(self,ry=None,dy=None,prior=None,save=True):
        p=self.p
        rhs=self.b0.copy()
        extra=np.zeros(p.Z.shape[1])
        if ry is not None:rhs+=self.Rcoef.T@ry
        if dy is not None:
            extra+=p.Z.T@dy
            rhs+=self.Dcoef.T@np.bincount(p.i,p.WH*dy,minlength=160)
        if prior is not None:extra+=prior
        rhs-=self.Dcoef.T@(p.hz@cho_solve(p.ch,extra))
        h=np.linalg.solve(self.V,rhs)
        W=self.W;Q=self.Q;C=self.C
        z=np.zeros(len(h))
        active=[]
        for k in range(45):
            w=h+W@z
            violation=np.abs(C@w+self.c0)-.97
            mr=w@Q@w
            if max(violation)<1.e-7 and max(mr)<1.000001:break
            ids=np.flatnonzero(violation>0)
            active=sorted(set(active).union(ids[np.argsort(violation[ids])[-64:]]))
            A=C[active]@W;inter=C[active]@h+self.c0[active]
            cons=[{'type':'ineq','fun':lambda z:1-(h+W@z)@Q@(h+W@z),
                                'jac':lambda z:-2*((h+W@z)@Q)@W}]
            if len(active):cons+=[{'type':'ineq','fun':lambda z:np.r_[.97-A@z-inter,.97+A@z+inter],'jac':lambda z:np.vstack([-A,A])}]
            opt=minimize(lambda z:.5*z@z,z,jac=lambda z:z,method='SLSQP',constraints=cons,options={'ftol':2.e-11,'maxiter':450})
            z=opt.x
        else:raise RuntimeError('Infeasible projection')
        P=self.L@w+self.G
        z=cho_solve(p.ch,p.zd+extra-p.hz.T@P[:,1])
        if save:
            print(self.tag,'projection',k, float(np.max(mr)**.5*.00084),np.linalg.norm(w-self.h0),flush=True)
            np.savez(out/(self.tag+'_model.npz'),**self.fitted(w),coefficients=z)
        return w,P,z
def fields_at(p,h,x,inds):
    v=forward_fields(x,xxi[inds],tt[inds],h,True,p.n,p.b,64)
    return 2/9*(v[:,:,0]+v[:,:,1]),v[:,:,2]
anchors=[np.flatnonzero((abs(xxi-z)<.0005)&(abs(tt-t)<.0005)).item() for z,t in zip([.207,.222,.226,.332,.441,.442],[-.172,-.586,-.209,-.526,-.904,-1.328])]
def results(p,h,P,z,save=True):
    E=p.XE@z[:p.j];T=p.XA@z[p.j:]
    hp=fields_at(p,h,xxi[:,None],np.arange(len(o)))[0].ravel()
    tab=o.drop(columns='bank').copy()
    tab['ReH']=P[:,0];tab['ImH']=P[:,1];tab['ImE']=E;tab['ImHt']=T;tab['Hplus_xi_Q02']=hp
    tab['experiment']='none';tab['helicity_used']=False;tab.loc[p.idx,'helicity_used']=True
    d=bmj_rows(allrows)
    d['fit']=p.use
    d['calc']=P[d.i,1]*d.iH+E[d.i]*d.iE+T[d.i]*d.iHt
    d['resid']=(d.calc-d.xsec_diff)/d.xsec_diff_err
    metrics=dict(case=p.tag,Re_RMS=rms((P[:,0]-y)/s),positive_ImH=sum(P[:,1]>0),positive_cross=sum(hp>0),min_ImH=min(P[:,1]),max_ImH=max(P[:,1]),min_ImHt=min(T),max_ImHt=max(T),min_ImE=min(E),max_ImE=max(E),penalty=z@z,n_used=len(p.idx))
    for name,g in d.groupby('experiment'):
        key=name.split()[0]
        ii,u,e=responses(g);m=g.copy();m['xsec_diff']=g.calc
        _,pred,_=responses(m)
        proj=(pred-u)/e
        tab.loc[ii,'experiment']=name
        for label,val in [('data_eff',u),('sigma_eff',e),('pred_eff',pred),('pull_eff',proj)]:tab.loc[ii,label]=val
        for label in ['iE','iHt']:
            m['xsec_diff']=g[label]
            tab.loc[ii,'coefficient_'+label]=responses(m)[1]
        metrics[key+'_angular']=rms(g.resid)
        metrics[key+'_proj']=rms(proj)
        metrics[key+'_below']=np.count_nonzero(proj<0)
        metrics[key+'_avg']=proj.mean()
        metrics[key+'_chi2']=np.sum(g.resid**2)
        nn=tab.loc[ii]
        assert np.max(abs(nn.ImH+nn.coefficient_iE*nn.ImE+nn.coefficient_iHt*nn.ImHt-pred))<1e-10
    metrics['total_angular']=rms(d.resid)
    metrics['total_proj']=rms(tab.pull_eff.dropna())
    metrics['bad_Re']=sum(abs((P[:,0]-y)/s)>3)
    metrics['median_abs_ImE']=np.median(abs(E))
    metrics['median_abs_ImHt']=np.median(abs(T))
    print(p.tag,[(k,round(float(v),3)) for k,v in metrics.items() if k in ['Re_RMS','positive_ImH','min_ImH','total_proj','E12-06-114_proj','E12-06-114_below','median_abs_ImHt','median_abs_ImE']],flush=True)
    if save:
        tab.to_csv(out/(p.tag+'_CFF.csv'),index=False)
        d.to_csv(out/(p.tag+'_angular.csv'),index=False)
        x=np.broadcast_to(np.linspace(0.,1.,301),(6,301))
        H,hg=fields_at(p,h,x,anchors)
        pd.DataFrame(dict(x=x.ravel(),xi=np.repeat(xxi[anchors],301),t_GeV2=np.repeat(tt[anchors],301),Hplus=H.ravel(),Hg=hg.ravel())).to_csv(out/(p.tag+'_curves.csv'),index=False)
        metrics['min_six']=H[:,1:-1].min()
    return metrics
def replay(tag,save=True,verify=True):
    physical.on(6);p=Profile(tag)
    with np.load(out/(tag+'_model.npz')) as dat:
        z=dat['coefficients'];use({k:dat[k] for k in dat if k!='coefficients'})
    h=np.c_[state['output.weight'],state['output.bias']].ravel()
    def direct(which):
        x=banks[which+'_x'][ib]
        f=forward_fields(x,xxi,tt,h,True,p.n,p.b,80)
        return np.einsum('bacy,byc->ba',banks[which+'_weights'][ib],f)
    P=direct('nominal')
    q=results(p,h,P,z,save)
    if verify:
        R=direct('reference')
        q['max_operator_diff']=np.max(abs(P-R))
        q['moment79'],q['moment79_max'],q['worst_t']=validate.mdiag(state,t79,224,6)[1:]
        X=xxi[:,None]+(1.-xxi[:,None])*np.linspace(.0001,.9999,285)
        lim,valid=physical.overlap(X,xxi,tt)
        v=forward_fields(X,xxi,tt,h,True,p.n,p.b,64)
        q['max_ratio']=np.max(abs(v@physical.J.T)/lim)
        j=int(np.flatnonzero(o.Q2_GeV2==2)[0])
        def f(x):return forward_fields(x[None,:],xxi[j:j+1],tt[j:j+1],h,True,p.n,p.b,96)[0]
        q['check_Q0']=abs(validate.integrate(f,xxi[j],220).sum()-(P[j,0]+1j*P[j,1]))
        pd.DataFrame([q]).to_csv(out/(tag+'_metrics.csv'),index=False)
    return q
if __name__=='__main__':
    for tag in sys.argv[1:]:
        s1=Solve(tag);w,P,z=s1.solve()
        replay(tag)
