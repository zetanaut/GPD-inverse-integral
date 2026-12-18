"""Full FiLM fit. Pure NumPy reverse mode, L-BFGS continuation.
Run with OPENBLAS_NUM_THREADS=1.
"""
from trial import *
from scipy.optimize import minimize
import time,sys
names=list(state)
def flatten(st):
    return np.concatenate([st[k].reshape(-1) for k in names])
def unpack(theta):
    ans={};i=0
    for k in names:
        w=state[k];ans[k]=theta[i:i+w.size].reshape(w.shape);i+=w.size
    assert i==len(theta)==3867
    return ans
def use(st):
    for k in st:state[k]=st[k].copy()
class Layer:
    def __init__(self,x,xi,t):
        self.x=np.array(x)
        self.X=np.concatenate([x,-x],1).reshape(-1,1)
        self.z=np.c_[(xi**2-.18)/.18,(t-meta['t_mean'])/meta['t_std']]
        self.pair=np.array([-1.,-1.,1.]);self.env=.5*(1-x*x)**2
        self.b=len(xi);self.n=x.shape[1]
    def forward(self,w):
        def lin(z,key):return z@w[key+'.weight'].T+w[key+'.bias']
        self.h=[np.tanh(lin(self.X,'input'))]
        self.sc=[]
        for j in range(2):
            cn='conditioners.'+str(j)
            c=np.tanh(lin(self.z,cn+'.0'))
            g,b=np.split(lin(c,cn+'.2'),2,axis=-1)
            g=(1+g)[:,None,:]
            u=lin(self.h[-1],'blocks.'+str(j)).reshape(self.b,-1,24)
            l=np.tanh(g*u+b[:,None,:])
            self.sc.append((c,g,u,l))
            self.h.append(self.h[-1]+.5*l.reshape(-1,24))
        p,n=np.split(lin(self.h[-1],'output').reshape(self.b,-1,3),2,axis=1)
        return self.env[:,:,None]*(p+n*self.pair)
    def grad(self,w,d,out):
        def back(g,z,key):
            out[key+'.weight']+=g.T@z
            out[key+'.bias']+=g.sum(0)
            return g@w[key+'.weight']
        f=self.env[:,:,None]*d
        r=np.concatenate([f,f*self.pair],axis=1).reshape(-1,3)
        dh=back(r,self.h[-1],'output')
        for j in (1,0):
            c,g,u,l=self.sc[j]
            dl=.5*dh.reshape(l.shape)*(1-l*l)
            dc=np.c_[np.einsum('bnf,bnf->bf',dl,u),dl.sum(1)]
            cn='conditioners.'+str(j)
            back(back(dc,c,cn+'.2')*(1-c*c),self.z,cn+'.0')
            dh+=back((dl*g).reshape(-1,24),self.h[j],'blocks.'+str(j))
        back(dh*(1-self.h[0]**2),self.X,'input')
class Penalty:
    def __init__(self,order=28,nz=41,tlist=t13):
        self.nz=nz;self.nt=len(tlist)
        xi=np.linspace(.02,.98,nz);u,w=gauss(order)
        # Quadrature on [0,1] for the smooth neural contribution only.
        self.layer=Layer(np.broadcast_to(u,(len(tlist)*len(xi),order)),np.tile(xi,len(tlist)),np.repeat(tlist,nz))
        self.W=np.empty((order,3,4));self.P=np.empty((4,nz,nz))
        for j,m in enumerate([2,4,6,8]):
            X=design(xi,m)
            self.P[j]=np.eye(nz)-X@np.linalg.pinv(X)
            self.W[:,:2,j]=(2*w*u**(m-1)*(m+1)*(m+3)*(m+5)/16)[:,None]
            self.W[:,2,j]=2*w*u**(m-2)*(m-1)*(m+1)*(m+3)/16
    def value(self,w,grad):
        f=self.layer.forward(w)
        M=np.einsum('bxc,xcp->bcp',f,self.W).reshape(self.nt,self.nz,3,4)
        res=np.einsum('pij,tjcp->ticp',self.P,M)
        loss=np.mean(res**2)
        d=np.einsum('bcp,xcp->bxc',res.reshape(-1,3,4),self.W)
        self.layer.grad(w,d*(2/res.size),grad)
        return loss
def pick_train(mode):
    if mode in ['invariants','rounded']:
        from helicity import response
        g=pd.read_csv(data/'nearby.csv',float_precision='round_trip')
        if mode=='invariants':g=g[g.experiment.str.startswith('E00-110')].copy()
        g['i']=o.set_index('source_set').index.get_indexer(g.source_set)
        assert (len(g),g.i.nunique())==((468,20) if mode=='invariants' else (1545,65)) and g.i.min()>=0 and not set(g.i).intersection(a.i)
        assert np.all(abs(g[['q_squared','x_b','t']].values-o.iloc[g.i][['Q2_GeV2','xB','t_GeV2']].values)<(1.e-10 if mode=='invariants' else [.00501,1.e-10,.00011]))
        g[['iH','iE','iHt']]=response(g.k,g.q_squared,g.x_b,g.t,np.deg2rad(g.phi_deg))
        return pd.concat([a,g],ignore_index=True)
    if mode=='real':return None
    if mode=='all':return a
    if mode=='A':return A
    if mode=='B':return Bdata
    if mode=='Bsplit':
        v=np.unique(Bdata.x_b[Bdata.x_b.between(.27,.34)])
        return Bdata[~Bdata.x_b.isin(v)].copy()
    raise ValueError(mode)
class Problem:
    def __init__(self,B=2.,n=3,mode='B',alpha=0.,delta=0.,order=28):
        self.mode=mode;self.B=B;self.n=n
        d=pick_train(mode)
        self.orig=flatten(state)
        self.m=moments(t13,48)
        k,f,dd0=cff_matrix(n=n)
        L,G=maps(k,f,dd0,B)
        self.G=G
        self.raw=d
        self.alpha=alpha;self.delta=delta
        self.target=np.zeros((len(o),2));self.target[:,0]=y
        self.weight=np.zeros_like(self.target);self.weight[:,0]=1/s
        if d is not None:
            d=d.copy()
            d['iH']=d.iH+alpha*d.iHt+delta*d.iE
            self.idx,val,err=responses(d)
            self.target[self.idx,1]=val
            self.weight[self.idx,1]=1/err
        self.N=np.count_nonzero(self.weight)
        if hasattr(self,'prof'):init=self.prof.init(L,G,self.m)
        else:init,du=fit(L,G,self.m,self.raw,1.,alpha,delta)
        self.init=init
        # Common output-layer initialization, trained on this branch only.
        tmp=unpack(self.orig.copy())
        tmp['output.weight']=init.reshape(3,25)[:,:24];tmp['output.bias']=init.reshape(3,25)[:,24]
        self.start=flatten(tmp)
        self.exp=np.exp(tt[:,None,None]*B)
        X=banks['nominal_x']
        self.W=banks['nominal_weights'][ib]
        self.layer=Layer(X[ib],xxi,tt)
        self.forward=Layer(X,0*xxi[first],0*tt[first])
        self.P=Penalty(order)
        self.poly=2.e4;self.decay=.003
        self.count=0
        self.obj(self.start)
        assert np.max(abs(self.pred-L@init-G))<1e-9
    def extra(self,fields):return 0.,0.
    def obj(self,z):
        w=unpack(z);grad={k:np.zeros_like(v) for k,v in w.items()}
        f=self.layer.forward(w)-self.exp*self.forward.forward(w)[ib]
        pred=np.einsum('bacy,byc->ba',self.W,f)+self.G
        self.pred=pred
        if hasattr(self,'prof'):
            gdata,loss,rm=self.profiled_data(pred)
            d=np.einsum('bacy,ba->byc',self.W,2*gdata/self.prof.nobs)
        else:
            res=self.weight*(pred-self.target)
            loss=np.sum(res**2)/self.N
            d=np.einsum('bacy,ba->byc',self.W,2*res*self.weight/self.N)
            rm=(rms(res[:,0]),rms(res[self.weight[:,1]!=0,1]) if self.N>160 else 0.)
        val,de=self.extra(f)
        d+=de
        self.layer.grad(w,d,grad)
        d0=np.zeros((len(first),f.shape[1],3))
        np.add.at(d0,ib,-d*self.exp)
        self.forward.grad(w,d0,grad)
        g={k:np.zeros_like(v) for k,v in w.items()}
        m=self.P.value(w,g)
        reg=self.decay*np.sum((z-self.start)**2)
        g=flatten(grad)+self.poly*flatten(g)+2*self.decay*(z-self.start)
        self.metrics=np.array([loss,reg,np.sqrt(m),*rm])
        self.count+=1
        return loss+self.poly*m+reg+val,g
def check(pb):
    rng=np.random.default_rng(8)
    z=pb.start+rng.normal(size=len(pb.start))*.005
    loss,g=pb.obj(z)
    for k in range(3):
        e=rng.normal(size=len(z));e/=np.linalg.norm(e)
        t=1e-5
        fd=(pb.obj(z+t*e)[0]-pb.obj(z-t*e)[0])/(2*t)
        assert abs(fd-e@g)<1.e-6*(1+abs(fd)),(fd,e@g)
        print('gradient',fd,e@g,flush=True)
def train(pb,tag,steps=(180,160,100),initial=None):
    z=pb.start.copy() if initial is None else initial.copy()
    trace=[];t0=time.time()
    for j,(nstep,mu) in enumerate(zip(steps,[1.e3,1.e4,1.e5])):
        pb.poly=mu
        def cb(z):
            trace.append([pb.count,mu,*pb.metrics])
            if len(trace)%40==0:print('step',len(trace),'elapsed',round(time.time()-t0,1),'metrics',pb.metrics,flush=True)
        r=minimize(pb.obj,z,jac=True,method='L-BFGS-B',callback=cb,options=dict(maxiter=nstep,ftol=1.e-13,maxcor=24,gtol=1.e-8))
        z=r.x
        np.savez(out/(tag+'_stage'+str(j)+'.npz'),**unpack(z))
        print('stage',j,r.message,r.nfev,pb.metrics,flush=True)
    pd.DataFrame(trace,columns=['evaluations','mu','objective_data','ridge','moment_rms','real_rms','projected_helicity_rms']).to_csv(out/(tag+'_history.csv'),index=False)
    return z
if __name__=='__main__':
    tag=sys.argv[1] if len(sys.argv)>1 else 'B'
    B=float(sys.argv[2]) if len(sys.argv)>2 else 2.
    n=int(sys.argv[3]) if len(sys.argv)>3 else 3
    mode=sys.argv[4] if len(sys.argv)>4 else tag
    alpha=float(sys.argv[5]) if len(sys.argv)>5 else 0.
    delta=float(sys.argv[6]) if len(sys.argv)>6 else 0.
    pb=Problem(B,n,mode,alpha,delta)
    print(tag,'initial',pb.metrics,flush=True)
    check(pb)
    train(pb,tag)
