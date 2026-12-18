"""Linear nuisance CFF profiles for the angular beam-helicity measurements."""
from refit import *
import physical
from scipy.linalg import cho_factor,cho_solve
from helicity import response
import bmj

allrows=pick_train('rounded').copy().reset_index(drop=True)
def bmj_rows(table):
    frame=table.copy()
    frame[['iH','iE','iHt']]=bmj.full_response(frame.k,frame.q_squared,frame.x_b,frame.t,np.deg2rad(frame.phi_deg))[0]
    return frame
def grid(x,t,q):
    return np.column_stack((x,t,np.log(q/2.)))
kin=grid(o.xB,tt,o.Q2_GeV2)
def design9(u,ell=1.):
    # Smooth basis over three kinematic variables, with unit vector length per bin.
    centers=np.stack(np.meshgrid([.15,.30,.45,.60],[-.15,-.50,-.85,-1.20],[0.,.95],indexing='ij'),-1).reshape(-1,3)
    scale=np.array([.165,.45,.95])*ell
    z=np.exp(-.5*np.sum(((np.asarray(u)[:,None]-centers[None])/scale)**2,axis=2))
    return z/np.linalg.norm(z,axis=1)[:,None]
# free Gaussian amplitudes: (scale of E, scale of Htilde, profile slope, power, angular sample, length multiplier)
settings=dict(both=(2.,2.,2.,3,'full',1.),axial=(0.,2.,2.,3,'full',1.),pauli=(2.,0.,2.,3,'full',1.),
              hold=(2.,2.,2.,3,'held',1.),profile=(2.,2.,1.,2,'full',1.),wide=(4.,4.,2.,3,'full',1.),
              short=(2.,2.,2.,3,'full',.6),narrow=(1.,1.,2.,3,'full',1.),onlyH=(0.,0.,2.,3,'full',1.))
def col(x):return x.to_numpy()
class Profile:
    def __init__(self,tag,extra=None,legacy=False):
        self.tag=tag
        self.se,self.sa,self.b,self.n,self.mode,self.ell=settings[tag]
        d=allrows.copy() if legacy else bmj_rows(allrows)
        self.use=~d.experiment.str.contains('E12').values if self.mode=='held' else np.ones(len(d),bool)
        d=d.loc[self.use]
        self.obs=d
        self.idx=np.unique(d.i)
        self.nobs=len(self.idx)+160
        self.X=design9(kin,self.ell)
        self.j=len(self.X[0])
        self.XE=self.X*self.se
        self.XA=self.X*self.sa
        i=d.i.values
        self.WH=col(d.iH/d.xsec_diff_err)
        self.WY=col(d.xsec_diff/d.xsec_diff_err)
        self.Z=np.c_[self.XE[i]*col(d.iE/d.xsec_diff_err)[:,None],self.XA[i]*col(d.iHt/d.xsec_diff_err)[:,None]]
        self.i=i
        self.zz=self.Z.T@self.Z+np.eye(self.Z.shape[1])
        self.zd=self.Z.T@self.WY
        self.hz=np.zeros((160,2*self.j))
        np.add.at(self.hz,i,self.WH[:,None]*self.Z)
        self.hh=np.diag(np.bincount(i,self.WH**2,minlength=160))
        self.hd=np.bincount(i,self.WH*self.WY,minlength=160)
        self.extra=extra
        if extra is not None:
            C,D,v=extra
            self.zz+=D.T@D;self.zd+=D.T@v
            self.hz+=C.T@D;self.hh+=C.T@C;self.hd+=C.T@v
        self.ch=cho_factor(self.zz)
        self.mat=self.hh-self.hz@cho_solve(self.ch,self.hz.T)
        self.mat=.5*(self.mat+self.mat.T)
        self.lin=self.hd-self.hz@cho_solve(self.ch,self.zd)
        self.center=np.zeros(160)
        ii=np.ix_(self.idx,self.idx)
        self.center[self.idx]=np.linalg.solve(self.mat[ii],self.lin[self.idx])
        self.R=np.linalg.cholesky(self.mat[ii]).T
        self.root=np.zeros((len(self.idx),160))
        self.root[:,self.idx]=self.R
        self.rhs=self.root@self.center
    def conditional(self,im):
        z=cho_solve(self.ch,self.zd-self.hz.T@im)
        return z,self.XE@z[:self.j],self.XA@z[self.j:]
    def init(self,L,G,M):
        U=np.vstack([L[:,0]/s[:,None],self.root@L[:,1]])
        b=np.r_[(y-G[:,0])/s,self.rhs-self.root@G[:,1]]
        H=np.linalg.cholesky(U.T@U/len(U)+M[0]+np.eye(75)*1e-12)
        return qcqp(H.T,np.linalg.solve(H,U.T@b/len(U)),M,np.linalg.norm(h0))[0]
    def check(self):
        # Compare the profiled objective with the full angular sum including its penalty.
        def calc(im):
            z,e,t=self.conditional(im)
            dp=self.WH*im[self.i]+self.Z@z-self.WY
            val=dp@dp+z@z
            if self.extra is not None:
                U,A,b=self.extra;val+=np.linalg.norm(U@im+A@z-b)**2
            return val-np.linalg.norm(self.root@im-self.rhs)**2
        assert abs(calc(self.center)-calc(np.linspace(-1.5,4,160)))<1.e-6

class JointProblem(physical.SmoothProblem):
    def __init__(self,p):
        self.prof=p
        super().__init__(p.b,p.n,'real',0.,0.,order=32,strength=400.)
        self.N=p.nobs
        self.target[:,1]=p.center;self.weight[p.idx,1]=1.
        self.obj(self.start)
    def profiled_data(self,pred):
        r=(pred[:,0]-y)/s
        v=self.prof.root@pred[:,1]-self.prof.rhs
        return np.column_stack((r/s,self.prof.root.T@v)),(r@r+v@v)/self.prof.nobs,np.array([rms(r),rms(v)])
def run(tag,extra=None):
    physical.on(6)
    p=Profile(tag,extra,legacy=True)
    p.check()
    pb=JointProblem(p)
    check(pb)
    print('Starting',tag,pb.metrics,flush=True)
    t0=time.time()
    z=pb.start
    log=[]
    for j,(n,mu) in enumerate([(180,1e3),(160,1e4),(100,1e5),(90,6.e4),(60,5.e5)]):
        if j==3:pb.P=Penalty(28,13,np.union1d(t13,t79))
        pb.poly=mu
        def callback(x):
            log.append([pb.count,j,mu,*pb.metrics])
            if len(log)%80==0:print(tag,len(log),round(time.time()-t0,2),pb.metrics,flush=True)
        opt=minimize(pb.obj,z,jac=True,method='L-BFGS-B',callback=callback,options=dict(maxiter=n,ftol=1.e-13,gtol=1.e-8,maxcor=24))
        z=opt.x
        print(tag,j,opt.message,flush=True)
        np.savez(out/(tag+'_wide.npz'),**unpack(z))
    pd.DataFrame(log,columns=['evaluations','stage','mu','data_minus_floor','ridge','moment_RMS','Re_RMS','whitened_RMS']).to_csv(out/(tag+'_history.csv'),index=False)
if __name__=='__main__':run(sys.argv[1])
