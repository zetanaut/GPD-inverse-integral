"""Add the paired spin observations to the constrained GPD readout.
The complex NLO map remains tied to one GPD. The extra CFFs are nuisance functions.
"""
from polar import *
def squash(tag):
    if tag.startswith('spin_'):return tag[5:]
    return tag
class JointReadout(Solve):
    def __init__(self,branch='both',source=None):
        super().__init__(branch,source)
        p=self.p
        self.pair=Pairs(p)
        # Block decomposition of the joint quadratic. Its Schur complement is the
        # profiled readout objective previously assembled by Solve.
        self.B=self.L[:,1].T@p.hz
        self.zrhs=p.zd-p.hz.T@self.G[:,1]
        self.A=p.nobs*self.V+self.B@cho_solve(p.ch,self.B.T)
        self.f=p.nobs*self.b0+self.B@cho_solve(p.ch,self.zrhs)
        self.full=np.block([[self.A,self.B],[self.B.T,p.zz]])
        self.b=np.r_[self.f,self.zrhs]
        self.originalw=load_model(branch) if source is None else None
        self.active=[]
        self.weights=np.c_[self.L[p.i,1]*p.WH[:,None],p.Z]
        self.reweights=self.L[:,0]/s[:,None]
    def resample(self,seed):
        self.pair.sel()
        self.b=np.r_[self.f,self.zrhs]
        d=D.copy()
        rng=np.random.default_rng(seed)
        self.b[:75]+=self.reweights.T@rng.normal(size=len(y))
        self.b+=self.weights.T@rng.normal(size=len(self.weights))
        d.LU=d.LU+d.sigma_LU*rng.normal(size=len(d))
        d.UL=d.UL+d.sigma_UL*rng.normal(size=len(d))
        self.pair.sel(sample=d)
    def objective(self,x):
        r=self.pair.evaluate(x)[0]
        return r@r + x@(self.full@x-2*self.b)
    def refine(self,x0=None,maxstep=35):
        x=self.originalw.copy() if x0 is None else x0.copy()
        log=[]
        for k in range(maxstep):
            r,J,neg=self.pair.evaluate(x)
            H=self.full+J.T@J
            rhs=self.b+J.T@(J@x-r)
            G=H[:75,75:];chol=cho_factor(H[75:,75:])
            self.V=H[:75,:75]-G@cho_solve(chol,G.T)
            self.b0=rhs[:75]-G@cho_solve(chol,rhs[75:])
            self.W=solve_triangular(cholesky(self.V),np.eye(75))
            h=self.solve(save=False)[0]
            z=cho_solve(chol,rhs[75:]-G.T@h)
            step=np.r_[h,z]-x
            f=self.objective(x)
            fac=1.
            for j in range(24):
                y1=x+fac*step
                if self.objective(y1)-f<1.e-9:break
                fac*=.5
            log.append((k,f,rms(r),np.linalg.norm(step),fac))
            x=y1
            if abs(f-self.objective(x))<1.e-7:break
        assert self.objective(x)<=log[0][1]+1e-6
        return x,np.array(log)
    def write(self,x,tag):
        np.savez(out/(tag+'_model.npz'),**self.fitted(x[:75]),coefficients=x[75:])
def joint_score(tag,verify=True):
    source=squash(tag)
    settings[tag]=settings[source]
    q=replay(tag,verify=verify)
    a=score_target(tag,source)
    return q,a
def standard(branch):
    tag='spin_'+branch
    m=JointReadout(branch)
    x,log=m.refine()
    pd.DataFrame(log,columns=['step','objective_minus_constant','pair_rms','step_norm','scale']).to_csv(out/(tag+'_history.csv'),index=False)
    print(tag,len(log),log[-1],flush=True)
    m.write(x,tag)
    joint_score(tag)
if __name__=='__main__':
    for branch in sys.argv[1:]:standard(branch)
