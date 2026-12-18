"""Shape sensitivity and optimization controls for the joint fit.
The positivity-inspired term is a modeling assumption in MSbar at NLO."""
import model,refit
from refit import *
from helicity import M as mass
# Decrease the freely varying residual as (1-x^2)^POWER. DD remains intact.
_base=model.features
POWER=4
def tapered(x,xi,t):
    return tuple(f*((1-x*x)**(POWER-2))[...,None] for f in _base(x,xi,t))
class SmoothLayer(refit.Layer):
    def __init__(self,x,xi,t):
        super().__init__(x,xi,t)
        self.env*=((1-x*x)**(POWER-2))
def on(power=4):
    global POWER
    POWER=power
    model.features=tapered
    refit.Layer=SmoothLayer
def off():
    model.features=_base
    refit.Layer=SmoothLayer.__bases__[0]
J=np.array([[1/3,2/3,0],[2/3,-2/3,0],[0.,0.,1.]])
def overlap(x,xi,t):
    """Loose forward scales for U, D+S and Hg. The two quark inequalities
    follow by triangle and Cauchy-Schwarz from the single-flavor inequalities."""
    z=xi[:,None]
    r=1+4*mass**2*z**2/(t[:,None]*(1-z*z))
    valid=(r>0)&(x>z+1.e-9)&(x<1-1.e-9)
    X=np.where(valid,x,(1+z)*.5)
    q1=pdf_channels((X+z)/(1+z))@J.T
    q2=pdf_channels((X-z)/(1-z))@J.T
    lim=np.sqrt(q1*q2/np.where(valid,r,1.)[...,None])
    lim[:,:,:2]/=np.sqrt(1-z*z)[...,None]
    lim[~valid]=np.inf
    return lim,valid
class SmoothProblem(Problem):
    def __init__(self,*args,strength=30.,**kwargs):
        super().__init__(*args,**kwargs)
        self.bound,self.mask=overlap(self.layer.x,xxi,tt)
        self.Nbound=3*self.mask.sum()
        self.FDD=self.exp*dd(self.layer.x,xxi[:,None],self.n,64)
        self.strength=strength
        self.dw=self.W-banks['reference_weights'][ib]
        assert np.array_equal(banks['reference_x'],banks['nominal_x'])
        self.obj(self.start)
    def extra(self,fields):
        if not hasattr(self,'mask'):return 0.,0.
        F=fields+self.FDD
        ratios=(F@J.T)/self.bound
        excess=ratios-np.clip(ratios,-.9,.9)
        u=self.strength/self.Nbound
        val=u*np.sum(excess**2)
        deriv=2*u*((excess/self.bound)@J)
        # Discourage neural structure narrower than the two numerical rules resolve.
        diff=np.einsum('bacy,byc->ba',self.dw,F)
        c=.2/(1.e-4**2*diff.size)
        val+=c*np.sum(diff*diff)
        deriv+=2*c*np.einsum('ba,bacy->byc',diff,self.dw)
        return val,deriv
if __name__=='__main__':
    tag=sys.argv[1]
    on(6 if tag.startswith("p6") else 4)
    mode=sys.argv[2] if len(sys.argv)>2 else 'B'
    alpha=float(sys.argv[3]) if len(sys.argv)>3 else 0.
    B=float(sys.argv[4]) if len(sys.argv)>4 else 2.
    n=int(sys.argv[5]) if len(sys.argv)>5 else 3
    strength=float(sys.argv[6]) if len(sys.argv)>6 else 30.
    pb=SmoothProblem(B,n,mode,alpha,0.,order=32,strength=strength)
    print(tag,'initial',pb.metrics,flush=True)
    check(pb)
    train(pb,tag)
