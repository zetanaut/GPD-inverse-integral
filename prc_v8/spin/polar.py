"""Test predicted ratios of beam- and longitudinal target-spin asymmetries.
A common scale per angle is eliminated analytically in the two-dimensional residual.
"""
from solve import *
import target,bmj
pisano=pd.read_csv(data/'clas_table_v.csv')
sel=pisano.use_pair&(pisano.Q2>1.5)&(pisano.minus_t<=pisano.Q2*.25)
D=target.augment(pisano[sel].reset_index(drop=True))
assert len(D)==110
def aux(p,neighbors=4):
    # Evaluate all neighboring amplitudes at the *actual* t using the existing NLO operators.
    dx=(D.xB.values[:,None]-o.xB.values[None,first])/.035
    dq=(D.Q2.values[:,None]-o.Q2_GeV2.values[None,first])/.45
    r=np.hypot(dx,dq)
    nodes=r.argsort(axis=1)[:,:neighbors]
    weights=np.take_along_axis(r,nodes,axis=1)**-2
    weights/=weights.sum(1)[:,None]
    j=nodes.ravel();z=xxi[first][j];t=np.repeat(D.t,neighbors).values
    X=banks['nominal_x'][j]
    W=banks['nominal_weights'][j,1]
    M=matrix(X,z,t)-np.exp(p.b*t)[:,None,None,None]*matrix(X,z*0,t*0)
    L=np.einsum('bcy,bych->bch',W,M).reshape(len(D),neighbors,-1)
    G=(np.einsum('bcy,byc->b',W,dd(X,z[:,None],p.n,64))*np.exp(p.b*t)).reshape(len(D),neighbors)
    return L,G,weights
class Pairs:
    def __init__(self,p):
        self.p=p
        self.L,self.G,self.ww=aux(p)
        self.J=design9(grid(D.xB,D.t,D.Q2),p.ell)
        self.sel()
    def sel(self,mode='fullBMJ',nn=4,rho=0.,sample=None):
        p=self.p
        d=D if sample is None else sample
        if mode=='fullBMJ':d=bmj.enrich(d,3);mode=''
        weight=self.ww[:,:nn]/self.ww[:,:nn].sum(1)[:,None]
        H=np.einsum('bq,bqk->bk',weight,self.L[:,:nn])
        self.M=np.zeros((2,len(D),75+2*p.j));self.g=np.zeros((2,len(D)))
        Y=np.einsum('bq,bq->b',weight,self.G[:,:nn])
        for m,key in enumerate(['LU_',mode+'UL_']):
            self.M[m]=np.c_[H*col(d[key+'H'])[:,None],self.J*(p.se*col(d[key+'E']))[:,None],self.J*(p.sa*col(d[key+'Ht']))[:,None]]
            self.g[m]=Y*col(d[key+'H'])
        # Cholesky-whiten with an optional statistical-correlation stress test.
        a=col(d.sigma_LU);b=col(d.sigma_UL)
        c=rho*col(d.stat_LU)*col(d.stat_UL)/a
        f=np.sqrt(b*b-c*c)
        self.y0=col(d.LU)/a
        self.y1=(col(d.UL)-c*self.y0)/f
        self.M[0]/=a[:,None];self.M[1]=(self.M[1]-c[:,None]*self.M[0])/f[:,None]
        self.g[0]/=a;self.g[1]=(self.g[1]-c*self.g[0])/f
    def evaluate(self,x):
        l,u=self.M@x+self.g
        den=np.hypot(l,u)
        dot=self.y0*l+self.y1*u
        r=(l*self.y1-u*self.y0)/den
        J=(u[:,None]*self.M[0]-l[:,None]*self.M[1])*(dot/den**3)[:,None]
        neg=dot<0
        r[neg]=np.hypot(self.y0,self.y1)[neg]
        J[neg]=0.
        return r,J,neg
def load_model(tag):
    physical.on(6)
    with np.load(out/(tag+'_model.npz')) as dat:
        z=dat['coefficients'];use({k:dat[k] for k in dat if k!='coefficients'})
    h=np.c_[state['output.weight'],state['output.bias']].ravel()
    return np.r_[h,z]
def score_target(tag,source=None):
    x=load_model(tag)
    p=Profile(source or tag)
    pair=Pairs(p)
    y=D.copy();summary=dict(case=tag)
    for name,kw in [('primary',{}),('nearest',dict(nn=1)),('BM10',dict(mode='')),('leadingUL',dict(mode='one_')),('corr_neg',dict(rho=-.3)),('corr_pos',dict(rho=.3))]:
        pair.sel(**kw)
        r,J,neg=pair.evaluate(x)
        summary[name]=rms(r)
        if name=='primary':summary['boundary']=sum(neg)
        y[name+'_resid']=r
        e=np.random.default_rng(19).normal(size=x.shape)
        diff=(pair.evaluate(x+1e-6*e)[0]-pair.evaluate(x-1e-6*e)[0])/(2e-6)
        assert max(abs(diff-J@e))<1e-4
    y.to_csv(out/(tag+'_target.csv'),index=False)
    pd.DataFrame([summary]).to_csv(out/(tag+'_pair_metrics.csv'),index=False)
    print(tag,summary,flush=True)
    return summary
if __name__=='__main__':
    for tag in sys.argv[1:]:score_target(tag)
