from polar import *
from scipy.optimize import minimize_scalar,brentq
def ratio(y,eps=0.,rho=0.,mode='',pos=True):
    l=col(y.LU_H+eps*y.LU_E);a=col(y.LU_Ht)
    u=col(y[mode+'UL_H']+eps*y[mode+'UL_E']);b=col(y[mode+'UL_Ht'])
    t=col(y.UL);q=col(y.LU)
    s=col(y.sigma_LU);f=col(y.sigma_UL)
    c=rho*col(y.stat_LU)*col(y.stat_UL)
    def objective(r):
        L=l+a*r;U=u+b*r
        val=(t*L-q*U)**2/((f*L)**2+(s*U)**2-2*c*U*L)
        dot=q*L*f*f+t*U*s*s-c*(q*U+t*L)
        if pos:val=np.where(dot>0,val,((q*f)**2+(t*s)**2-2*c*q*t)/(s*s*f*f-c*c))
        return sum(val)
    op=minimize_scalar(objective,method='bounded',bounds=(-1.,2.))
    f0=lambda v:objective(v)-op.fun-1.
    return dict(n=len(y),r=op.x,lo=brentq(f0,-1,op.x),hi=brentq(f0,op.x,3),chi=op.fun,null=objective(0.),fixed=objective(.5))
if __name__=='__main__':
    base=D.copy()
    D=bmj.enrich(D,3)
    tt={}
    for name,pars in [('combined',{}),('Epos',{'eps':1.}),('Eneg',{'eps':-1.}),('stat_corr_pos',{'rho':.3}),('stat_corr_neg',{'rho':-.3}),('UL_one',{'mode':'one_'}),('signed',{'pos':False})]:
        tt[name]=ratio(D,**pars)
    tt['BM10']=ratio(base)
    tt['small_t']=ratio(D[D.minus_t<.3]);tt['larger_t']=ratio(D[D.minus_t>=.3])
    df=pd.DataFrame(tt).T;df.to_csv(out/'paired_ratios.csv')
    print(df.round(4).to_string())
