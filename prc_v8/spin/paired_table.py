"""Create the beam and longitudinal-target comparison at the actual spin kinematics."""
from combine import *

def export():
    x=load_model('spin_both')
    p=Profile('both')
    a=Pairs(p)
    d=bmj.enrich(D,3)
    h=np.sum((a.L@x[:75]+a.G)*a.ww,axis=1)
    e=a.J@x[75:75+p.j]*p.se
    ht=a.J@x[75+p.j:]*p.sa
    t=d[['page','Q2','xB','t','E','phi_deg','LU','sigma_LU','UL','sigma_UL']].copy()
    t['ImH_interpolated']=h
    t['ImE']=e
    t['ImHt']=ht
    for k in ['LU','UL']:
        t['n_'+k]=d[k+'_H']*h+d[k+'_E']*e+d[k+'_Ht']*ht
    l=t.n_LU/t.sigma_LU
    u=t.n_UL/t.sigma_UL
    lam=np.maximum(0.,(a.y0*l+a.y1*u)/(l*l+u*u))
    t['scale']=lam
    t['LU_fit']=lam*t.n_LU
    t['UL_fit']=lam*t.n_UL
    t['pair_chi2']=((t.LU_fit-d.LU)/t.sigma_LU)**2+((t.UL_fit-d.UL)/t.sigma_UL)**2
    np.testing.assert_allclose(t.pair_chi2,a.evaluate(x)[0]**2,atol=1e-10)
    print(len(t),'pairs, zero scales',sum(lam==0),'RMS',np.sqrt(np.mean(t.pair_chi2)))
    t.to_csv(out/'paired_observables.csv',index=False)
if __name__=='__main__':export()
