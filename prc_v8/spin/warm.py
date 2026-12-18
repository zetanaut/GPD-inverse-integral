"""Full-network continuation, conditional replicas and closure under a changed DD profile."""
from replicas import *
import joint
def target_data(name,p,seed):
    d=D.copy()
    if name=='draw':
        rng=np.random.default_rng(seed)
        a1=rng.normal(size=160)
        a2=rng.normal(size=len(p.i))
        d.LU+=d.sigma_LU*rng.normal(size=len(d))
        d.UL+=d.sigma_UL*rng.normal(size=len(d))
        return a1,a2,d
    if name=='central':
        return np.zeros(160),np.zeros(len(p.i)),d
    # Synthetic central measurements, using a positive scale fitted separately
    # at each angle from the measured pairs, with a small floor for vanishing scale.
    x=load_model('spin_'+name)
    truth=pd.read_csv(out/('spin_'+name+'_CFF.csv'))
    angular=pd.read_csv(out/('spin_'+name+'_angular.csv'))
    q=Pairs(Profile(name))
    l,u=q.M@x+q.g
    c=np.maximum((q.y0*l+q.y1*u)/(l*l+u*u),.05/(np.hypot(l*d.sigma_LU,u*d.sigma_UL)))
    d.LU=d.sigma_LU*l*c
    d.UL=d.sigma_UL*u*c
    assert np.all(angular.source_set.values==p.obs.source_set.values)
    return (truth.ReH.to_numpy()-y)/s,(angular.calc.values-angular.xsec_diff.values)/angular.xsec_diff_err.values,d
def single(index):
    start=time.time()
    name={-1:'central',-2:'both',-3:'profile'}.get(index,'draw')
    tag='sample_'+str(index)
    physical.on(6)
    p=Profile('both')
    dr,dy,dp=target_data(name,p,92110+index)
    with np.load(data/'v7_network.npz') as z:use(z)
    pb=JointProblem(p)
    pb.P=Penalty(28,13,np.union1d(t79,t13))
    pb.poly=5.e5
    lin=np.bincount(p.i,p.WH*dy,minlength=160)-p.hz@cho_solve(p.ch,p.Z.T@dy)
    p.rhs+=np.linalg.solve(p.R.T,lin[p.idx])
    with np.load(out/'both_wide.npz') as u:x=flatten(u)
    joint.y=y+s*dr
    opt=minimize(pb.obj,x,jac=True,method='L-BFGS-B',options=dict(maxiter=48,ftol=1.e-13,gtol=1.e-8,maxcor=24))
    joint.y=y
    namefile=out/(tag+'_wide.npz')
    np.savez(namefile,**unpack(opt.x))
    m=JointReadout('both',tag)
    m.b[:75]+=m.reweights.T@dr
    m.b+=m.weights.T@dy
    m.pair.sel(sample=dp)
    w,P,z=m.solve(ry=dr,dy=dy,save=False)
    final,log=m.refine(np.r_[w,z])
    f=m.fitted(final[:75])
    ff=flatten(f)
    use(f)
    G=curve(m,final)
    C=detail(m,final)
    test=max(final[:75]@m.Q@final[:75])**.5*.00084
    assert test<.000841
    template=pd.read_csv(out/('spin_'+(name if index in (-2,-3) else 'both')+'_curves.csv')).Hplus.to_numpy().reshape(6,301)
    err=(np.sum(np.trapezoid((G-template)**2,axis=1))/np.sum(np.trapezoid(template**2,axis=1)))**.5
    if name=='draw':namefile.unlink()
    print(index,name,round(time.time()-start,2),round(err,5),len(log),int(min(C[:,1])>0),flush=True)
    return [index,ff,final[75:],C,G,err,opt.nit,len(log),test,log[-1,3]]
def report():
    with np.load(out/'continued_replicas.npz') as q:
        h=q['Hplus'];cff=q['CFF']
        print('status',q['iterations'].min(),q['iterations'].max(),q['last_step'].max())
        print('closure profile, same, and central displacement',q['relative_change'][:3])
        print('minimum signs',np.sum(cff[3:,:,1]>0,axis=1).min())
        assert np.array_equal(q['index'],np.arange(-3,32))
    c0=pd.read_csv(out/'spin_both_curves.csv').Hplus.values.reshape(6,301)
    sig=h[3:].std(axis=0,ddof=1)
    norm=lambda a:np.trapezoid(a*a,axis=-1)**.5
    print('spread',np.linalg.norm(norm(sig))/np.linalg.norm(norm(c0)),'per setting',norm(sig)/norm(c0))
    cv=pd.read_csv(out/'conditional_curves.csv')
    cv['std_continued']=sig.ravel()
    cv['mean_continued']=h[3:].mean(axis=0).ravel()
    cv.to_csv(out/'GPD_spin_curves.csv',index=False)
    t=pd.read_csv(out/'GPD_spin_CFFs.csv')
    for j,name in enumerate(['ReH','ImH','ImE','ImHt']):t[name+'_continued_std']=cff[3:,:,j].std(axis=0,ddof=1)
    t.to_csv(out/'GPD_spin_CFFs.csv',index=False)
if __name__ == '__main__':
    if sys.argv[1:] != ['report']:
        raise SystemExit('Use prc_v8/run.py for staged refits. Only report is available here.')
    report()
