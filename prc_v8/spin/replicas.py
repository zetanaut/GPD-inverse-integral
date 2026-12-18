"""Conditional propagation. Refit the output layer and both independent CFF fields."""
from combine import *
def central(and_name):
    case=and_name
    setup=JointReadout(case)
    base=load_model('spin_'+case)
    return setup,base
def curve(m,x):
    a=np.broadcast_to(np.linspace(0.,1.,301),(6,301))
    return fields_at(m.p,x[:75],a,anchors)[0]
def detail(m,x):
    p=m.p
    P=m.L@x[:75]+m.G
    E=p.XE@x[75:75+p.j]
    T=p.XA@x[75+p.j:]
    return np.c_[P,E,T]
def piece(k):
    m,x=central('both')
    assert np.max(abs(detail(m,x)-pd.read_csv(out/'spin_both_CFF.csv')[['ReH','ImH','ImE','ImHt']].values))<1.e-8
    rows=[]
    st=time.time()
    for j in range(k,32,4):
        m.resample(92110+j)
        z,log=m.refine(x,maxstep=35)
        print(j,len(log),log[-1,3],round(time.time()-st,1),flush=True)
        rows.append((j,z,detail(m,z),curve(m,z),len(log),log[-1,3]))
    return rows
def summary():
    with np.load(out/'conditional_replicas.npz') as q:
        H=q['Hplus'];cff=q['CFF']
        print('iterations range',q['steps'].min(),q['steps'].max(),q['last_step_norm'].max())
    obs=pd.read_csv(out/'spin_both_curves.csv')
    c=obs.Hplus.values.reshape(6,301)
    sig=H.std(axis=0,ddof=1)
    norm=lambda a:np.trapezoid(a*a,axis=-1)**.5
    zz=np.sqrt(np.sum(norm(sig)**2)/np.sum(norm(c)**2))
    print('conditional integrated spread relative to central',zz,'per setting',norm(sig)/norm(c))
    tab=obs[['x','xi','t_GeV2','Hplus']].copy()
    tab['std_conditional']=sig.ravel();tab['mean']=H.mean(0).ravel()
    for p in [.16,.84]:tab['q'+str(int(p*100))]=np.quantile(H,p,axis=0).ravel()
    tab.to_csv(out/'conditional_curves.csv',index=False)
    t=pd.read_csv(out/'spin_both_CFF.csv')
    for j,name in enumerate(['ReH','ImH','ImE','ImHt']):
        t[name+'_conditional_std']=cff[:,:,j].std(0,ddof=1)
    t.to_csv(out/'GPD_spin_CFFs.csv',index=False)
    print('min # positives',np.sum(cff[:,:,1]>0,axis=1).min())
    for v in ['spin_axial','spin_narrow','spin_profile','spin_wide','spin_short','spin_hold']:
        if (out/(v+'_curves.csv')).exists():
            z=pd.read_csv(out/(v+'_curves.csv')).Hplus.values.reshape(6,301)
            print(v,'relative shift',np.sqrt(np.sum(norm(z-c)**2)/np.sum(norm(c)**2)))
if __name__ == '__main__':
    if sys.argv[1:] != ['report']:
        raise SystemExit('Use prc_v8/run.py for staged refits. Only report is available here.')
    summary()
