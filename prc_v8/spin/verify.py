"""Reconstruct the observables and six curves from every saved fit, without optimization."""
from combine import *
from dirac import spin_response

def equal(a,b,tol=1.e-7):
    np.testing.assert_allclose(a,b,rtol=tol,atol=tol)
def compare_traces(kn):
    lu,ul=bmj.full_response(*kn)
    a,b=spin_response(*kn)
    err=max(abs(a[:,:3]-lu).max(),abs(b-ul).max())
    assert err<1.e-10,err
    print(len(a),'spin rows, maximum absolute difference',err)
def direct(p,w,z,order):
    X=banks['nominal_x'][ib]
    f=forward_fields(X,xxi,tt,w,True,p.n,p.b,order)
    a=np.einsum('bacy,byc->ba',banks['nominal_weights'][ib],f)
    return np.c_[a,p.XE@z[:p.j],p.XA@z[p.j:]]
def gpd(p,w):
    return fields_at(p,w,np.broadcast_to(np.linspace(0.,1.,301),(6,301)),anchors)[0]
def norm(h):
    return np.sqrt(np.trapezoid(h*h,axis=-1).sum())
def read_csv(tag):
    return pd.read_csv(out/(tag+'.csv'))
def verify():
    compare_traces((allrows.k,allrows.q_squared,allrows.x_b,allrows.t,np.radians(allrows.phi_deg)))
    compare_traces((D.E,D.Q2,D.xB,D.t,np.radians(D.phi_deg)))
    d=bmj_rows(allrows)
    summary=read_csv('comparison').set_index('case')
    cols=['ReH','ImH','ImE','ImHt']
    curves={}
    for tag,row in summary.iterrows():
        x=load_model(tag)
        p=Profile(squash(tag))
        vals=direct(p,x[:75],x[75:],80)
        t=read_csv(tag+'_CFF')
        equal(vals,t[cols].values)
        h=gpd(p,x[:75])
        curves[tag]=h
        equal(h.ravel(),read_csv(tag+'_curves').Hplus)
        pred=(d[['iH','iE','iHt']].to_numpy()*vals[d.i,1:]).sum(1)
        equal(pred,read_csv(tag+'_angular').calc)
        equal(rms((vals[:,0]-y)/s),row.Re_RMS)
        equal(rms((pred-d.xsec_diff)/d.xsec_diff_err),row.total_angular)
        pr=Pairs(p)
        equal(rms(pr.evaluate(x)[0]),row.primary)
        eq=d.experiment.str.startswith('E12')
        w=d.iH/d.xsec_diff_err**2
        num=np.bincount(d.i[eq],(w*(pred-d.xsec_diff))[eq],minlength=160)
        den=np.bincount(d.i[eq],(w*d.iH)[eq],minlength=160)
        equal(rms(num[den>0]/np.sqrt(den[den>0])),row['E12-06-114_proj'])
        assert np.count_nonzero(num<0)==row['E12-06-114_below']
    print(len(curves),'saved central and sensitivity fits verified')
    t=read_csv('GPD_spin_CFFs')
    equal(t[cols].values,read_csv('spin_both_CFF')[cols].values)
    assert np.all(t.ImH>0) and np.all(curves['spin_both'][:,1:-1]>0)
    c=curves['spin_both']
    p=Profile('both')
    for typ in ('conditional','continued'):
        z=np.load(out/(typ+'_replicas.npz'))
        skip=3 if typ=='continued' else 0
        equal(z['index'],np.arange(-skip,32))
        load_model('spin_both')
        a=z['CFF']
        b=z['Hplus']
        for j in range(len(b)):
            if skip:
                use(unpack(z['network'][j]))
                w=np.c_[state['output.weight'],state['output.bias']].ravel()
                v=z['coefficients'][j]
            else:
                w=z['parameters'][j,:75]
                v=z['parameters'][j,75:]
            equal(direct(p,w,v,64),a[j])
            equal(gpd(p,w),b[j])
            if skip:
                gen=curves['spin_profile'] if j==0 else c
                equal(norm(b[j]-gen)/norm(gen),z['relative_change'][j])
        assert np.all(a[skip:,:,1]>0)
        sig=b[skip:].std(0,ddof=1)
        equal(sig.ravel(),read_csv('GPD_spin_curves')['std_'+typ])
        equal(a[skip:].std(0,ddof=1),t[[k+'_'+typ+'_std' for k in cols]].values)
        print(typ,len(b)-skip,'replicas, spread (%)',100*norm(sig)/norm(c))
    print('Alternative profile shift (%)',100*norm(curves['spin_profile']-c)/norm(c))
    print('All checks passed.')
if __name__=='__main__':verify()
