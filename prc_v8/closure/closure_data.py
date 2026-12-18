"""Independent NumPy forward calculation for the three Z1 closure figures.

The only legacy dependencies are the documented numerical archives. Both raw
operator components are negated once on conversion to the paper's CFF convention.
"""
from reconstruct import DATA, TERMS, LAYERS, IDEAL, read, sha, require as check, load_bank, weights
import numpy as np
from scipy.special import eval_jacobi, roots_legendre

SHAPES = {k + suffix: shape for k, n, m in LAYERS
          for suffix, shape in ((".weight", (m,n)), (".bias", (m,)))}
T_VALUES = np.array([-.38, -.8, -1.2])

def match(a,b,tol=1.e-10):
    np.testing.assert_allclose(a,b,rtol=tol,atol=tol,equal_nan=False)
    return float(np.max(np.abs(a-b)))

def load(p):
    """Read the 16 named double precision tensors without deserialization."""
    with np.load(p, allow_pickle=False) as source:
        state = {key: source[key] for key in SHAPES}
    for k,s in SHAPES.items():
        check(state[k].shape==s and state[k].dtype==np.float64 and np.all(np.isfinite(state[k])),k)
    return state

def true(x,xi,t):
    x,xi,t=np.broadcast_arrays(x,xi,t)
    val=np.zeros(x.shape+(3,))
    for c,terms in enumerate(TERMS):
        for i,k,a,b in terms:
            val[...,c]+=a*np.exp(b*t)*xi**(2*k)*eval_jacobi(i,2,.5 if c<2 else -.5,2*x*x-1)
    val[...,:2]*=x[...,None]
    return val*(1-x[...,None]**2)**2

class Network:
    def __init__(self,state,config):
        self.p=state
        self.mean,self.std=config["t_mean"],config["t_std"]

    def linear(self,x,k):
        return x@self.p[k+'.weight'].T+self.p[k+'.bias']

    def __call__(self,x,xi,t):
        x=np.asarray(x)
        xi,t=np.broadcast_arrays(xi,t)
        c=np.stack([(xi**2-.18)/.18,(t-self.mean)/self.std],axis=-1)
        # Evaluate x and -x at identical external coordinates.
        h=np.tanh(self.linear(np.stack((x,-x),axis=-1)[...,None],'input'))
        for j in (0,1):
            name=f'conditioners.{j}'
            ab=self.linear(np.tanh(self.linear(c,name+'.0')),name+'.2')
            gamma,beta=np.split(ab[...,None,:],2,axis=-1)
            h=h+.5*np.tanh((1+gamma)*self.linear(h,f'blocks.{j}')+beta)
        both=self.linear(h,'output')
        return (.5*(1-x*x)**2)[...,None]*(both[...,0,:]+both[...,1,:]*[-1,-1,1])

def charge(f):
    return (f[...,0]+f[...,1])*2/9

def slices(evaluate,x,xis,ts):
    return (charge(evaluate(x,.275,T_VALUES[:,None])),
            charge(evaluate(.5,xis,-.8)),charge(evaluate(.5,.275,ts)))

def field_errors(evaluate,ranges):
    # Eq. (16), with the integration split at xi. Report fractions in JSON.
    u,w=roots_legendre(160)
    n=np.zeros(5)
    d=np.zeros(5)
    worst=0.
    for xi in np.linspace(*ranges['xi'],33):
        tmin,tmax=ranges['t']
        tmax=min(tmax,-4*.9382720813**2*xi**2/(1-xi**2)-.01)
        t=np.linspace(tmin,tmax,9)[:,None]
        x=np.r_[.5*(1+u)*xi,xi+.5*(1+u)*(1-xi)]
        wt=np.r_[.5*w*xi,.5*w*(1-xi)]
        a=true(x,xi,t)
        y=evaluate(x,xi,t)-a
        for v,agg in ((a,d),(y,n)):
            agg[:3]+=(v*v*wt[:,None]).sum(axis=(0,1))
            agg[3:]+=(charge(v)**2*wt).reshape(9,2,160).sum(axis=(0,2))
        worst=max(worst,float(np.max((charge(y)**2@wt)/(charge(a)**2@wt))))
    return dict(zip(('Sigma','T','Hg','ERBL','DGLAP','all','max_slice'),
                    [*np.sqrt(n/d),np.sqrt(n[3:].sum()/d[3:].sum()),np.sqrt(worst)]))

def operator_grid(root,grid):
    # Keep only requested xi,Q2 pairs. Avoid relying on bank row order.
    look={(v['xi'],v['Q2_GeV2']) for v in grid}
    available = load_bank(root)
    bank = {xy: {mode: (available[xy][mode+'_x'], available[xy][mode+'_weights'])
                 for mode in ('nominal','reference')} for xy in look}
    return bank

def amplitudes(rows,bank,evaluate,method):
    # Convert the older internal definition of both components exactly once.
    vals=[]
    for r in rows:
        xi=r['xi']
        x,w=bank[xi,r['Q2_GeV2']][method]
        f=evaluate(x,xi,r['t_GeV2'])
        vals.append(-np.einsum('nq,oqn->o',f,w))
    return np.asarray(vals)

def real_cases(root,config,geometry):
    """Re-evaluate all four supplied fits and check the curves and data rows."""
    errors={}
    x=np.linspace(-.999,.999,401)
    x=x[x>=0.]
    arrays={'x':x, 't':T_VALUES, 'xi':.275, 'input':charge(true(x,.275,T_VALUES[:,None]))}
    grid=geometry['grids']['experimental']
    bank=operator_grid(root,grid)
    clean=amplitudes(grid,bank,true,'reference')
    with np.load(DATA/'exp_Re_exact_Z1.npz') as obs:
        match(-obs['y'].ravel(),clean[:,0])
    for seed in [31,43]:
        for mode in ['exact','noisy']:
            key=f'exp_Re_{mode}_Z1_s{seed}'
            ck = root/'analysis/checkpoints'/(key+'.npz')
            meta = read(root/'analysis/data'/(key+'_scores.json'))
            pred = Network(weights(root,key),config)
            errs=field_errors(pred,geometry['ranges'])
            match(errs['all'],meta['field']['charge_relative_L2']['all'])
            with np.load(root/'analysis/data'/(key+'.npz'),allow_pickle=False) as f:
                checks=[]
                match(f['x'][f['x']>=0.],x)
                for fun,who in ((true,'truth'),(pred,'fit')):
                    vals=slices(fun,f['x'],f['xi_slice'],f['t_slice'])
                    for label,v in zip(('x','xi','t'),vals):
                        checks.append(match(v,f[label+'_'+who]))
                check_pred=amplitudes(grid,bank,pred,'reference')
                err=match(check_pred,-f['cff_fit_pred'])
            arrays[f'{mode}_{seed}']=charge(pred(x,.275,T_VALUES[:,None]))
            errors[key]=dict(checkpoint_sha256=sha(ck),relative_L2=errs,
                             max_curve_difference=max(checks),max_CFF_difference=err)
    return arrays,errors

def coarse(root,config,geometry):
    """Verify analytic inputs and compare both CFF grids before rendering."""
    known = read(root/'analysis/data'/(IDEAL+'_scores.json'))
    field = Network(weights(root,IDEAL),config)
    errors = dict(checkpoint_sha256=sha(root/'analysis/checkpoints'/(IDEAL+'.npz')),
                  relative_L2=field_errors(field,geometry['ranges']))
    arrays = {}
    roles=('ideal_L0','surface_check')
    grids=geometry['grids']
    check((len(grids[roles[0]]),len(grids[roles[1]]))==(45,512),'CFF grid lengths')
    for k in ['xi','Q2_GeV2','u_t']:
        check(set(r[k] for r in grids[roles[0]]).isdisjoint(r[k] for r in grids[roles[1]]),k)
    bank=operator_grid(root,grids[roles[0]]+grids[roles[1]])
    with np.load(DATA/'final_predictions.npz',allow_pickle=False) as f:
        delta=[]
        for role in roles:
            ref=amplitudes(grids[role],bank,true,'reference')
            truth_err=match(ref,-f[role+'_truth'])
            if role=='ideal_L0':
                with np.load(DATA/'ideal_L0_Z1.npz') as obs:
                    match(ref,-obs['y'])
            arrays[role+'_truth']=ref
            for col in ('xi','Q2_GeV2','t_GeV2'):
                arrays[role+'_'+col]=np.array([r[col] for r in grids[role]])
            for m in ('nominal','reference'):
                key=role+'_'+m
                saved=-f[key]
                y=amplitudes(grids[role],bank,field,m)
                delta.append(float(np.max(abs(y-saved))))
                arrays[key]=y
            relative=np.linalg.norm(y-ref,axis=0)/np.linalg.norm(ref,axis=0)
            errors[role]={'Re_Im_relative_L2':relative.tolist(),'max_truth_difference':truth_err}
    errors['max_saved_CFF_difference'] = max(delta)
    match(errors['relative_L2']['all'], known['field']['charge_relative_L2']['all'])
    errors['matches_saved_predictions_and_field_norm'] = bool(max(delta)<1.e-8)
    return field,arrays,errors
