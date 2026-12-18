"""Recompute Table VII and prepare its exact and half-noise input arrays.

Supply the repository root and a results directory. No fit is performed here.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--repo',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
for mode in ('exact','half'):
    p.add_argument('--pdf-'+mode,type=Path,help='Optional recovered joint state exported as named float64 NPZ tensors.')
a=p.parse_args()
root=a.repo.resolve()
out=a.out.resolve()
out.mkdir(parents=True,exist_ok=True)
from reconstruct import DATA
from closure_data import true,charge,Network,read,load,sha,field_errors,check,operator_grid,amplitudes
release=root/'analysis'
params=read(release/'config/FIT_CONFIG.json')['network']
geo=read(release/'config/GEOMETRY.json')
obs=geo['grids']['experimental']
check(len(obs)==160,'experimental geometry')
operator=operator_grid(root,obs)
xs=np.geomspace(.02,.8,12)
central=true(xs,0.,0.)
s=.10*np.maximum(abs(central),.05*abs(central).max(0))
dx=np.log(xs)[:,None]-np.log(xs)
covariance=np.kron(np.exp(-abs(dx)/.7),[[1.,.5,0.],[.5,1.,0.],[0.,0.,1.]])*np.outer(s.ravel(),s.ravel())
L=np.linalg.cholesky(covariance)
noise=np.random.Generator(np.random.PCG64(2026102601)).standard_normal(36)
noisy=central+(L@noise).reshape(12,3)
with np.load(DATA/'exp_Re_exact_Z1.npz',allow_pickle=False) as t:
    fields={k:t[k] for k in t.files}
with np.load(DATA/'exp_Re_noisy_Z1.npz',allow_pickle=False) as t:
    for k in ('xi','t','Q2','mass','sigma'):np.testing.assert_array_equal(fields[k],t[k])
    half=fields['y']+.5*(t['y']-fields['y'])
for k,other in [('xi','xi'),('t','t_GeV2'),('Q2','Q2_GeV2')]:
    np.testing.assert_array_equal(fields[k],[r[other] for r in obs])
np.savez(out/'table_vii_forward.npz',x=xs,central=central,covariance=covariance,noise_z=noise,fluctuated=noisy)
for label,y in [('exact',fields['y']),('half',half)]:
    np.savez(out/('table_vii_cff_'+label+'_internal.npz'),**dict(fields,y=y))
def targets(model):
    u,w=roots_legendre(384)
    def f(x):return charge(model(x,.275,-.363))
    return np.array([w@f(.3+.1*u)/2,w@((.5+.5*u)*f(.5+.5*u))/2])
def observed(model):
    u,w=roots_legendre(160)
    num=den=0.
    for row in obs:
        xi=row['xi']; t=row['t_GeV2']
        x=np.r_[.5*(u+1)*xi,xi+.5*(u+1)*(1-xi)]
        wt=np.r_[.5*w*xi,.5*w*(1-xi)]
        h=charge(true(x,xi,t))
        num+=wt@((charge(model(x,xi,t))-h)**2)
        den+=wt@(h*h)
    return np.sqrt(num/den)
def compare(a,b,desc):
    np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-10,err_msg=desc,equal_nan=False)
truth=targets(true)
rows=[]
baseline={'exact':release/'checkpoints/exp_Re_exact_Z1_s31.npz','half':DATA/'exp_Re_half_Z1_s31.npz'}
check(sha(baseline['half'])==read(DATA/'checksums.json')[baseline['half'].name],'P1 checkpoint')
printed=np.array([[.92,.49,.87,.75],[.47,.68,.25,.54],[11.46,4.99,1.28,28.61],[10.13,3.54,3.24,38.13]])
for case,name,optional in [('exact','p2b_exact',a.pdf_exact),('half','p2b_noisy',a.pdf_half)]:
    d=read(release/'data'/(name+'.json'))
    compare(d['truth_targets'],truth,'analytic targets')
    compare(np.linalg.cond(covariance),d['covariance']['condition_number'],'Eq. B1')
    for flag in ('baseline','selected'):
        r=d[flag]
        src=baseline[case] if flag=='baseline' else optional
        result=np.r_[r['observed']['all'],abs(np.array(r['targets'])/truth-1),r['wider_chart']['charge_relative_L2']['all']]
        compare(result[1:3],np.abs(r['target_signed_relative_error']),'Eq. B2')
        provenance='scores plus analytic truth'
        if src is not None:
            model=Network(load(src),params)
            check_values=np.r_[observed(model),abs(targets(model)/truth-1),field_errors(model,geo['ranges'])['all']]
            compare(check_values,result,'field and target errors')
            result=check_values
            yy=central if case=='exact' else noisy
            chi=np.linalg.norm(np.linalg.solve(L,(model(xs,0.,0.)-yy).ravel()))**2
            compare(chi,r['boundary']['chi2_PDF'],'PDF chi-square / seed and ordering')
            # Legacy y is internal. The plot evaluator reports the opposite sign.
            calc=-amplitudes(obs,operator,model,'nominal')[:,0]
            target=fields['y'] if case=='exact' else half
            residual=(calc-target.reshape(160,-1)[:,0])/fields['sigma'].reshape(160,-1)[:,0]
            cff=float(np.mean(residual**2))
            regl=float(r.get('J_poly_replayed',0.))
            J=cff+regl+(chi/160 if flag=='selected' else 0.)
            if 'J_poly_replayed' in r:compare(J,r['J_recorded'],'loss and input signs')
            print(case,flag,'CFF residual RMS',np.sqrt(cff),'PDF chi squared',chi)
            provenance='weights + geometry'
        i=len(rows)
        vals=100*result
        diff=[k for k,v,w in zip(['Hobs','A','B','Hgrid'],vals,printed[i]) if f'{v:.2f}'!=f'{w:.2f}']
        rows.append(dict(CFF=case,PDF='no' if flag=='baseline' else 'yes',Hobs_pct=vals[0],A_pct=vals[1],
                         B_pct=vals[2],Hgrid_pct=vals[3],source=provenance,rounding_disagreement=' '.join(diff)))
        print(case,flag,vals,provenance,'disagreement',diff)
with (out/'table_vii.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
(out/'table_vii.json').write_text(json.dumps(dict(truth_AB=truth.tolist(),covariance_rank=int(np.linalg.matrix_rank(covariance)),
    covariance_condition=float(np.linalg.cond(covariance)),pdf_noise_seed=2026102601,
    scope='The two joint rows use archived field scores unless matching optional joint weights are supplied. The PDF draw is reconstructed from the reported PCG64 seed. No new fits.',rows=rows),indent=2)+'\n')
