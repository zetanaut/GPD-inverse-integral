"""Compare the released reference-scale NLO fits on matched coordinates, without optimizing.

Run with --repo pointing to GPD-inverse-integral containing the prc_v8 update.
Output data preserve the full-precision kinematics and the single BMK sign conversion
performed in prc_v8/checks/fields.py. A fixed 301-point x grid covers [0, 1].
"""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd

def csv(path):
    return pd.read_csv(path, float_precision='round_trip')

def state(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)

def norm(h):
    return np.sqrt(np.trapezoid(h*h, dx=1/300, axis=1).sum())

def main(repo, out):
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo/'prc_v8/checks'))
    from fields import Grid, neural
    def bare(weights, x, z, t):
        f = neural(weights, x, z, t, 2)
        return 2*(f[..., 0]+f[..., 1])/9
    obs = repo/'data/experimental'
    fits = repo/'prc_v8/benchmark/results'
    release = repo/'analysis'
    local = csv(obs/'final_summary_by_DNN.csv')
    local = local[(local.QQ>1.5)&(4*abs(local.t)<=local.QQ)].copy().reset_index(drop=True)
    local['xi']=local.x_b/(2-local.x_b)
    grid = Grid(obs/'banks', local)
    tab = csv(fits/'spin_both_CFF.csv')
    cols = ['source_set','xi','t_GeV2','Q2_GeV2','ReH_source','sigma_reported']
    data = tab[cols].copy()
    assert len(tab)==160
    np.testing.assert_allclose(local[['Set #','xi','t','QQ','Pred ReH','Pred ReH Std']],tab[cols],rtol=0,atol=1e-12)
    fig = csv(fits/'spin_both_curves.csv')
    curves = fig[['x','xi','t_GeV2']].copy()
    x = fig.x.to_numpy().reshape(6,301)
    np.testing.assert_allclose(x,np.tile(np.linspace(0,1,301),(6,1)))
    z,t = tab.xi.to_numpy(),tab.t_GeV2.to_numpy()
    ids = np.array([np.flatnonzero((u == z)&(v == t)).item() for u,v in fig[['xi','t_GeV2']].values[::301]])
    nominal = csv(release/'data/experimental_nominal.csv')
    fam = csv(release/'data/experimental_family.csv')
    cffs = csv(release/'data/experimental_cff.csv')
    variants = [('local','local_cff'),('mean','ensemble_mean'),('example_a','replica_000'),
                ('example_b','replica_001'),('joint','spin_both')]
    rows = []
    for tag, key in variants:
        local_fit = tag=='local'
        if tag=='joint':
            w=state(fits/'spin_both_model.npz')
            forward=lambda x,z,t: grid.charge(w,'both',x,z,t)
            amps=grid.cffs(w,'both')[0]
            np.testing.assert_allclose(amps,tab[['ReH','ImH']],atol=1e-8,rtol=0)
        else:
            w=state(release/'checkpoints'/(key+('' if local_fit else '_b20')+'.npz'))
            forward=lambda x,z,t: bare(w,x,z,t)
            amps=grid.cffs(w,'v7')[0]
            if local_fit:
                np.testing.assert_allclose(amps,tab[['ReH_v7','ImH_v7']],atol=1e-9,rtol=0)
                prior=nominal[nominal.state=='central13']
            else:
                old=cffs[(cffs.case==key)&(cffs.budget==20)].set_index('source_set').loc[data.source_set]
                np.testing.assert_allclose(amps[:,0],old.ReH_GPD_source,atol=1e-9,rtol=0)
                prior=fam[(fam.case==key)&(fam.budget==20)]
            # Independently verify all six older archived slices on their original x mesh.
            for i in ids:
                q=prior[np.isclose(prior.xi,z[i])&np.isclose(prior.t_GeV2,t[i])]
                assert len(q)==503
                values=forward(q.x.to_numpy()[None,:],z[[i]],t[[i]])
                np.testing.assert_allclose(values[0],q.Hcharge_plus,atol=1e-10,rtol=0)
        g=forward(x,z[ids],t[ids])
        cross=forward(z[:,None],z,t).ravel()
        if tag=='joint':
            np.testing.assert_allclose(g.ravel(),fig.Hplus,atol=1e-8,rtol=0)
            np.testing.assert_allclose(cross,tab.Hplus_xi_Q02,atol=1e-8,rtol=0)
        curves['H_'+tag]=g.ravel()
        data['ReH_'+tag]=amps[:,0]
        data['ImH_'+tag]=amps[:,1]
        data['H_cross_'+tag]=cross
        pull=((amps[:,0]-tab.ReH_source)/tab.sigma_reported).to_numpy()
        rows.append(dict(case=tag,local_RMS=np.sqrt(np.mean(pull**2)),ImH_min=min(amps[:,1]),
                         ImH_max=max(amps[:,1]),n_negative_ImH=(amps[:,1]<0).sum(),
                         n_negative_H_cross=(cross<0).sum(),n_H_nonpositive=int((g[:,1:-1]<=0).sum()),
                         n_within_one_sigma=int((abs(pull)<=1).sum())))
    base=curves.H_joint.values.reshape(6,301)
    for st in rows:
        h=curves['H_'+st['case']].values.reshape(6,301)
        st['dist_joint_pct']=100*norm(h-base)/norm(base)
        st['dist_local_pct_of_joint']=100*norm(h-curves.H_local.values.reshape(6,301))/norm(base)
    # Project the measured beam-helicity differences onto the H coefficient.
    # This is an observable combination; it equals Im H only in the H-only limit.
    from spinors import scattering
    raw=csv(repo/'prc_v8/spin/inputs/measurement_rows.csv')
    assert len(raw)==3291
    aH=scattering(*raw[['k','q_squared','x_b','t','phi_deg']].to_numpy().T)[0][:,0]
    idx=pd.Index(data.source_set).get_indexer(raw.source_set)
    assert np.all(idx>=0)
    def acc(values):
        return np.bincount(idx, weights=values, minlength=len(data))
    info=acc((aH/raw.xsec_diff_err)**2)
    used=info>0
    assert used.sum()==158
    obs=acc(aH*raw.xsec_diff/raw.xsec_diff_err**2)
    data.loc[used,'measured_projection']=obs[used]/info[used]
    data.loc[used,'sigma_projection']=info[used]**(-.5)
    data['joint_projection']=tab.pred_eff
    np.testing.assert_allclose(data.measured_projection,tab.data_eff,equal_nan=True,atol=1e-8,rtol=0)
    np.testing.assert_allclose(data.sigma_projection,tab.sigma_eff,equal_nan=True,atol=1e-8,rtol=0)
    print('Settings with positive measured projection',(data.measured_projection>0).sum())
    print('H-only projected RMS with real-only local solution',
         np.sqrt(np.mean(((data.measured_projection-data.ImH_local)/data.sigma_projection).dropna()**2)))
    six=data.iloc[ids].copy()
    six.insert(0,'panel',list('abcdef'))
    data.to_csv(out/'matched_160.csv',index=False)
    six.to_csv(out/'matched_6.csv',index=False)
    curves.to_csv(out/'matched_slices.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'matched_summary.csv',index=False)
    print(six.round(4).to_string(index=False))
    print(pd.DataFrame(rows).round(6).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    main(a.repo.resolve(),a.out.resolve())
