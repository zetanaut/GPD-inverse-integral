"""Table III. Distinguish arithmetic on published values from a per-fit replay."""
from pathlib import Path
import argparse,csv,json,math
import numpy as np
from scipy.integrate import trapezoid
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repo',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--records',type=Path,help='Validated seed-level records in the format of records_template.csv')
a=parser.parse_args()
repo=a.repo.resolve()
out=a.out.resolve()
out.mkdir(parents=True,exist_ok=True)
from closure_data import check,read,true,charge,load,Network,field_errors,sha

def decomp(bias,sd,count):
    return math.hypot(bias,sd*math.sqrt((count-1)/count))
published=dict(E=1.48,spread=.86,bias=1.22,median=1.16,minimum=.37,maximum=3.65,grid=1.13)
result=dict(status='MISSING_ORIGINAL_RECORDS',manuscript_pct=published,
            acceptance_from_counts_pct=100*24/31,upper_bound_at_32_pct=100*25/32,upper_bound_at_64_pct=100*57/64,
            E_from_rounded_terms_pct=decomp(1.22,.86,24),bias_fraction_from_rounded_terms=(1.22/1.48)**2,
            scope='Arithmetic on manuscript values only. No per-seed data used. The historical seed-level records were unavailable.')
if a.records:
    with a.records.open(newline='') as f: records=list(csv.DictReader(f))
    check(len(records)==31 and sorted(int(r['seed']) for r in records)==list(range(106,137)),'expected one row for each seed 106 through 136')
    net=read(repo/'analysis/config/FIT_CONFIG.json')['network']
    ranges=read(repo/'analysis/config/GEOMETRY.json')['ranges']
    with (repo/'data/experimental/prepared/plot_anchors.csv').open(newline='') as f:anchors=list(csv.DictReader(f))
    check(len(anchors)==6,'expected six anchors')
    x=np.linspace(-1.,1.,501)
    xi=np.array([float(r['xi']) for r in anchors])[:,None]
    t=np.array([float(r['t_GeV2']) for r in anchors])[:,None]
    target=charge(true(x,xi,t))
    def squared(h):return np.mean(trapezoid(h*h,x=x,axis=-1),axis=-1)
    curves=[];grids=[];kept=[];flags=[]
    for r in records:
        seed=int(r['seed'])
        valid=int(r['cff_pass_count'])
        signs=[int(r[k]) for k in ('feasible','multipliers_ok')]
        c,g=map(float,[r['max_abs_complementarity'],r['gradient_l2']])
        check(0<=valid<=160 and set(signs)<={0,1} and min(c,g)>=0 and math.isfinite(c+g),'Invalid diagnostics for seed '+str(seed))
        accepted=valid==160 and all(signs) and c<=1e-8 and g<=1e-6
        flags.append(dict(seed=seed,cff_pass=valid==160,stationarity=g<=1e-6,accepted=accepted))
        if not accepted:continue
        file=(a.records.resolve().parent/r['state_npz']).resolve()
        check(file.suffix=='.npz' and sha(file)==r['sha256'],'Missing state or wrong hash at seed '+str(seed))
        m=Network(load(file),net)
        curves.append(charge(m(x,xi,t)));grids.append(field_errors(m,ranges)['all']);kept.append(seed)
    result.update(status='ACCEPTANCE_ONLY',scope='Selection from supplied diagnostics. The original KKT and CFF checks require independent validation.',retained=kept,n_retained=len(kept),acceptance_pct=100*len(kept)/31,flags=flags)
    if len(kept)>=2:
        curves=np.stack(curves)
        mean=curves.mean(0)
        norm=squared(target)
        rel=100*np.sqrt(squared(curves-target)/norm)
        spread=100*np.sqrt(squared(curves-mean).sum()/(len(curves)-1)/norm)
        bias=100*np.sqrt(squared(mean-target)/norm)
        E=np.sqrt(np.mean(rel*rel))
        np.testing.assert_allclose(E,decomp(bias,spread,len(kept)),rtol=1e-10,atol=1e-10)
        measured=dict(E=E,spread=spread,bias=bias,median=np.median(rel),minimum=rel.min(),maximum=rel.max(),grid=100*np.sqrt(np.mean(np.square(grids))))
        diff=[k for k in measured if f'{measured[k]:.2f}'!=f'{published[k]:.2f}']
        result.update(status='METRICS_RECOMPUTED',recomputed_pct=measured,disagree_at_printed_precision=diff,
                      accepted_count_agrees=len(kept)==24,scope='Recomputed from supplied diagnostics and weights. Raw constraint and CFF validations must still be audited.')
        np.savez(out/'table_iii_curves.npz',x=x,xi=xi,t=t,truth=target,retained=kept,Hplus=curves,relative_pct=rel,grid_error_pct=100*np.array(grids))
(out/'table_iii.json').write_text(json.dumps(result,indent=2)+'\n')
print('Table III',result['status'],result['scope'])
