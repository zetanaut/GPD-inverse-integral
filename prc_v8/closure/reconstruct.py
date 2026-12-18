#!/usr/bin/env python3
"""Independent NumPy replay of the five Z1 closure fits in PRC v8.

The release contains the original tensors exported as named NumPy arrays.
"""
import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
DATA = Path(__file__).resolve().parent / "data"

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.special import eval_jacobi, roots_legendre

IDEAL = "ideal_L0_Z1_s31"
CHECKPOINTS = {
    IDEAL: "f235b57a5ad877de779c9d5102e9df41833d969ba4129d5318b7c241ea9048d8",
    "exp_Re_exact_Z1_s31": "e12321c790fc89db5654448a4af130ff4857be3e09c69f6bbc62b9c80e3cff2f",
    "exp_Re_noisy_Z1_s31": "12fb3495222a2f8da6330447450f1b4221a8c5f115df92316738ac91cd57644b",
    "exp_Re_exact_Z1_s43": "2f7e513a41907ff7f4005e3571cc2afe836b0bbfc999c17c790c94ec334632a6",
    "exp_Re_noisy_Z1_s43": "ad976f3c2ef6ff3223b90cb62762df2ee212439a51786bc539987bffedb00e83",
}
# Independent transcript of v8 Table VI. Each entry is (Jacobi degree,
# half-power in xi, amplitude, slope in GeV^-2). No extra D-term.
TERMS = [
    [(0,0,6.,.65),(0,1,.90,.90),(1,0,-.30,1.05),(1,1,.20,.70),(1,2,.05,.80),(2,0,.08,1.20)],
    [(0,0,2.4,.85),(0,1,-.35,.60),(1,0,.12,1.10),(1,1,-.08,.90),(2,1,.025,1.30)],
    [(0,0,1.5,.55),(0,1,.22,.75),(1,0,-.045,.95),(1,2,.022,.60),(2,0,.02,1.10)],
]
CHANNELS = ("Sigma", "T", "Hg")
LAYERS = [("input",1,24),("blocks.0",24,24),("blocks.1",24,24),
          ("conditioners.0.0",2,24),("conditioners.0.2",24,48),
          ("conditioners.1.0",2,24),("conditioners.1.2",24,48),("output",24,3)]


def require(ok, context):
    if not ok:
        raise ValueError(context)


def compare(a, b, context, atol=2e-10):
    np.testing.assert_allclose(a, b, atol=atol, rtol=1e-10, equal_nan=False, err_msg=context)
    return float(np.max(abs(np.asarray(a)-b)))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def arr(path):
    with np.load(path, allow_pickle=False) as source:
        return {k:source[k] for k in source.files}


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_truth(c, out):
    # Only read the literal coefficient block, never execute the legacy source.
    node = next(s for s in ast.parse((c/"research/GPD_three_stage_closure/closure/truths.py").read_text()).body
                if isinstance(s, ast.Assign) and s.targets[0].id=="_REGISTRY")
    saved = ast.literal_eval(node.value)["Z1"]
    require(saved["beta"]==2 and all(d0==d2==0 for d0,d2,_ in saved["D"]), "Z1 envelope/D-term mismatch")
    require(saved["terms"]==TERMS, "Table VI differs from archival Z1 terms")
    rows=[]
    for ch,terms in zip(CHANNELS,TERMS):
        for i,k,a,b in terms:
            require(k<=i+1, "Jacobi degree condition")
            rows.append(dict(channel=ch,i=i,k=k,amplitude=a,slope_GeV_inv2=b))
    table(out/"table_VI.csv",rows)


def weights(repo, name):
    ref = read(DATA / "reference.json")[name]
    path = repo / "analysis/checkpoints" / (name + ".npz")
    require(sha(path) == ref["archive_sha256"], "Unexpected checkpoint " + name)
    values = arr(path)
    for key, n, m in LAYERS:
        require(values[key + ".weight"].shape == (m, n), "Wrong weights for " + key)
        require(values[key + ".bias"].shape == (m,), "Wrong biases for " + key)
    return values


def field(model, x, xi, t):
    """Return shape (number of x points, 3) for a single xi and t."""
    x=np.atleast_1d(x)
    env=(1-x*x)**2
    if model is None:
        ans=np.zeros((x.size,3))
        for ch,terms in enumerate(TERMS):
            for i,k,a,b in terms:
                p=eval_jacobi(i,2.,-.5 if ch==2 else .5,2*x*x-1)
                ans[:,ch]+=p*(a*np.exp(b*t)*xi**(2*k))
        ans[:,:2]*=x[:,None]
        return ans*env[:,None]
    def project(layer,v):
        return v@model[layer+".weight"].T+model[layer+".bias"]
    u=np.array([(xi*xi-.18)/.18,(t+.363197)/.22654909308690688])
    h=np.tanh(project("input",np.concatenate([x,-x])[:,None]))
    for i in (0,1):
        name=f"conditioners.{i}."
        ab=project(name+"2",np.tanh(project(name+"0",u)))
        h=h+.5*np.tanh((1+ab[:24])*project(f"blocks.{i}",h)+ab[24:])
    pos,neg=np.split(project("output",h),2)
    return (pos+np.array([-1,-1,1])*neg)*(.5*env[:,None])


def plus(f):
    return (f[:,0]+f[:,1])*(2./9.)


def grid(xi,rule):
    u,w=rule
    return np.r_[xi*u,xi+(1-xi)*u],np.r_[xi*w,(1-xi)*w]


def unit_rule(n):
    x,w=roots_legendre(n)
    return (1+x)/2,w/2


def metrics(model,ranges):
    # Eq. (16). Uniform slice weights cancel from the ratios.
    rule=unit_rule(160)
    sums=np.zeros((2,2,4))
    maximum=0.
    for xi in np.linspace(*ranges["xi"],33):
        x,w=grid(xi,rule)
        lo,hi=ranges["t"]
        hi=min(hi,-4*.9382720813**2*xi**2/(1-xi**2)-.01)
        for t in np.linspace(lo,hi,9):
            a,b=(field(m,x,xi,t) for m in (None,model))
            f,g=(np.column_stack([v,plus(v)]) for v in (a,b))
            terms=np.stack([(f-g)**2,f**2])*w[None,:,None]
            sums+=terms.reshape(2,2,160,4).sum(axis=2)
            e,v=terms[:,:,-1].sum(axis=1)
            maximum=max(maximum,float(np.sqrt(e/v)))
    d,n=sums
    full=np.sqrt(d.sum(axis=0)/n.sum(axis=0))
    regional=np.sqrt(d[:,-1]/n[:,-1])
    return dict(zip((*CHANNELS,"full","ERBL","DGLAP","largest_slice"),
                    [float(v) for v in (*full,*regional,maximum)]))


def moments(model,ts,order,independent):
    # Disjoint postfit 160-xi diagnostic and fitting-grid penalty are distinct.
    xf=np.linspace(.02,.98,41)
    test=.02+.96*(np.arange(160)+.25)/160 if independent else xf
    xi=np.r_[xf,test] if independent else xf
    rule=unit_rule(order)
    grids=[grid(z,rule) for z in xi]
    mappings=[]
    powers=[]
    for j in (0,1,2):
        for n in (2,4,6,8):
            def design(a):
                return (a[:,None]/.6)**np.arange(0,n+1,2)
            mappings.append(design(test)@np.linalg.pinv(design(xf)))
            powers.append(n-1-(j==2))
    m=np.asarray(powers)
    # Reciprocal of 16/[(N+1)(N+3)(N+5)] for the quarks and
    # 16/[(N-1)(N+1)(N+3)] for H_g, with m=N-1 and N-2 respectively.
    base=m+np.repeat([2,2,1],4)
    norm=base*(base+2)*(base+4)/16.
    integ=[2*w[:,None]*(x[:,None]**m)*norm for x,w in grids]
    values=[]
    for t in ts:
        mm=np.empty((len(xi),12))
        for i,(x,_) in enumerate(grids):
            y=field(model,x,xi[i],t)
            mm[i]=np.einsum("nc,ncp->cp",y,integ[i].reshape(-1,3,4)).ravel()
        pred=np.einsum("ckj,jc->kc",np.asarray(mappings),mm[:len(xf)])
        values.append(mm[-len(test):]-pred)
    return np.asarray(values)


def norm_rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def check_moments(model,pol,saved,name):
    ts=pol["t_nodes"]
    require(len(ts)==13 and len(set(ts))==13 and pol["spins"]==[2,4,6,8]
            and pol["lambda"]==1, name+" moment specification")
    compare(pol["xi_fit"],np.linspace(.02,.98,41),name+" moment xi")
    coarse=moments(model,ts,192,True)
    fine=moments(model,ts,384,True)
    refine=norm_rms(fine-coarse)
    rms=norm_rms(fine)
    compare(norm_rms(coarse),saved["quadrature_RMS"]["192"],name+" moment RMS 192")
    compare(rms,saved["quadrature_RMS"]["384"],name+" moment RMS 384")
    require(rms<=1.e-3 and refine<=1.e-7 and saved["pass"],name+" moment RMS / refinement")
    require(len(saved["entries"])==12, name+" number of moments")
    for j,row in enumerate(saved["entries"]):
        require((row["channel"],row["spin"])==(j//4,2+2*(j%4)),name+" spin order")
        compare(norm_rms(fine[:,:,j]),row["RMS"],name+" moment by spin")
        compare(np.max(abs(fine[:,:,j])),row["max_abs"],name+" moment maximum by spin")
    return rms,refine


def load_bank(c):
    bank={}
    root = c / "data/experimental/banks"
    rows = read(root / "index.json")["entries"]
    require(len(rows) == 102, "Expected 102 experimental operators")
    for row in rows:
        k = row["xi"], row["Q2"]
        path = root / row["file"]
        require(k not in bank and sha(path) == row["sha256"], "Operator collision/hash " + str(path))
        require(sha(root / row["validation_file"]) == row["validation_sha256"], "Operator provenance")
        op = arr(path)
        require((float(op["xi"]), float(op["Q2"])) == k, "Mismatched NLO operator coordinates")
        bank[k] = op

    # These 79 additional pairs cover the ideal and disjoint test grids.
    extra = arr(DATA / "scale_rows.npz")
    require(all(len(a) == 79 for a in extra.values()), "Wrong ideal operator count")
    for i, pair in enumerate(zip(extra["xi"], extra["Q2"])):
        require(pair not in bank, "Duplicate ideal operator")
        bank[pair] = {name: array[i] for name, array in extra.items()}
    return bank


def predict(model,bank,rows):
    # Retain raw signs only for comparison to archived closure quantities.
    result={k:[] for k in ["truth","nominal","reference"]}
    for row in rows:
        xi,q,t=(row[k] for k in ("xi","Q2_GeV2","t_GeV2"))
        z=bank[(xi,q)]
        for key in result:
            rule="reference" if key=="truth" else key
            f=field(None if key=="truth" else model,z[rule+"_x"],xi,t)
            result[key].append(np.einsum("ocx,xc->o",z[rule+"_weights"],f))
    return {k:np.array(v) for k,v in result.items()}


def export_predictions(path,rows,pred):
    # Eq. (3) convention in the exported plot data. Both components change once.
    data=[]
    for i,row in enumerate(rows):
        record={k:row[k] for k in ("row_id","xi","Q2_GeV2","t_GeV2")}
        for label,scores in pred.items():
            for suffix,value in zip(("ReH","ImH"),-scores[i]):
                record[label+"_"+suffix]=float(value)
        data.append(record)
    table(path,data)


def score(c,model,name,geom,bank,archived,noise,out):
    result = read(DATA / "reference.json")[name]
    selected=result["selected"]
    require(result["task"]==name and result["scored_checkpoint_sha256"]==CHECKPOINTS[name]
            and selected["stage"]==60, "Selected stage mismatch: "+name)
    is_ideal=name==IDEAL
    obs=arr(DATA/(name.rsplit("_s",1)[0]+".npz"))
    labels=("ideal_L0" if is_ideal else "experimental","surface_check")
    stored=arr(c/"analysis/data"/(name+".npz"))
    field_errors=metrics(model,geom["ranges"])
    pol=read(c/"analysis/config/STUDY.json")["polynomiality"]
    rms,refine=check_moments(model,pol,selected["moments"],name)
    poly=norm_rms(moments(model,pol["t_nodes"],48,False))**2
    compare(poly,selected["components"][1],name+" J_poly")
    record=dict(sha256=CHECKPOINTS[name],stage=60,relative_errors=field_errors,
                postfit_moment_RMS=rms,residual_refinement_RMS_192_384=refine,J_poly=poly)
    for i,key in enumerate(labels):
        rows=geom["grids"][key]
        pred=predict(model,bank,rows)
        obs_label=("fit","holdout")[i]
        truth,p=pred["truth"],pred["reference"]
        cff=np.linalg.norm(p-truth,axis=0)/np.linalg.norm(truth,axis=0)
        record[key]={"relative_errors_Re_Im":cff.tolist(),
                     "difference_RMS_nominal_reference":np.sqrt(np.mean((p-pred["nominal"])**2,axis=0)).tolist(),
                     "max_abs_truth_replay":compare(truth,stored["cff_"+obs_label+"_truth"],name+" truth"),
                     "max_abs_CFF_replay":compare(p,stored["cff_"+obs_label+"_pred"],name+" fitted CFFs")}
        if is_ideal:
            for flavor,values in pred.items():
                compare(values,archived[key+"_"+flavor],key+" "+flavor)
            export_predictions(out/(key+"_CFFs.csv"),rows,pred)
        if i==0:
            for col,field_name in [("xi","xi"),("Q2","Q2_GeV2"),("t","t_GeV2"),("mass","mass")]:
                compare(obs[col],np.array([r[field_name] for r in rows]),name+" "+col)
            require(np.array_equal(obs["components"],[0,1] if is_ideal else [0]),name+" components")
            if not is_ideal:
                compare(noise["sigma"],obs["sigma"].ravel(),name+" noise errors")
            target=truth[:,obs["components"]]
            if "_noisy_" in name:
                target=target+noise["noise"][:,None]
            compare(target,obs["y"],name+" original training data")
            j_data=float(np.sum(obs["mass"][:,None]*((pred["nominal"][:,obs["components"]]-target)/obs["sigma"])**2))
            compare(j_data,selected["components"][0],name+" J_data")
            compare(j_data+poly,selected["J"],name+" objective")
            record["J_data"]=j_data
    return record


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True,help="New or empty output directory")
    args=ap.parse_args()
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    require(not any(out.iterdir()), "Use an empty output directory")
    c=args.repo
    for filename, digest in read(DATA / "checksums.json").items():
        require(sha(DATA / filename) == digest, "Input hash mismatch " + filename)
    validate_truth(c,out)
    geometry=read(c/"analysis/config/GEOMETRY.json")
    grids=geometry["grids"]
    for k,n in [("ideal_L0",45),("surface_check",512),("experimental",160)]:
        require(len(grids[k])==n, "Wrong row count for "+k)
    for k in ("xi","Q2_GeV2","u_t"):
        require(set(r[k] for r in grids["ideal_L0"]).isdisjoint(r[k] for r in grids["surface_check"]),
                "Overlapping held-out coordinate "+k)
    bank=load_bank(c)
    reference=arr(DATA/"final_predictions.npz")
    noise=arr(DATA/"Z1_noise.npz")
    summary={}
    for name in CHECKPOINTS:
        print("Replaying",name,flush=True)
        net=weights(c,name)
        summary[name]=score(c,net,name,geometry,bank,reference,noise,out)
    report=[]
    def add(tab,item,value,expected,case):
        decimals=len(expected.partition(".")[-1])
        x=float(100*value)
        tol=.5*10**(-decimals)
        report.append(dict(table=tab,item=item,case=case,reported_percent=expected,
                           computed_percent=x,delta_pp=x-float(expected),tolerance_pp=tol,
                           status="PASS" if abs(x-float(expected))<=tol else "MISMATCH"))
    r=summary[IDEAL]
    for item,expected in [("full","4.90"),("ERBL","5.41"),("DGLAP","4.79"),
                          ("Sigma","78.5"),("T","235"),("Hg","5.90")]:
        add("I",item,r["relative_errors"][item],expected,IDEAL)
    for key,re,im in [("ideal_L0","0.93","1.60"),("surface_check","0.75","2.75")]:
        for item,value,expected in zip(("ReH","ImH"),r[key]["relative_errors_Re_Im"],(re,im)):
            add("I",key+" "+item,value,expected,IDEAL)
    for seed,x,y in [(31,"0.75","32.7"),(43,"3.05","49.2")]:
        for label,expected in [("exact",x),("noisy",y)]:
            name=f"exp_Re_{label}_Z1_s{seed}"
            add("II",label+" full",summary[name]["relative_errors"]["full"],expected,name)
    table(out/"tables.csv",report)
    (out/"diagnostics.json").write_text(json.dumps(dict(
        method="Independent replay from five archived model checkpoints, Z1 input and NLO operator rows",
        scope="The fit and NLO kernels are not rebuilt here. Full native transport limits are outside this replay.",
        CFF_export="Both components carry the single overall conversion to the manuscript convention.",
        RMS="Disjoint 160-xi check over 13 fixed t values, quadrature orders 192 and 384 per region.",
        cases=summary),allow_nan=False,indent=2)+"\n")
    require(all(r["status"]=="PASS" for r in report),"Rounding mismatch, see tables.csv")
    print("Reproduced all 14 Table I and II percentages, 16 Table VI coefficients, 5 objectives and 5 independent moment norms.")
    print("Held-out errors (%)",100*np.array(r["surface_check"]["relative_errors_Re_Im"]))


if __name__=="__main__":
    main()
