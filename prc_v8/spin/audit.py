"""Independent checks on the unpolarized inputs. No data in this script enter the new spin objective."""
from pathlib import Path
import numpy as np
import pandas as pd
from dirac import spin_response,M,ALPHA,NB
base=Path(__file__).resolve().parent
data=base/'inputs'
out=base/'results'
def rms(x):return np.sqrt(np.mean(x*x))

def interference():
    d=pd.read_csv(data/'archived_UU.csv')
    a,_=spin_response(d.k,d.q_squared,d.x_b,d.t,d.phi,even=True)
    orig=d[['U_H','U_E','U_Ht']].values
    alt=d[['U_H_alternate','U_E_alternate','U_Ht_alternate']].values
    h=d[['Pred ReH','Pred ReE','Pred ReHt']].values
    def calc(r):
        return d.BH+d.DVCSsq+np.sum(r*h,axis=1)
    np.testing.assert_allclose(calc(orig),d.original,atol=1.e-12)
    def score(r):
        return rms((calc(r)-d.unp_beam_unp_target_xsec)/d.unp_beam_unp_target_xsec_err)
    print('Unpolarized comparison, rows and settings',len(d),d['Set #'].nunique())
    print('Normalized RMS, archived, trace, alternate Ktilde, reversed interference',
          score(orig),score(a[:,:3]),score(alt),score(-a[:,:3]))
    print('Maximum absolute change per unit CFF, alternate vs trace',
          np.max(abs(alt-a[:,:3]),axis=0))

def dvcs():
    # BM10, Eqs. (1.1), (2.18), (2.22), (2.24), conserving transverse helicity.
    d=pd.read_csv(out/'spin_both_CFF.csv')
    src=pd.read_csv(data/'local_terms.csv').set_index('Set #').loc[d.source_set]
    v,x,q,k=d[['t_GeV2','xB','Q2_GeV2','k_GeV']].values.T
    H,E,T,R=d[['ImH','ImE','ImHt','ReH']].values.T
    f,sigma=src[['Pred dvcs','Pred dvcs Std']].values.T
    u=v/q
    ep=4*M*M*x*x/q
    y=q/(2*M*x*k)
    tau=-v/(4*M*M)
    A=(2-x+x*u)**2
    h=4*(1-x)*(1+x*u)/A
    ht=h+(2+u)*ep/A
    c=x*x*(1+u)**2/A
    e=tau-c
    assert min(e)>0
    norm=NB*ALPHA**3*x/(8*np.pi*q**3*np.sqrt(1+ep))*2*(2-2*y+y*y+ep*y*y/2)/(1+ep)
    # Im Etilde = 0. Minimize the real sector at fixed Re H over remaining CFFs.
    im=norm*(h*H**2+e*E**2-2*c*H*E+ht*T**2)
    low=im+norm*(h-c*c/e)*R**2
    pull=(low-f)/sigma
    print('Nonpositive local constants, maximum signed excess in positive subset',
          sum(f<=0),max(pull[f>0]))
    pd.DataFrame(dict(source_set=d.source_set,local_DVCS=f,local_sd=sigma,imaginary_term=im,
                      minimum_at_fixed_ReH=low,excess_in_local_sd=pull)).to_csv(out/'DVCS_check.csv',index=False)
if __name__=='__main__':
    interference()
    dvcs()
