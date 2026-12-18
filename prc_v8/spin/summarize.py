"""Combine the angular and paired-asymmetry scores in one table."""
from pathlib import Path
import pandas as pd
out=Path(__file__).resolve().parent/'results'
rows=[]
for path in sorted(out.glob('*_model.npz')):
    key=path.name[:-10]
    a=pd.read_csv(out/(key+'_metrics.csv'))
    b=pd.read_csv(out/(key+'_pair_metrics.csv'))
    val=a.merge(b,on='case',validate='one_to_one')
    assert len(val)==1 and val.case.iloc[0]==key
    rows.append(val)
d=pd.concat(rows,ignore_index=True).sort_values('case')
d.to_csv(out/'comparison.csv',index=False)
print(d[['case','Re_RMS','total_angular','E12-06-114_proj','E12-06-114_below','primary','positive_ImH','median_abs_ImE','median_abs_ImHt']].round(4).to_string(index=False))
