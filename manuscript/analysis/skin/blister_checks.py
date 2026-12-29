"""Independent least squares check with one complete slide removed in turn."""
import quiet_regions as q
import numpy as np
import pandas as pd
from scipy.stats import t

def main():
    raw=pd.DataFrame(q.arrays()['corrected'][0].T,index=q.b.probe,columns=q.d.index)
    y=q.windows(raw)
    assert len(y)==16170
    gaps=q.gap_scores(y)[0]
    d=q.d[q.d.series=='blister'].copy()
    assert len(d)==60 and pd.crosstab(d.chip,d.position).eq(1).all().all()
    rows=[]
    for omit in [None]+sorted(d.chip.unique()):
        u=d if omit is None else d[d.chip!=omit]
        X=np.column_stack([np.ones(len(u)),pd.get_dummies(u.chip.astype(str),drop_first=True),
                           pd.get_dummies(u.position,drop_first=True),u.age/10]).astype(float)
        assert np.linalg.matrix_rank(X)==X.shape[1]
        A=np.linalg.solve(X.T@X,X.T)
        for k in ['m3','m1','k9','minus_input','k9_minus_inverse_input']:
            z=(gaps[k] if k in gaps else gaps.k9-gaps.minus_input).loc[u.index].to_numpy()
            beta=A@z
            e=(z-X@beta)/(1-(X*A.T).sum(1))
            radius=t.ppf(.975,len(u)-len(beta))*np.linalg.norm(e*A[-1])
            rows.append(dict(omit='none' if omit is None else str(omit),n=len(u),gap=k,slope=beta[-1],
                             lower=beta[-1]-radius,upper=beta[-1]+radius))
    r=pd.DataFrame(rows)
    np.testing.assert_allclose(r.query("gap=='k9' and n==60")[['slope','lower','upper']].values[0],[-.414,-.657,-.171],atol=.0005)
    print(r.pivot(index='omit',columns='gap',values='slope').round(5).to_string())
    r.to_csv('Blister-checks.tsv',sep='\t',index=False,float_format='%.10g')
if __name__=='__main__':main()
