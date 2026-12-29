"""Exploratory paired-window analysis. All choices of windows are independent of donor outcomes."""
import quiet_regions as q
import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment
def match(pos,high,low,limit,same):
    a=pos.loc[high]
    b=pos.loc[low]
    gap=abs(a.clearance_bp.to_numpy()[:,None]-b.clearance_bp.to_numpy()[None,:])
    ok=(gap<=limit)
    if same:ok &= a.chr.to_numpy()[:,None]==b.chr.to_numpy()[None,:]
    # One invalid assignment must cost more than all possible valid assignments combined.
    cost=np.where(ok,gap,(min(gap.shape)+1)*(limit+1))
    i,j=linear_sum_assignment(cost)
    use=ok[i,j]
    i,j=i[use],j[use]
    assert len(set(i))==len(set(j))==len(i)
    return a.index[i],b.index[j],gap[i,j]
def main():
    pos=q.rd(q.data/'gene_clearance.tsv.gz').query("panel=='array'").set_index('row')
    data=list(q.cohorts())
    ids=data[0][-1].index
    strict=q.sets(ids)['strict']
    pos=pos.loc[ids[strict]]
    pos=pos.sort_index()
    assert len(pos)==1666
    f=[];pairs=[];scores={}
    for key in ['k9','minus_input']:
        v=q.a[key]
        h=pos.index[v.loc[pos.index]>=v.quantile(.80)]
        l=pos.index[v.loc[pos.index]<=v.quantile(.20)]
        if key=='k9':assert len(h)==331 and len(l)==241
        for same in [True,False]:
            for limit in [1000,5000,10000]:
                H,L,gap=match(pos,h,l,limit,same)
                pairs.extend([[key,same,limit,i,j,d] for i,j,d in zip(H,L,gap)])
                for name,dx,y in data:
                    z=pd.DataFrame(index=y.columns)
                    z['matched']=y.loc[H].mean()-y.loc[L].mean()
                    z['original']=y.loc[h].mean()-y.loc[l].mean()
                    z['change']=z.matched-z.original
                    if key=='k9':
                        scores[name,same,limit]=z.matched
                    else:
                        z['k9_minus_input_control']=scores[name,same,limit]-z.matched
                    adj='position' if name in ('blister','biopsy') else 'slide'
                    m=q.estimate(dx,z,adj,name=='biopsy')
                    for which in z:
                        val,_=q.check.model(dx,z[which],adj,name=='biopsy')
                        q.check.check(val,m[m.key==which].iloc[0][['n','slope','lo','hi']])
                    f.append(m.assign(study=name,reference=key,same_chromosome=same,limit_bp=limit,pairs=len(H),median_gap_bp=np.median(gap),max_gap_bp=gap.max(),chromosomes=pos.loc[H,'chr'].nunique()))
    out=pd.concat(f)
    base=q.rd(q.out/'external_quiet.tsv').query("panel=='strict'")
    for (ref,study),g in out.query("key=='original'").groupby(['reference','study']):
        assert np.allclose(g.slope,base[(base.study==study)&(base.key==ref)].slope.iloc[0],atol=1e-8)
    for k,g in [('Distance-matches',pd.DataFrame(pairs,columns='reference same_chromosome limit_bp high_row low_row gap_bp'.split())),('Matched-slopes',out)]:
        g.to_csv(q.out.parent/(k+'.tsv'),sep='\t',index=False,float_format='%.10g')
    print(out.query("key=='k9_minus_input_control' and same_chromosome and limit_bp==5000")[['study','slope','lo','hi']].round(5).to_string(index=False))
    print(out.query("reference=='k9' and same_chromosome and limit_bp==5000 and key!='original'").round(4).to_string(index=False))
if __name__=='__main__':main()
