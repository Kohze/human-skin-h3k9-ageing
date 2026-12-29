"""Follow the strict full array windows through the shared probe restrictions."""
import quiet_regions as q
import pandas as pd
import numpy as np
from itertools import combinations
def main():
    a=q.a
    probes=q.b.set_index('probe')['index']
    assert probes.index.is_unique
    pos=q.rd(q.data/'gene_clearance.tsv.gz').query("panel=='array'").set_index('row').loc[a.index]
    assert np.array_equal(a.x,pos.x)
    cohorts={k:q.load(k)[1] for k in ('tape','tape_revision','biopsy')}
    rules={'listed':lambda x:x.index,'95pct':lambda x:x.index[x.notna().mean(axis=1)>=.95],'complete':lambda x:x.dropna().index}
    strict=q.sets(a.index)['strict']
    upper=strict&(a.k9>=a.k9.quantile(.80))
    lower=strict&(a.k9<=a.k9.quantile(.20))
    rows=[]
    for rule,fn in rules.items():
        for n in range(4):
            for subset in combinations(cohorts,n):
                keep=probes
                for k in subset:keep=keep[keep.index.isin(fn(cohorts[k]))]
                windows=a.index.isin(keep)
                for kb in (10,50,100):
                    ok=windows&(pos.clearance_bp>=1000*kb)
                    rows.append([rule,'+'.join(subset) or 'original',len(keep),windows.sum(),kb,(ok&upper).sum(),(ok&lower).sum()])
    df=pd.DataFrame(rows,columns='criterion restricted_by probes windows kb upper lower'.split())
    print(df.query("kb==100").to_string(index=False))
    assert df.iloc[-1].tolist()[2:]==[10387,7401,100,70,0]
    assert df.iloc[2].lower==9
    full=q.out.parent
    df.to_csv(full/'Probe-selection.tsv',sep='\t',index=False)
    detail=probes[probes.isin(a.index[lower&(pos.clearance_bp>=100000)])].reset_index()
    detail['gene_distance_bp']=detail['index'].map(pos.clearance_bp)
    for k,y in cohorts.items():
        detail[k+'_nonmissing']=detail.probe.map(y.notna().sum(axis=1)).astype('Int64')
        detail[k+'_n']=len(y.columns)
    print(detail.iloc[:,:-1].to_string(index=False))
    detail.to_csv(full/'Lost-probes.tsv',sep='\t',index=False,na_rep='absent')
if __name__=='__main__':main()
