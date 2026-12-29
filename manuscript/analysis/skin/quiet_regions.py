"""Fixed original reference tails under progressively more restrictive annotations."""
from external_test import *
from age_slopes import w,old
import external_verify as check
from scipy.stats import t as tdist

def cohorts():
    raw=pd.DataFrame(arrays()['corrected'][0].T,index=b.probe,columns=d.index)
    common=raw.index
    extra={k:load(k) for k in ('tape','tape_revision','biopsy')}
    for dx,y in extra.values():common=common[common.isin(y.dropna().index)]
    assert len(common)==10387
    for series in ['blister','punch']:
        dx=d[d.series==series].copy()
        dx['sex']='F'
        extra[series]=(dx,raw[dx.index])
    for name,(dx,y) in extra.items():yield name,dx,windows(y.loc[common])

def sets(ids):
    view=w.loc[ids]
    rr=rd(old/'data/ar_encode.tsv.gz').loc[ids]
    peaks='Pol2 CTCF H2A.Z H3K4me1 H3K4me3 H3K27ac H3K36me3 H3K79me2 H3K9ac'.split()
    pv=rr[[k+'_peak' for k in peaks]]
    assert pv.notna().all().all() and (pv>=0).all().all()
    silent=view.state15==1000
    strict=silent&(view.ambigwide==0)&(view.blackwide==0)&pv.eq(0).all(1)
    return dict(shared=view.state15.notna(),state15=silent,strict=strict,remote=strict&(view.far_genic==0))

def main():
    allrows=[];counts=[];contrast=[]
    controls=rd(out/'external_controls.tsv')
    for s,dx,y in cohorts():
        assert len(y)==7401 and y.notna().all().all()
        adj='position' if s in ('blister','biopsy') else 'slide'
        original=gap_scores(y)[0].k9
        for scope,keep in sets(y.index).items():
            data=y.loc[keep]
            panel=pd.DataFrame(index=y.columns)
            for key in ['k9','m3','m1','minus_input']:
                v=a[key]
                H=v>=v.quantile(.80)
                L=v<=v.quantile(.20)
                def tails(m):
                    hi=m.loc[H.reindex(m.index)]
                    lo=m.loc[L.reindex(m.index)]
                    return hi.mean(0)-lo.mean(0),len(hi),len(lo)
                val,h,l=tails(data)
                if s=='tape':counts.append([scope,key,len(data),h,l])
                if min(h,l)>0:panel[key]=val
                if scope!='shared' and key=='k9':
                    other,h2,l2=tails(y.loc[~keep])
                    if min(h,l,h2,l2)>0:
                        panel['other']=other
                        panel['vs_other']=val-other
                        panel['vs_all']=val-original
            assert np.isfinite(panel.values).all()
            panel['vs_input']=panel.k9-panel.minus_input
            results=estimate(dx,panel,adj,s=='biopsy')
            independent,_=check.model(dx,panel.k9,adj,s=='biopsy')
            check.check(independent,results.query("key=='k9'").iloc[0][['n','slope','lo','hi']])
            if scope=='shared':
                check.check(original,panel.k9)
                expected=controls.query("study==@s and panel=='shared' and key=='k9'").iloc[0]
                check.check(independent,expected[['n','slope','lo','hi']])
            allrows.append(results.assign(study=s,panel=scope,adjust=adj))
    z=pd.concat(allrows)
    write(z,'quiet')
    sizes=pd.DataFrame(counts,columns='panel key windows high low'.split())
    write(sizes,'quiet_counts')
    more=controls.query("panel=='women39_76'")
    for (scope,key),u in pd.concat([z,more]).groupby(['panel','key']):
        if key not in ('k9','m3','m1','minus_input','vs_input'):continue
        for first,second in [('blister','biopsy'),('tape','biopsy'),('tape','blister')]:
            if scope=='women39_76' and first!='blister':continue
            t=u.set_index('study')
            left,right=t.loc[first],t.loc[second]
            delta=left.slope-right.slope
            v1=left.se**2;v2=right.se**2
            se=np.sqrt(v1+v2)
            df=(v1+v2)**2/(v1**2/left.df+v2**2/right.df)
            half=se*tdist.ppf(.975,df)
            contrast.append([scope,key,first,second,left.slope,right.slope,delta,se,df,delta-half,delta+half])
    contrasts=pd.DataFrame(contrast,columns='panel key first second slope_first slope_second difference se df lo hi'.split())
    write(contrasts,'between')
    print(sizes.query("key=='k9'").to_string(index=False))
    print(z.query("key=='k9'").pivot(index='study',columns='panel',values='slope').round(3))
    print(contrasts.query("key=='k9' and first=='blister'").round(3).to_string(index=False))
if __name__=='__main__':main()

