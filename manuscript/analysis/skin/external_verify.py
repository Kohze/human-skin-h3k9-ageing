"""Independent checks for the follow-up analyses. Compares OLS fits to statsmodels."""
from external_test import *
import statsmodels.api as sm
from itertools import combinations,product
from pathlib import Path
from scipy.stats import rankdata
root=Path(__file__).resolve().parent
def read(k):return rd(out/(k+'.tsv'))
def check(x,y,tol=4e-8):
    np.testing.assert_allclose(np.asarray(x,float),np.asarray(y,float),atol=tol,rtol=0)
def export(name,z):z.to_csv(root/'figure-data'/(name+'.tsv'),sep='\t',float_format='%.11g',index=False)
def model(dx,Y,adj,cluster):
    u=dx.copy()
    if adj in ('one_family','singletons'):
        if adj=='one_family':u=u.drop_duplicates('family')
        else:u=u[~u.family.duplicated(keep=False)]
    if adj not in ('unadjusted','sex_only'):
        u=u[u.groupby('chip').age.transform('size')>1]
    cols=['age']
    if adj not in ('unadjusted','sex_only'):cols.append('chip')
    if adj in ('position','technical','one_family','singletons'):cols.append('position')
    if adj!='unadjusted' and 'sex' in u and u.sex.nunique()>1:cols.append('sex')
    if adj=='technical':cols+=['panel_call','ct','yield_ng']
    x=u[cols].copy()
    if 'chip' in x:x['chip']=x.chip.astype(str)
    x.age=x.age/10
    x=sm.add_constant(pd.get_dummies(x,drop_first=True,dtype=float))
    theory=Y.loc[x.index]
    res=sm.OLS(theory,x).fit(cov_type='cluster' if cluster else 'HC3',cov_kwds=dict(groups=u.family) if cluster else {},use_t=True)
    age=u.age
    Z=x.drop(columns='age')
    def residual(w):return w-sm.OLS(w,Z).fit().fittedvalues
    rx,ry=residual(age),residual(theory)
    check(res.params.age,10*np.dot(rx,ry)/np.dot(rx,rx))
    return np.r_[len(x),res.params.age,res.conf_int().loc['age']],pd.DataFrame(dict(age=rx,score=ry))
def run():
    results=read('external_results')
    aux=read('external_controls')
    masks=read('external_mask')
    pos=rd(data/'new_positive.tsv').set_index('code')
    common=b.probe
    tasks=[]
    for k in ('tape','tape_revision','biopsy'):
        u,beta=load(k)
        common=common[common.isin(beta.dropna().index)]
    assert len(common)==10387
    chart=[];resid=[];checks=[]
    for k in ('punch','blister','tape','tape_revision','biopsy'):
        adj='position' if k in ('blister','biopsy') else 'slide'
        clustered=k=='biopsy'
        if k in ('punch','blister'):
            u=d[d.series==k].copy()
            u['sex']='F';u['family']=u.index
            full=pd.DataFrame(arrays()['corrected'][0].T,index=b.probe,columns=d.index)
            beta=full[u.index]
        else:
            u,beta=load(k)
        for label in ('main','shared'):
            probe=beta.loc[common] if label=='shared' else beta[beta.isna().sum(1)<=len(u)*.05]
            tab=probe.assign(region=b.set_index('probe').loc[probe.index,'index']).groupby('region').mean()
            key=a.k9
            high=key.nlargest(3234).index.intersection(tab.index)
            low=key.nsmallest(3234).index.intersection(tab.index)
            gap=100*(tab.loc[high].mean()-tab.loc[low].mean())
            v,xy=model(u,gap,adj,clustered)
            if label=='main' and k in ('punch','blister'):
                ref=read('age_slopes').query("method=='corrected' and key=='k9' and series==@k")
                ref=ref[ref.adjust==('position' if k=='blister' else 'chip')].iloc[0]
                check(v[1:],ref[['slope','lo','hi']])
            else:
                which=aux if label=='shared' else results
                row=which.query("study==@k and panel==@label and key=='k9' and adjust==@adj").iloc[0]
                check(v,row[['n','slope','lo','hi']])
            chart.append([k,label,adj,*v])
            if label=='main' and k in ('tape','biopsy'):resid.append(xy.reset_index(drop=True).assign(study=k))
            if label=='main' and k in ('tape','biopsy','tape_revision'):
                for ad in results.query("study==@k and panel=='main' and key=='k9'").adjust:
                    q,_=model(u,gap,ad,clustered and ad not in ('one_family','singletons'))
                    row=results.query("study==@k and panel=='main' and key=='k9' and adjust==@ad").iloc[0]
                    check(q,row[['n','slope','lo','hi']])
                    checks.append([k,ad,'k9',*q])
                q,_=model(u,pos.loc[u.index,'cg16867657']*100,adj,clustered)
                row=aux.query("study==@k and panel=='positive'").iloc[0]
                check(q,row[['n','slope','lo','hi']])
        # Explicit chromosome-specific pair differences on the complete panel.
        eligible=beta.dropna()
        Y=windows(eligible)
        if k in ('punch','blister'):continue
        X=a.k9.rank(pct=True)*np.sqrt(12)
        scores={}
        for lo,hi in [(1,50),(100,200),(3200,6400)]:
            numerator=np.zeros(len(u));den=0;count=0
            for chrom,chunk in a.loc[Y.index].groupby('chr'):
                x=chunk.x.values.astype('int64')
                sep=x[None,:]-x[:,None]
                i,j=np.where((sep>=1000*lo)&(sep<1000*hi))
                dx=X.loc[chunk.index].to_numpy()[i]-X.loc[chunk.index].to_numpy()[j]
                y=Y.loc[chunk.index].to_numpy()
                numerator+=dx@(y[i]-y[j])
                den+=dx@dx
                count+=len(i)
            scores['kb'+str(lo)]=pd.Series(numerator/den,index=u.index)
            assert read('external_pairs').query("study==@k and panel=='complete' and lo==@lo").iloc[0].pairs==count
        scores['far_minus_mid']=scores['kb3200']-scores['kb100']
        for key,v in scores.items():
            val,_=model(u,v,adj,clustered)
            row=results.query("study==@k and panel=='complete' and key==@key and adjust==@adj").iloc[0]
            check(val,row[['n','slope','lo','hi']])
            checks.append([k,adj,key,*val])
    export('H5a',pd.DataFrame(chart,columns='study panel adjust n slope lo hi'.split()))
    export('H5bc',pd.concat(resid))
    write(pd.DataFrame(checks,columns='study adjust key n slope lo hi'.split()),'audit')
    print('Follow-up cohorts and intervals checked',flush=True)

if __name__=='__main__':run()
