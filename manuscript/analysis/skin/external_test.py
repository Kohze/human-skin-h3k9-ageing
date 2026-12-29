"""Independent external tests on the fixed human reference. See Followup-plan.md."""
from age_slopes import a,b,data,arrays,d,rd,out
import numpy as np,pandas as pd
from scipy.stats import t as tdist
from scipy.linalg import qr
def load(k):
    u=rd(data/('new_'+k+'_meta.tsv')).set_index('code')
    x=np.load(data/('new_'+k+'.npz'))
    assert np.array_equal(u.index,x['codes'])
    y=pd.DataFrame(x['beta'],index=x['probe'],columns=x['codes']).groupby(level=0).mean()
    if k!='biopsy':
        qc=rd(data/'new_tape_qc.tsv').set_index('code')
        u=u.loc[u.index.isin(qc.index[qc.pass_qc=='Y'])].copy()
        assert len(u)==(89 if k=='tape' else 19)
        assert np.array_equal(qc.loc[u.index].age,u.age)
        assert np.array_equal(qc.loc[u.index].barcode,u.chip.astype(str)+'_'+u.position)
        assert np.array_equal(qc.loc[u.index].sex,u.sex)
        u['ct']=qc.loc[u.index].ct
        u['yield_ng']=qc.loc[u.index].input_ng
    return u,y.loc[:,u.index]
def eligible(k,y):
    main=y.loc[y.notna().mean(axis=1)>=.95]
    fixed=y.dropna()
    views={'main':main,'complete':fixed}
    if k=='tape':
        allowed=rd(data/'new_tape_highconfidence.tsv').probe
        views['filtered']=fixed.loc[fixed.index.isin(allowed)]
        dat=np.load(data/'new_tape.npz')
        copies=pd.Series(dat['probe']).value_counts()
        views['single_design']=fixed.loc[fixed.index.isin(copies[copies==1].index)]
    return views
def windows(y):
    g=b.set_index('probe').loc[y.index,'index']
    assert len(g)==len(y) and g.notna().all()
    return y.groupby(g).mean()*100
def gap_scores(y):
    scores={};sizes=[]
    for label in ('k9','m3','m1','minus_input','histone','uniform'):
        v=a[label]
        x=v.loc[y.index]
        for tag,flag in [('',x.notna()),('_low',a.loc[y.index].ncg<=10),('_high',a.loc[y.index].ncg>10)]:
            if tag and label!='histone':continue
            high=y[(x>=v.quantile(.8))&flag]
            low=y[(x<=v.quantile(.2))&flag]
            scores[label+tag]=high.mean(axis=0)-low.mean(axis=0)
            sizes.append([label+tag,len(high),len(low),high.count().min(),low.count().min()])
    scores['density']=scores['histone_low']-scores['histone_high']
    scores['vs_input']=scores['k9']-scores['minus_input']
    scores['vs_five']=scores['k9']-scores['histone']
    return pd.DataFrame(scores),sizes
def pair_scores(y):
    assert y.notna().all().all()
    g=a.loc[y.index].copy()
    g['coord']=g.chr.str[3:].astype('int64')*10**9+g.x
    g=g.sort_values('coord')
    coord=g.coord.values
    K=a.k9.rank(pct=True).loc[g.index].values*np.sqrt(12)
    out0={};support=[]
    for lo,hi in [(1,50),(50,100),(100,200),(200,400),(400,800),(800,1600),(1600,3200),(3200,6400),(6400,12800)]:
        l,r=[np.searchsorted(coord,coord+k*1000) for k in (lo,hi)]
        n=r-l
        i=np.repeat(np.arange(len(n)),n)
        j=np.repeat(l-n.cumsum()+n,n)+np.arange(len(i))
        assert np.all(g.chr.to_numpy()[i]==g.chr.to_numpy()[j])
        v=K[i]-K[j]
        coeff=(np.bincount(i,weights=v,minlength=len(n))-np.bincount(j,weights=v,minlength=len(n)))/(v@v)
        out0['kb'+str(lo)]=coeff@y.loc[g.index].to_numpy()
        support.append([lo,hi,len(i),len(np.unique(np.r_[i,j]))])
    out0['far_minus_mid']=out0['kb3200']-out0['kb100']
    return pd.DataFrame(out0,index=y.columns),support
def design(dx,adjust):
    u=dx.copy()
    if adjust=='one_family':
        u=u[~u.family.duplicated()].copy()
    if adjust=='singletons':
        u=u[u.family.map(u.family.value_counts())==1].copy()
    if adjust=='slide_singles_removed' or adjust not in ('unadjusted','sex_only'):
        u=u[u.chip.map(u.chip.value_counts())>1].copy()
        X=pd.get_dummies(u.chip.astype(str),dtype=float)
    else:X=pd.DataFrame({'intercept':np.ones(len(u))},index=u.index)
    if adjust not in ('unadjusted',) and 'sex' in u and u.sex.nunique()>1:
        X['male']=(u.sex=='M').astype(float)
    if adjust in ('position','technical','one_family','singletons'):
        X=pd.concat([X,pd.get_dummies(u.position,drop_first=True,dtype=float)],axis=1)
    if adjust=='technical':
        for k in ['panel_call','ct','yield_ng']:
            if k in u and u[k].std()>1e-8:X[k]=(u[k]-u[k].mean())/u[k].std()
    # Remove any exact redundant nuisance column and document the actual rank.
    X=X.to_numpy()
    idx=qr(X,pivoting=True,mode='economic')[2][:np.linalg.matrix_rank(X)]
    X=X[:,idx]
    return u,X
def estimate(dx,values,adjust='slide',cluster=False):
    u,Z=design(dx,adjust)
    Y=values.loc[u.index].to_numpy()
    assert np.isfinite(Y).all()
    age=u.age.to_numpy()/10
    X=np.column_stack([Z,age])
    n,k=X.shape
    assert np.linalg.matrix_rank(X)==k
    proj=np.linalg.pinv(X)
    coef=proj@Y
    residual=Y-X@coef
    lever=(X*proj.T).sum(1)
    agesd=np.linalg.norm(age-Z@np.linalg.lstsq(Z,age,rcond=None)[0])/np.sqrt(n)
    if cluster:
        G=pd.factorize(u.family)[0]
        M=len(set(G))
        df=M-1
        factor=M/(M-1)*(n-1)/(n-k)
        score=np.zeros((M,Y.shape[1]))
        np.add.at(score,G,residual*proj[-1,:,None])
        se=np.sqrt(factor*(score**2).sum(0))
    else:
        M=n
        if lever.max()>=.999999:raise ValueError((adjust,'unit leverage',n,k))
        df=n-k
        se=np.sqrt(((residual*proj[-1,:,None]/(1-lever[:,None]))**2).sum(0))
    q=tdist.ppf(.975,df)
    return pd.DataFrame(dict(key=values.columns,n=n,groups=M,slides=u.chip.nunique(),parameters=k,age_residual_sd=10*agesd,max_leverage=lever.max(),df=df,slope=coef[-1],se=se,lo=coef[-1]-q*se,hi=coef[-1]+q*se,p=2*tdist.sf(np.abs(coef[-1]/se),df)))
def write(z,name):z.to_csv(out/('external_'+name+'.tsv'),sep='\t',float_format='%.11g',index=False)
def main():
    stats=[];support=[];pc=[];diagnostics=[];profile=[];windowsizes=[]
    original=pd.DataFrame(arrays()['corrected'][0].T,index=b.probe,columns=d.index)
    common=original.index
    for series in ['tape','tape_revision','biopsy']:
        dx,values=load(series)
        studies=eligible(series,values)
        common=common.intersection(studies['complete'].index)
    for series in ['tape','tape_revision','biopsy']:
        dx,values=load(series)
        studies=eligible(series,values)
        studies['intersection']=values.loc[common]
        for tag,z in studies.items():
            y=windows(z)
            window,sc=gap_scores(y)
            support.extend([[series,tag,len(z),len(y),*r] for r in sc])
            windowsizes.append([series,tag,len(z),len(y),z.isna().mean().mean(),y.isna().mean().mean()])
            tasks=[window]
            if tag in ('complete','intersection','filtered'):
                p0,counts=pair_scores(y)
                tasks.append(p0)
                pc.extend([[series,tag,*r] for r in counts])
            vals=pd.concat(tasks,axis=1)
            profile.append(vals.reset_index(names='code').assign(study=series,panel=tag))
            models=['unadjusted','sex_only','slide','position']
            if series=='tape':models+=['technical']
            if series=='biopsy':models+=['one_family','singletons']
            for model in models:
                test=estimate(dx,vals,model,cluster=series=='biopsy' and model not in ('one_family','singletons'))
                stats.append(test.assign(study=series,panel=tag,adjust=model))
            if tag in ('complete','main'):
                for chip in dx.chip.unique():
                    t=estimate(dx[dx.chip!=chip],vals,'position' if series=='biopsy' else 'slide',cluster=series=='biopsy')
                    diagnostics.append(t[['key','n','slope']].assign(study=series,panel=tag,omit=chip))
        # Same fixed probe set in the original cohort, without any fitting to the new data.
        for tag in ('complete','intersection'):
            vals=windows(original.loc[studies[tag].index])
            win,sc=gap_scores(vals)
            pair,counts=pair_scores(vals)
            for key,sub,adj in [('punch',d[d.series=='punch'],'slide'),('blister',d[d.series=='blister'],'position'),('both',d,'slide')]:
                test=estimate(sub,pd.concat([win,pair],axis=1),adj)
                stats.append(test.assign(study=key,panel=series+'_'+tag,adjust=adj))
    z=pd.concat(stats,ignore_index=True)
    write(z,'results')
    write(pd.DataFrame(support,columns='study panel probes windows score high low min_high min_low'.split()),'coverage')
    write(pd.DataFrame(pc,columns='study panel lo hi pairs windows'.split()),'pairs')
    write(pd.DataFrame(windowsizes,columns='study panel probes windows missing_probe missing_window'.split()),'panels')
    write(pd.concat(diagnostics),'influence')
    write(pd.concat(profile),'scores')
    print(z.query("((study=='biopsy' and adjust=='position') or (study in ['tape','tape_revision'] and adjust=='slide')) and panel in ['main','complete'] and key in ['k9','m1','m3','far_minus_mid','kb1','kb3200','kb100','vs_input']")[['study','panel','key','n','slope','lo','hi']].round(4).to_string(index=False))
if __name__=='__main__':main()
