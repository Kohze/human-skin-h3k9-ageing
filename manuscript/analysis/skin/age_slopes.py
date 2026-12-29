from download import *
import numpy as np
from scipy.stats import rankdata,t as tdist
out=root/'results'
old=root.parent/'fidelity'
def rd(f):return pd.read_csv(f,sep='\t')
def save(x,k):x.to_csv(out/(k+'.tsv'),sep='\t',index=False,float_format='%.10g')
d=rd(data/'samples.tsv')
d['series']=np.where(d.chip<1e10,'punch','blister')
d['row']=d.position.str[1:3].astype(int)
d['col']=d.position.str[-1].astype(int)
b=rd(data/'panel.tsv.gz')
a=rd(old/'results/array_scores.tsv')
w=rd(old/'data/ar_pos.tsv.gz')
idx=np.sort(b['index'].unique())
assert np.array_equal(a[['chr','x','y']],w.loc[idx,['chr','x','y']])
a.index=idx
a['ncg']=w.ncg
a['far']=rd(old/'results/blocks_array.tsv').set_index('index')['500000'].eq(0)
a['m3']=-a.minus_H3K9me3
a['m1']=-a.minus_H3K9me1
a['k9']=a.m3-a.m1
mat=rd(old/'results/array_prior_pairs_both.tsv')
primary=['histone','m3','m1','density']
def arrays():
    m,u,n=np.load(data/'signals.npz')['values'].transpose(1,0,2).astype(float)
    def channel(key,meth):
        return np.where(b.Mg.values if meth else b.Ug.values,d['g'+key].values[:,None],d['r'+key].values[:,None])
    def correct(x,meth):
        return np.maximum(x-channel('back',meth),1)*6000/(channel('n',meth)-channel('back',meth))
    cm,cu=correct(m,True),correct(u,False)
    beta=cm/(cm+cu+100)
    good=(n.min(axis=0)>=3)&((m+u>channel('99',True)+channel('99',False)).all(axis=0))&b.consistent&~b.snp&~b.snp10
    return {'corrected':(beta,b.type.notna()),'raw':(m/(m+u+100),b.type.notna()),'nooffset':(cm/(cm+cu),b.type.notna()),'typeII':(beta,b.type=='II'),'typeI':(beta,b.type=='I'),'strict':(beta,good),'rank':(rankdata(beta,axis=1)/beta.shape[1],b.type.notna()),'intensity':(np.log2(cm+cu),b.type.notna())}
def gaps(y):
    g=a.loc[y.index]
    stats={};support=[]
    for k in ['histone','m3','m1','k9','uniform','minus_input','sequence']+[j for j in a.columns if j.startswith('minus_H')]:
        v=a[k]
        hi=g[k]>=v.quantile(.8)
        lo=g[k]<=v.quantile(.2)
        for label,valid in [('',g.ncg>=3),('_low',g.ncg<=10),('_high',g.ncg>10),('_far',g.far)]:
            if k not in ['histone','m3','m1','k9'] and label:continue
            stats[k+label]=y[hi&valid].mean()-y[lo&valid].mean()
            support.append([k+label,sum(hi&valid),sum(lo&valid)])
    stats['density']=stats['histone_low']-stats['histone_high']
    stats['vsinput']=stats['histone']-stats['minus_input']
    stats['vsuniform']=stats['histone']-stats['uniform']
    ok=mat.high.isin(y.index)&mat.low.isin(y.index)
    stats['matched']=y.loc[mat.loc[ok,'high']].mean()-y.loc[mat.loc[ok,'low']].mean()
    support.append(['matched',sum(ok),sum(ok)])
    return pd.DataFrame(stats),support
def design(dx,adj):
    z=pd.get_dummies(dx.chip.astype(str),dtype=float)
    if adj=='position':z=pd.concat([z,pd.get_dummies(dx.position,drop_first=True,dtype=float)],axis=1)
    if adj=='technical':
        extra=dx[['gn','rn','mmed','umed','gback','rback','lowbeads']]
        z=pd.concat([z,(extra-extra.mean())/extra.std()],axis=1)
    if adj=='nocontrol':z=pd.get_dummies(dx.series,dtype=float)
    return z.to_numpy()
def fit(dx,values,adj='chip',randomize=False):
    age=dx.age.values/10
    z=design(dx,adj)
    X=np.column_stack([z,age])
    inv=np.linalg.pinv(X)
    fit=inv@values.values
    e=values.values-X@fit
    lev=np.sum(X*inv.T,axis=1)
    se=np.sqrt(((e/(1-lev[:,None]))**2).T@inv[-1]**2)
    df=len(age)-X.shape[1]
    q=tdist.ppf(.975,df)
    test=pd.DataFrame({'key':values.columns,'slope':fit[-1],'lo':fit[-1]-q*se,'hi':fit[-1]+q*se,'p':2*tdist.sf(abs(fit[-1]/se),df)})
    if randomize:
        rng=np.random.default_rng(882351)
        perm=np.empty((49999,len(age)))
        for ch in dx.chip.unique():
            ix=dx.chip.values==ch
            perm[:,ix]=age[ix][rng.random((len(perm),sum(ix))).argsort(axis=1)]
        x=age-z@np.linalg.lstsq(z,age,rcond=None)[0]
        V=values[primary].values
        V=V-z@np.linalg.lstsq(z,V,rcond=None)[0]
        null=perm@V/(x@x)
        observed=x@V/(x@x)
        scale=null.std(0)
        stat=np.abs(null/scale)
        for j,k in enumerate(primary):
            test.loc[test.key==k,'pperm']=(1+(abs(null[:,j])>=abs(observed[j])-1e-10).sum())/50000
            test.loc[test.key==k,'pmax']=(1+(stat.max(1)>=abs(observed[j]/scale[j])-1e-10).sum())/50000
    return test
def run():
    tables=[];px=[];support=[]
    for method,(vals,inc) in arrays().items():
        y=pd.DataFrame(vals.T)[inc].groupby(b['index']).mean()
        scores,sup=gaps(y)
        scores*=1 if method=='intensity' else 100
        px.append(pd.concat([d,scores],axis=1).assign(method=method))
        support.extend([[method,sum(inc),len(y),*x] for x in sup])
        for series,u in [('all',d),*d.groupby('series')]:
            for adj in ['chip','position','technical','nocontrol']:
                stat=fit(u,scores.loc[u.index],adj,adj=='chip' and method=='corrected')
                tables.append(stat.assign(method=method,series=series,adjust=adj,n=len(u)))
        if method=='corrected':
            for chip in d.chip.unique():
                u=d[d.chip!=chip]
                tables.append(fit(u,scores.loc[u.index]).assign(method='omit',series=str(chip),adjust='chip',n=len(u)))
    f=pd.concat(tables)
    save(f,'age_slopes');save(pd.concat(px),'sample_scores')
    save(pd.DataFrame(support,columns='method probes windows model high low'.split()),'coverage')
    print(f[(f.method=='corrected')&(f.adjust=='chip')&f.key.isin(primary+['uniform','minus_input','matched','vsinput','k9'])].round(5).to_string(index=False))
if __name__=='__main__':run()
