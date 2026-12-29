"""Translate the same 11-bin exclusion without changing the rank universe or pair panel."""
from adult import *
from scipy.stats import rankdata
def weights(y,H,lo,hi):
 g=a.loc[y.index]
 pos=(g.chr.str[3:].astype('int64')*10**9+g.x).to_numpy()//1000
 ix=np.argsort(pos)
 pos=pos[ix]
 rows=a.index.get_indexer(y.index)[ix]
 l,h=[np.searchsorted(pos,pos+t) for t in (lo,hi)]
 m=h-l
 i=np.repeat(np.arange(len(rows)),m)
 j=np.repeat(l-m.cumsum()+m,m)+np.arange(len(i))
 def fit(v):
    diff=v[rows[i]]-v[rows[j]]
    w=np.bincount(i,diff,minlength=len(ix))-np.bincount(j,diff,minlength=len(ix))
    return w/(diff@diff)
 return y.iloc[ix].to_numpy().T@np.stack([fit(h) for h in H]).T
def main():
 X,r,raw=maps()
 Y=windows(pd.DataFrame(arrays()['corrected'][0].T,index=b.probe,columns=d.index))
 items=[(Y,[('pooled',d,'slide'),('blister',d[d.series=='blister'],'position'),('punch',d[d.series=='punch'],'slide')])]
 for k in ('tape','tape_revision','biopsy'):
    u,v=load(k)
    items.append((windows(v.dropna()),[(k,u,'position' if k=='biopsy' else 'slide')]))
 offsets=np.arange(-45,46)
 total=X.sum(1)
 def measure(offset):
    Z=X[:,abs(r-offset)>5,:].mean(1)
    return rankdata(np.log2(.1+Z[:,0])-np.log2(.1+Z[:,1]))*np.sqrt(12)/len(Z)
 H=np.stack([measure(o) for o in offsets])
 out=[]
 for y,models in items:
    for lo,hi in [(1,50),(3200,6400)]:
        vals=weights(y,H,lo,hi)
        f=pd.DataFrame(vals,index=y.columns,columns=[str(o) for o in offsets])
        # Average over all offsets whose excluded segment is disjoint from the original segment.
        f['other']=vals[:,abs(offsets)>=11].mean(axis=1)
        f['difference']=f['0']-f['other']
        for series,u,adjust in models:
            res=estimate(u,f,adjust,series=='biopsy')
            out.append(res.assign(series=series,lo_kb=lo))
 t=pd.concat(out)
 t.to_csv(D/'move.tsv',sep='\t',index=False,float_format='%.11g')
 print(t[t.key.isin(['0','other','difference'])].pivot(index=['series','lo_kb'],columns='key',values='slope'))
 print(t[t.key=='difference'][['series','lo_kb','lo','hi']])
if __name__=='__main__':main()
