"""Exact boundary decomposition for differences of ranks of log ratios."""
from pathlib import Path
import sys
D=Path(__file__).parent.resolve()
sys.path.insert(0,str(D.parent/'skin'))
from partner_mask import maps,windows,arrays,a,b,d,load,estimate
import numpy as np,pandas as pd
def decompose(y,X,r,raw,lo,hi):
 g=a.loc[y.index]
 pos=(g.chr.str[3:].astype('int64')*10**9+g.x).to_numpy()//1000
 ix=np.argsort(pos)
 pos=pos[ix]
 rows=a.index.get_indexer(y.index)[ix]
 l,h=[np.searchsorted(pos,pos+t) for t in (lo,hi)]
 m=h-l
 i=np.repeat(np.arange(len(rows)),m)
 j=np.repeat(l-m.cumsum()+m,m)+np.arange(len(i))
 L,R=rows[i],rows[j]
 assert (a.chr.values[L]==a.chr.values[R]).all()
 # Only nonshared bins survive in differences of the two rectangular sums.
 outer=X.sum(1)/90
 centre=X[:,abs(r)<=5].sum(1)/90
 base=.1+outer-centre
 log=np.log2(base)
 rank=a.k9.rank().to_numpy()*np.sqrt(12)/len(a)
 diff=rank[L]-rank[R]
 def secant(delta,x,fallback):
    return np.divide(delta,x,out=np.broadcast_to(fallback,x.shape).copy(),where=np.abs(x)>1e-10)
 dlog=secant(log[L]-log[R],base[L]-base[R],1/(base[L]*np.log(2)))
 bal=log[:,0]-log[:,1]
 dr=secant(diff,bal[L]-bal[R],np.zeros(len(diff)))
 def term(v):
    u=dlog*(v[L]-v[R])
    return dr*(u[:,0]-u[:,1])
 edge=term(outer)
 hole=-term(centre)
 # Degenerate rank ties can reflect archived track precision. Keep them separate.
 rest=diff-edge-hole
 z=y.iloc[ix].to_numpy()
 def slope(v):
    w=np.bincount(i,v,minlength=len(z))-np.bincount(j,v,minlength=len(z))
    return w@z/(diff@diff)
 dct={k:slope(v) for k,v in [('total',diff),('outer',edge),('exclusion',hole),('precision',rest)]}
 assert np.max(abs(dct['precision']))<1e-5
 np.testing.assert_allclose(dct['total'],dct['outer']+dct['exclusion']+dct['precision'],atol=1e-10)
 return pd.DataFrame(dct,index=y.columns),[len(i),np.max(abs(rest)),np.sqrt(np.mean(rest**2))]
def main():
 X,r,raw=maps()
 Y=windows(pd.DataFrame(arrays()['corrected'][0].T,index=b.probe,columns=d.index))
 items=[(Y,[('pooled',d,'slide'),('blister',d[d.series=='blister'],'position'),('punch',d[d.series=='punch'],'slide')])]
 for k in ('tape','tape_revision','biopsy'):
    u,v=load(k)
    items.append((windows(v.dropna()),[(k,u,'position' if k=='biopsy' else 'slide')]))
 out=[]
 for y,models in items:
    for lo,hi in [(1,50),(1,11),(11,50),(100,200),(3200,6400)]:
        f,diag=decompose(y,X,r,raw,lo,hi)
        for series,u,adjust in models:
            res=estimate(u,f,adjust,series=='biopsy')
            out.append(res.assign(series=series,lo_kb=lo,hi_kb=hi,pairs=diag[0],max_remainder=diag[1],rms_remainder=diag[2]))
 t=pd.concat(out)
 t.to_csv(D/'boundary.tsv',sep='\t',index=False,float_format='%.11g')
 print(t.query("hi_kb in (50,6400) and lo_kb!=11").pivot(index=['series','lo_kb'],columns='key',values='slope').round(5))
if __name__=='__main__':main()
