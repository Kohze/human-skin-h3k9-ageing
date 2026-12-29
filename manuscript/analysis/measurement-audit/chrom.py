"""Delete each chromosome's pairs, keeping the global reference ranks fixed."""
from move import *
from external_test import design
def main():
 X,r,_=maps()
 Y=windows(pd.DataFrame(arrays()['corrected'][0].T,index=b.probe,columns=d.index))
 offsets=np.arange(-45,46)
 def measure(offset):
    Z=X[:,abs(r-offset)>5,:].mean(1)
    return rankdata(np.log2(.1+Z[:,0])-np.log2(.1+Z[:,1]))*np.sqrt(12)/len(Z)
 H=np.stack([measure(o) for o in offsets])
 out=[]
 for series,u,adjust in [('pooled',d,'slide'),('blister',d[d.series=='blister'],'position')]:
    u,Z=design(u,adjust)
    w=np.linalg.pinv(np.column_stack([Z,u.age.to_numpy()/10]))[-1]
    y=Y[u.index]@w
    g=a.loc[y.index]
    pos=(g.chr.str[3:].astype('int64')*10**9+g.x).to_numpy()//1000
    ix=np.argsort(pos)
    pos=pos[ix]
    rows=a.index.get_indexer(y.index)[ix]
    for lo,hi in [(1,50),(3200,6400)]:
        l,h=[np.searchsorted(pos,pos+t) for t in (lo,hi)]
        m=h-l
        i=np.repeat(np.arange(len(rows)),m)
        j=np.repeat(l-m.cumsum()+m,m)+np.arange(len(i))
        ch=pos[i]//10**6
        delta=y.values[ix[i]]-y.values[ix[j]]
        results=[]
        for v in H:
            x=v[rows[i]]-v[rows[j]]
            A=np.bincount(ch,x*delta,minlength=23)
            B=np.bincount(ch,x*x,minlength=23)
            results.append((A.sum()-A)/(B.sum()-B))
        for omit,z in enumerate(np.array(results).T):
            out.append(dict(series=series,lo_kb=lo,omit=omit,zero=z[45],left=z[:35].mean(),right=z[-35:].mean(),diff=z[45]-z[abs(offsets)>=11].mean()))
 t=pd.DataFrame(out)
 t.to_csv(D/'chrom.tsv',sep='\t',index=False,float_format='%.12g')
 print(t.groupby(['series','lo_kb']).agg({'zero':['min','max'],'diff':['min','max']}))
 print(t[t.omit==0])
if __name__=='__main__':main()
