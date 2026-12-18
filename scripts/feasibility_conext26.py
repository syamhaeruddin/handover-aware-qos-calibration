import pandas as pd,numpy as np
R=pd.read_csv('data/interim/conext26/trip2_feasibility.csv'); DL='Smart Phone Smart Throughput Mobile Network DL Throughput [Mbps]';UL=DL.replace('DL','UL')
P=['LTE KPI PCell Serving PCI','5G KPI PCell RF Serving PCI']; A=[]
for i in R.index[R.dur>=60]:
    d=pd.read_parquet(f'data/interim/conext26/trip2/run_{i:05d}.parquet'); s=np.floor(d.Timestamp-d.Timestamp.min()).astype(int); n=int(s.max())+1; g=lambda c: pd.to_numeric(d[c],errors='coerce').groupby(s)
    if DL not in d or UL not in d: continue
    x=pd.DataFrame({'dl':g(DL).mean().reindex(range(n)),'ul':g(UL).mean().reindex(range(n)),**{f'p{k}':(g(c).last().reindex(range(n)) if c in d else np.nan) for k,c in enumerate(P)}})
    sm=x[['dl','ul']].fillna(0).rolling(15,center=True,min_periods=1).median()
    # DL = start of the run up to the change of direction (reverse upload/ACK traffic dominates); UL afterwards
    dom=np.where(sm.dl>3*sm.ul,1,np.where(sm.ul>3*sm.dl,2,0))
    for k,nm in((1,'DL'),(2,'UL')):
        w=np.flatnonzero(dom==k)
        if len(w)<30: continue
        a,b=w[0],w[-1]; z=x.iloc[a:b+1]; ch=sum(int((z[p].dropna().diff().fillna(0)!=0).sum()) for p in('p0','p1'))
        A.append((R.op[i],nm,i,b-a+1,(dom[a:b+1]==k).mean(),ch,z['dl' if k==1 else 'ul'].notna().mean(),z['dl' if k==1 else 'ul'].median(),R.t0[i]//86400))
A=pd.DataFrame(A,columns='op direction i dur purity pci cov med date'.split())
print(A.groupby(['direction','op']).agg(segments=('i','size'),date=('date','nunique'),hours=('dur',lambda x:x.sum()/3600),dur_med=('dur','median'),dur_p90=('dur',lambda x:x.quantile(.9)),purity=('purity','median'),handover=('pci','sum'),cov=('cov','min'),mbps=('med','median')).round(2))
for L in(10,30): print('origins h=60, history',L,(A.dur-L-60).clip(lower=0).groupby([A.direction,A.op]).sum().to_dict())
