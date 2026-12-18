"""Detailed analysis of the v3 pipeline results (bands, regime-wise ACI, LTT, transfer). Run from the repository root."""
import json,glob,numpy as np,pandas as pd
R=[json.load(open(f)) for f in glob.glob('results/runs/v3/**/*.json',recursive=True)]
pd.set_option('display.width',250,'display.max_columns',50,'display.max_rows',200)
ac=[];rows=[];fr=[];dl=[];pols=[]
for r in R:
    k=dict(ds=r['dataset'][:6],task=r['task'],sc=r['scenario'],bb=r['backbone'],fold=r['fold'],seed=r['seed'])
    b=r['bands']; d=dict(k)
    for n in ('raw_quantiles','per_horizon','bonferroni','simultaneous'): d['cov_'+n[:5]]=b[n]['simultaneous_coverage']
    for n in ('per_horizon','bonferroni','simultaneous'):
        w=b[n]['width_log']; d['w_'+n[:5]]=np.nan if any(x is None for x in w) else np.mean(w)
    for v in ('static','oracle','delayed','regime_delayed','qt_delayed','qt_regime_delayed'):
        g='e0.02' if v.startswith('qt') else 'g0.01'
        a=[r['aci'][f'h{h}_{g}_{v}'] for h in (1,5,10,30,60)]
        for h,q in zip((1,5,10,30,60),a): ac.append(dict(k,h=h,var=v,mis=q['miscoverage'],reg=max(abs(z-.1) for z in q['miscoverage_by_regime'].values()),wmed=q['width_log_median'],inf=q['infinite_frac']))
        d['mc_'+v]=np.mean([x['miscoverage'] for x in a]); d['dev_'+v]=np.mean([abs(x['miscoverage']-.1) for x in a])
        d['wid_'+v]=np.mean([np.nan if x['width_log'] is None else x['width_log'] for x in a])
        d['regdev_'+v]=np.mean([max(abs(z-.1) for z in x['miscoverage_by_regime'].values()) for x in a])
    for j,h in ((0,1),(2,10),(4,60)): d[f'skill{h}']=1-r['MAE'][j]/r['MAE_persistence'][j]
    rows.append(d)
    for n,p in r['policies'].items():
        t=p['test']; e=dict(k,pol=n,cert=p.get('certified'),evblk=p.get('n_event_units'))
        if t: e.update(MR5=t['MR'][0],MR10=t['MR'][1],MR30=t['MR'][2],TIA=t['TIA'],FAR=t['FAR'])
        pols.append(e)
    for x in r['ltt_frontier']: fr.append(dict(k,**x))
df=pd.DataFrame(rows); P=pd.DataFrame(pols); F=pd.DataFrame(fr)
def agg(D,keys,cols): return D.groupby([*keys,'fold'])[cols].mean().groupby(level=keys).mean().round(3)
K=['ds','task','sc','bb']; 
print(agg(df,K,[c for c in df if c.startswith(('cov_','w_'))]))
print('inf widths',df[['ds','task','sc','w_per_h','w_bonfe','w_simul']].groupby(['ds','task','sc']).agg(lambda x:x.isna().mean()).round(2))
print(agg(df,['ds','task','sc'],[c for c in df if c.startswith(('mc_','dev_','wid_','regdev_'))]).T)
x=df[['ds','task','sc','fold','seed','bb','dev_static','dev_delayed']].copy(); x['win']=x.dev_delayed<x.dev_static
print(x.groupby(['ds','task','sc']).win.mean())
print(agg(df,K,['skill1','skill10','skill60']))
print(P.groupby(['ds','task','sc','pol']).agg(cert=('cert',lambda s:pd.to_numeric(s).mean()),n=('seed','size'),evblk=('evblk','mean'),MR5=('MR5','mean'),MR10=('MR10','mean'),MR30=('MR30','mean'),TIA=('TIA','mean')).round(3))
print(F[F.sc=='cross_trip'].groupby(['ds','task','bound','beta','alpha']).certified.mean().unstack('alpha').round(2))
print(F[F.sc!='cross_trip'].groupby(['bound','beta','alpha']).certified.mean().unstack('alpha').round(2))
A=pd.DataFrame(ac); print('ACI per horizon (wmed None = infinite median)'); print(A.groupby(['ds','sc','h','var'])[['mis','reg','wmed','inf']].mean().round(3).to_string())
# transfer contrast
t=df[df.sc!='cross_trip']; print(t.sc.unique()); print(t.groupby(['task','sc','fold'])[['cov_simul','mc_static','mc_delayed']].mean().round(3))
