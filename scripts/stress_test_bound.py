"""Stress test of Proposition 3: search for sequences that maximise |mean err - alpha| per regime and compare them with the bound."""
import numpy as np
rng=np.random.default_rng(0); worst=0; n=0
for _ in range(4000):
    a=rng.choice([.05,.1,.5]); h=int(rng.integers(1,61)); k=10**rng.uniform(-2.5,.5); T=int(rng.integers(h+1,1500)); R=int(rng.integers(1,5))
    c=rng.uniform(0,1,R); c0=c.copy(); q=[]; E=[[] for _ in range(R)]; mode=rng.integers(4); r=0; up=rng.choice([0,1],R)
    for t in range(T):
        if t>=h: rr,e=q[t-h]; c[rr]+=k*(e-a); E[rr].append(e)
        if rng.random()<.1: r=int(rng.integers(R))
        if mode==0: s=float(up[r])                    # keep pushing in one direction
        elif mode==1: s=rng.random()
        elif mode==2: s=float((t//max(h,1))%2)        # resonance with the delay
        else: s=float(c[r]<1) if up[r] else 0.
        q.append((r,int(s>c[r])))
    for j in range(R):
        N=len(E[j])
        if N: b=(1/k+(h+1)*max(a,1-a))/N; worst=max(worst,abs(np.mean(E[j])-a)/b); n+=1
print('largest ratio to the bound',round(worst,4),'out of',n,'regime sequences')
