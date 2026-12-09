"""Matched training-only check for the physical value of added half-degrees and hold times."""
import json
import numpy as np
import pandas as pd
from simulate_wide import *
def check(d):
    s,w,_=DEVICE[d];assert s=='train'
    spec,dev,_=g.config(d);f=16;_,_,off=DEVICE[d];chain=g.Chain(dev,spec,f,w,np.full(64,off))
    records=[];times=sorted({v for h in H for v in mids(h)})
    for p in (-95,-89):
        banks=[g.pilot.make_bank(chain.plant,[SEED,83,d,abs(p),b],10) for b in range(4)]
        values=[]
        for t2 in range(52,63):
            t=t2/2
            temp,_=g.prepare(dev,t-1,t,36,32)
            raw=[]
            for sec in times:
                snap,j,_=g.state_after(chain,t,temp,ACTION,sec)
                rows=[]
                for bank in banks:
                    wave=snap.waveform(p,bank)
                    assert np.isfinite(wave).all()
                    rows.append(g.pilot.demo.errors(chain.plant.sc,wave,bank[0][0]))
                raw.append(rows)
            values.append(np.array([halves(np.array(raw),times,h).sum(0) for h in H]))
        e=np.asarray(values);ok=e*20<=BITS
        for a in (1,3,5,7,9):
            for hi,h in enumerate(H):
                interp=(e[a-1,hi]+e[a+1,hi])/2
                records.append(dict(kind='temperature',device=d,width=w,power=p,target=(52+a)/2,h=h,
                   changed=int(np.sum((interp*20<=BITS)!=ok[a,hi])),max_deviation_pp=float(abs(interp-e[a,hi]).max()*100/BITS)))
        for a in range(11):
            for h,j in [(60,1),(300,1),(300,3)]:
                i=H.index(h)
                records.append(dict(kind=f'{h}_vs_{H[j]}',device=d,width=w,power=p,target=(52+a)/2,h=h,
                        changed=int(np.sum(ok[a,i]!=ok[a,j])),max_deviation_pp=float(abs(e[a,i]-e[a,j]).max()*100/BITS)))
    return records
if __name__=='__main__':
    ids=[d for w in (50,100) for d in cohort('train',w)[:2]]
    with ProcessPoolExecutor(3) as ex:rows=[v for rec in ex.map(check,ids) for v in rec]
    df=pd.DataFrame(rows);df.to_csv(WORK/'spacing_check.csv',index=False)
    print(df.groupby('kind').changed.agg(['size',lambda x:(x>0).sum(),'sum']).to_string(),flush=True)

