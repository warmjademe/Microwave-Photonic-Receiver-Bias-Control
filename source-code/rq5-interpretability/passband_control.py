"""Paired filter and input-power interventions on the same ten modeled receivers."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path
import numpy as np
import pandas as pd
from protocol import BITS, obs

from paths import WORK as OUT
def run_device(device):
    from simulator import state_objects, mids, g
    from temperature_probe import NAMESPACES, ACTIONS
    rows=[]
    dev,finite=state_objects(device,16,{})
    flat=copy(finite);flat.width=None
    assert finite.width is not None and finite.plant is flat.plant
    seed=[12102026,device,16]
    for target in range(25,30):
        temps,_=g.prepare(dev,target-2,target,36,36)
        for width,chain in [(50,finite),(0,flat)]:
            powers=(-95.,-91.,-89.)
            errors=np.zeros((len(powers),3,16),int);total=np.zeros(3,int)
            for sec in mids(600):
                snap,junction,_=g.state_after(chain,target,temps,ACTIONS,sec)
                for j,ns in enumerate(NAMESPACES):
                    for batch in range(g.BATCHES):
                        bank=g.pilot.make_bank(chain.plant,[*seed,ns,sec,batch],10)
                        bits=bank[0][0]
                        for k,power in enumerate(powers):
                            wave=snap.waveform(power,bank)
                            assert np.isfinite(wave).all()
                            errors[k,j]+=g.pilot.demo.errors(chain.plant.sc,wave,bits)
                        total[j]+=bits.size
            assert (total==BITS).all() and (errors>=0).all() and (errors<=BITS).all()
            for k,power in enumerate(powers):
                for i,current in enumerate(ACTIONS):
                    rows.append((device,width,target,power,current,*errors[k,:,i]))
    return rows

def main():
    devices=sorted(map(int,obs('test').query('width_GHz==50').device_id.unique()))
    records=[]
    with ProcessPoolExecutor(5) as pool:
        for k,rows in enumerate(pool.map(run_device,devices),1):
            records.extend(rows); print(k,'/10',flush=True)
    f=pd.DataFrame(records,columns=['device_id','width_GHz','target_C','input_dBm','bias_mA','e1','e2','e3'])
    f['BER_pct']=100*f[['e1','e2','e3']].sum(axis=1)/(3*BITS)
    f.to_csv(OUT/'passband_control_all.csv.gz',index=False)
    summarize(f)


def summarize(f):
    assert len(f)==4800
    ec=['e1','e2','e3']; f['BER_pct']=100*f[ec].sum(axis=1)/(3*BITS)
    old=pd.read_csv(OUT/'temperature_probe_all.csv.gz')
    prev=old.query('width_GHz==50 and rf_GHz==16 and hold_s==600 and target_C in (25,29)')
    now=f.query('width_GHz==50 and input_dBm==-91 and target_C in (25,29)')
    check=prev.merge(now,on=['device_id','target_C','bias_mA'],validate='1:1')
    assert len(check)==320
    np.testing.assert_array_equal(check[['errors1','errors2','errors3']],check[ec])
    out=[]
    for key,z in f.groupby(['device_id','width_GHz','target_C','input_dBm']):
        z=z.set_index('bias_mA')
        delta=z.loc[40,ec].to_numpy()-z.loc[32,ec].to_numpy()
        effect=100*delta.sum()/(3*BITS)
        sign=0 if abs(effect)<0.1 or not ((delta>0).all() or (delta<0).all()) else int(np.sign(effect))
        out.append((*key,z.loc[32,'BER_pct'],z.loc[40,'BER_pct'],z.BER_pct.min(),effect,sign))
    s=pd.DataFrame(out,columns=['device_id','width_GHz','target_C','input_dBm','BER32','BER40','best_of16','delta_pp','direction'])
    s['at_least_one_meets5']=s.best_of16<=5
    s.to_csv(OUT/'passband_control_devices.csv',index=False)
    groups=s.groupby(['width_GHz','target_C','input_dBm']).agg(ber32=('BER32','mean'),ber40=('BER40','mean'),effect_pp=('delta_pp','mean'),stable32=('direction',lambda v:(v==1).sum()),stable40=('direction',lambda v:(v==-1).sum()),can_meet5=('at_least_one_meets5','sum')).reset_index()
    groups.to_csv(OUT/'passband_control_groups.csv',index=False)
    print('matched archived temperature intervention on 960 individual error counts; all records complete',flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-records', action='store_true')
    if parser.parse_args().from_records:
        summarize(pd.read_csv(OUT/'passband_control_all.csv.gz'))
    else:
        main()
