"""Temperature-program intervention with identical payload, channel and noise draws across temperatures."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd
from protocol import BITS, obs
from check_business import measure
from simulator import state_objects, mids, g, observe
from paths import WORK as OUT


TEMPS = (25, 29, 35)
HOLDS = (120, 600)
NAMESPACES = (8101, 8102, 8103)
ACTIONS = np.arange(25, 41)

def run_device(device):
    records = []
    for rf in (8, 16):
        dev, chain = state_objects(device, rf, {})
        seed = [12102026, device, rf]
        for target in TEMPS:
            condition = (rf, target, target - 2, 36, 36, -91., 0)
            readings, temps = observe(chain, dev, condition, seed)
            for hold in HOLDS:
                errors = np.zeros((3, 16), dtype=int)
                total = np.zeros(3, dtype=int)
                for sec in mids(hold):
                    snap, _, _ = g.state_after(chain, target, temps, ACTIONS, sec)
                    for j, namespace in enumerate(NAMESPACES):
                        for batch in range(g.BATCHES):
                            bank = g.pilot.make_bank(chain.plant, [*seed, namespace, sec, batch], 10)
                            bits = bank[0][0]
                            pairs = bits.reshape(len(bits), -1, 2)
                            increments = np.array([0,1,3,2])[2*pairs[:,:,0]+pairs[:,:,1]]
                            ref = g.R.QPSK_POINTS[np.column_stack([np.zeros(len(bits),int),increments.cumsum(1)])%4]
                            waves = snap.waveform(-91., bank)
                            assert np.isfinite(waves).all()
                            errors[j] += [measure(chain.plant.sc, wave, bits, ref)[1] for wave in waves]
                            total[j] += bits.size
                assert (total==BITS).all() and ((errors>=0)&(errors<=BITS)).all()
                for i, current in enumerate(ACTIONS):
                    records.append((device,rf,target,hold,readings[1],current,*errors[:,i]))
    return records

def main():
    devices = sorted(map(int, obs('test').device_id.unique()))
    width = obs('test').set_index('device_id').width_GHz.to_dict()
    with ProcessPoolExecutor(6) as pool:
        records = []
        for k, rows in enumerate(pool.map(run_device,devices),1):
            records.extend(rows)
            print(k,'devices evaluated',flush=True)
    fields=['device_id','rf_GHz','target_C','hold_s','sensor_C','bias_mA','errors1','errors2','errors3']
    f = pd.DataFrame(records,columns=fields)
    f['width_GHz']=f.device_id.map(width)
    f['BER_pct']=100*f[['errors1','errors2','errors3']].sum(axis=1)/(3*BITS)
    assert len(f)==3840 and f.width_GHz.notna().all()
    f.to_csv(OUT/'temperature_probe_all.csv.gz',index=False)
    parts=[]
    for keys,z in f.groupby(['device_id','width_GHz','rf_GHz','hold_s','target_C']):
        indexed=z.set_index('bias_mA'); names=['errors1','errors2','errors3']
        diff=indexed.loc[40,names].to_numpy()-indexed.loc[32,names].to_numpy()
        pp=100*diff.sum()/(3*BITS)
        stable=0 if abs(pp)<0.1 or not ((diff<0).all() or (diff>0).all()) else int(np.sign(pp))
        parts.append((*keys,pp,stable,indexed.loc[32,'BER_pct'],indexed.loc[40,'BER_pct']))
    s=pd.DataFrame(parts,columns=['device_id','width_GHz','rf_GHz','hold_s','target_C','delta40_minus32_pp','stable_direction','ber32_pct','ber40_pct'])
    s.to_csv(OUT/'temperature_contrasts.csv',index=False)
    s.groupby(['width_GHz','rf_GHz','hold_s','target_C']).agg(n=('device_id','size'),mean_32=('ber32_pct','mean'),mean_40=('ber40_pct','mean'),delta_pp=('delta40_minus32_pp','mean')).reset_index().to_csv(OUT/'temperature_groups.csv',index=False)
    pivot=s.pivot(index=['device_id','width_GHz','rf_GHz','hold_s'],columns='target_C',values='stable_direction')
    assert len(pivot)==80
    rr=[]
    for a,b in [(25,29),(29,35),(25,35)]:
        all_stable=(pivot[a]!=0)&(pivot[b]!=0); flip=pivot[a]*pivot[b]==-1
        for scope,mask in [('all',np.ones(len(pivot),bool)),('50GHz',pivot.index.get_level_values('width_GHz')==50),('other',pivot.index.get_level_values('width_GHz')!=50)]:
            rr.append((a,b,scope,int(mask.sum()),int((all_stable&mask).sum()),int((flip&mask).sum()),int((mask&(pivot[a]==-1)&(pivot[b]==1)).sum()),len(set(pivot.index.get_level_values('device_id')[mask&flip]))))
    pd.DataFrame(rr,columns=['start_C','end_C','scope','pairs','stable_both','reversal','from40_to32','devices_reversing']).to_csv(OUT/'temperature_reversals.csv',index=False)
    print('physical intervention complete',flush=True)

if __name__=='__main__':
    main()
