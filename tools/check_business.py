"""Resynthesize the three independent traffic payloads for one test window."""
import sys,argparse
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'source-code/our-method'))
from protocol import ROOT,DEST,BITS,obs
from simulator import g,state_info,state_objects,mids,ACTION
import json
NAMESPACES=json.loads((ROOT/"results/validation_protocol/protocol.json").read_text())["test_namespaces"]
def measure(sc,wave,bits,reference):
    """Preserve the blind receiver timing and CMA. One frame-wide quadrant alignment for EVM only."""
    sse=0.
    errors=0
    for start in range(0,len(wave),5):
        sl=slice(start,start+5)
        z=g.R.recover(sc,wave[sl])
        errors+=g.R.error_count(z,bits[sl])
        z=z/np.sqrt(np.mean(abs(z)**2))
        corr=np.sum(reference[sl]*z.conj(),axis=1)
        angle=np.rint(np.angle(corr)/(np.pi/2))*(np.pi/2)
        sse+=np.sum(abs(z*np.exp(1j*angle[:,None])-reference[sl])**2)
    return sse,errors

def work(task):
    device,rows,names=task;cache={}
    records=[]
    for r,ds,currents in rows:
        cond,seed=state_info(r,ds);dev,chain=state_objects(device,int(r.rf_GHz),cache)
        tt,_=g.prepare(dev,cond[2],cond[1],cond[3],cond[4])
        actions=np.unique(currents);val=np.zeros((3,len(actions),3))
        for sec in mids(int(r.horizon_s)):
            snap,_,_=g.state_after(chain,cond[1],tt,ACTION,sec)
            for j,ns in enumerate(NAMESPACES):
                for b in range(g.BATCHES):
                    run_seed=[*seed,ns,sec,b]
                    bank=g.pilot.make_bank(chain.plant,run_seed,10)
                    bits=bank[0][0]; pairs=bits.reshape(len(bits),-1,2)
                    increments=np.array([0,1,3,2])[2*pairs[:,:,0]+pairs[:,:,1]]
                    ref=g.R.QPSK_POINTS[np.column_stack([np.zeros(len(bits),int),increments.cumsum(1)])%4]
                    waves=snap.waveform(cond[5],bank)
                    for k,a in enumerate(actions):
                        sse,e=measure(chain.plant.sc,waves[a-25],bits,ref)
                        assert (0<=e<=bits.size) and np.isfinite(sse) and sse>0
                        val[j,k]+=[e,sse,ref.size]
        for j in range(3):
            for method,a in zip(names,currents):
                errors,sse,energy=val[j,np.searchsorted(actions,a)]
                assert energy==24000
                records.append([r.window_id,device,method,j+1,int(a),int(errors),BITS,sse,int(energy)])
    return pd.DataFrame(records,columns=['window_id','device','method','repeat','mA','errors','bits','sse','reference_energy'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--historical',action='store_true')
    args=parser.parse_args()
    idx=args.index
    row=obs('test').iloc[idx]
    design=pd.read_csv(DEST/'test/sampling_index.csv.gz',float_precision='round_trip').set_index('window_id').loc[row.window_id]
    archive="test" if args.historical else "validation_protocol"
    records = pd.read_csv(ROOT/"results"/archive/"quality_window.csv.gz").rename(columns={"energy":"reference_energy","device_id":"device"})
    selection = records[records.window_id.eq(row.window_id)].sort_values(["method","repeat"]).reset_index(drop=True)
    first = selection[selection.repeat.eq(1)]
    assert len(first) == 17 and len(selection) == 51
    actual = work((int(row.device_id),[(row,design,first.mA.to_numpy())],list(first.method)))
    actual = actual.sort_values(["method","repeat"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual[selection.columns], selection,rtol=1e-11,atol=1e-12)
    print("Matched three fresh payloads, error counts and symbol error energies for",row.window_id)
