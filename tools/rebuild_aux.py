"""Rebuild training-only features; hidden receiver values are never passed to a test controller."""
import argparse,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source-code/our-method'))
from protocol import DEST,FIELDS,obs,errors
from simulator import state_info,state_objects,g
from fit_response import batch,train
def spectrum_targets(snapshot,power_dbm):
    plant=snapshot.chain.plant
    h=500*(snapshot.k*plant.channel[None]).sum(1)
    amplified=1+290/plant.rx.cfg.temperature_k*(10**(g.pilot.NF/10)-1)
    noise=500**2*(abs(snapshot.k)**2).sum(1)*plant.noise_power*amplified
    noise+=(abs(snapshot.rin)**2).sum(1)+snapshot.sigma**2
    pulse=plant.sc.p**2
    weights=pulse/pulse.sum()
    signal=1e-3*10**(power_dbm/10)*abs(h)**2*weights
    inband=weights>1e-12
    sn=signal[:,inband]/noise[:,inband]
    w=weights[inband]
    band_ratio=signal.sum(1)/noise.sum(1)
    harmonic=1/((1/(1+sn))@w)-1
    # Matched-filter effective ratio for the smooth response over each symbol bandwidth.
    ri=np.argmax(pulse)
    response=h*np.exp(-1j*np.angle(h[:,ri:ri+1]))
    phase_slope=np.angle((response[:,1:]*response[:,:-1].conj())@weights[1:])
    flat=response*np.exp(-1j*phase_slope[:,None]*(np.arange(h.shape[1])-ri))
    flatness=np.abs(flat@weights)**2/((abs(h)**2)@weights)
    assert (band_ratio>0).all() and (harmonic>0).all() and np.max(flatness)<1.0000001
    return np.column_stack((np.log(band_ratio),np.log(harmonic),np.log(noise.sum(1)*25),
                            np.log(signal.sum(1)*25),flatness)).astype('float32')

def groups_for(f):
    rng=np.random.default_rng(2026120911); ids=[]
    for _,s in f.groupby('width_GHz'):
        v=rng.permutation(s.device_id.unique());ids.extend(v[:max(1,round(.25*len(v)))])
    return f.device_id.isin(ids).to_numpy()

def predictor(model,z,p,mode):
    y=model.predict(z.reshape(-1,z.shape[-1])).reshape(len(z),16)
    if mode==1:y+=np.log1p(400*p)
    if mode<2:y=np.expm1(np.clip(y,0,7))/4
    return y-y[:,11:12]


def check_labels(f,n):
    design=pd.read_csv(DEST/'train/sampling_index.csv.gz',float_precision='round_trip').set_index('window_id')
    with np.load(ROOT/'data/training_aux/training_state.npz') as a:
        order=pd.Index(a['ids']);truth=a['pre']
    for dev,sub in f.iloc[:n].groupby('device_id'):
        cache={}
        for row in sub.itertuples():
            c,_=state_info(row,design.loc[row.window_id]);d,chain=state_objects(int(dev),int(row.rf_GHz),cache)
            temps,_=g.prepare(d,c[2],c[1],c[3],c[4]);st,_,_=g.state_after(chain,c[1],temps,np.array([c[4]]),0)
            v=spectrum_targets(st,c[5])[0];stored=truth[order.get_loc(row.window_id)]
            np.testing.assert_allclose(v[:len(stored)],stored,rtol=1e-6,atol=1e-7)
    print('Reproduced auxiliary labels on',len(f.iloc[:n]),'training windows.')

def crossfit(f):
    y=errors('train',f.window_id);h=groups_for(f)
    ids=np.random.default_rng(7251).permutation(np.sort(f[~h].device_id.unique()));first=f.device_id.isin(ids[::2]).to_numpy()
    with np.load(ROOT/'models/boost_physics.npz') as n:z,p=batch(f[list(FIELDS)].to_numpy(float),n['grid'],n['floor'])
    curves=np.empty((len(f),16))
    for tr,te in [(~h,h),(first,~first&~h),(~first&~h,first)]:
        assert set(f[tr].device_id).isdisjoint(f[te].device_id)
        m,_=train(z[tr],y[tr],p[tr],1,31);curves[te]=predictor(m,z[te],p[te],1)
    with np.load(ROOT/'data/training_aux/boost_training_curves.npz') as a: np.testing.assert_allclose(curves,a['curves'],rtol=1e-9,atol=1e-9)
    print('Reproduced the 10,000 training-device out-of-fold curves.')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--windows',type=int,default=1);parser.add_argument('--crossfit',action='store_true');args=parser.parse_args()
    f=obs('train');check_labels(f,args.windows)
    if args.crossfit:crossfit(f)
