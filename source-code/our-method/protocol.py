from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT/"data/compact200k"
ACTION = np.arange(25,41)
BITS = 47760
FIELDS = ('rf_GHz','board_read_C','board_change_60s_K','current_mA',
          'rss_ref_dBm','combined_W','scatter','width_GHz','horizon_s')

def blocks(frame):
    # Reorder windows inside each device and duration using IDs only, before seeing any scores.
    for (d,h),ix in frame.groupby(['device_id','horizon_s'],sort=True).indices.items():
        ids=np.array(ix)[np.argsort(frame.iloc[ix].window_id.to_numpy(),kind='stable')]
        order=np.random.default_rng([12836,int(d),int(h)]).permutation(ids)
        for start in range(0,len(order),18):
            yield order[start:start+18]


def obs(split):
    x=pd.read_csv(DEST/split/'observations.csv',float_precision='round_trip')
    assert x.window_id.is_unique and (x.combined_W>0).all() and np.isfinite(x[list(FIELDS)]).all().all()
    return x


def errors(split,ids):
    data=pd.read_csv(DEST/split/'actions.csv.gz')
    m=data.pivot(index='window_id',columns='candidate_mA',values='errors').loc[ids,list(ACTION)]
    assert m.notna().all().all() and (data.bits==BITS).all()
    return m.to_numpy(dtype=np.int32)


def budget_step(ma,mean,remaining,count):
    lo=max(25,remaining-40*(count-1))
    hi=min(40,remaining-25*(count-1))
    return int(np.clip(np.rint(ma+remaining/count-mean),lo,hi))


def model_input(arr):
    x=np.array(arr,dtype=float,copy=True)
    x[:,5]=10*np.log10(x[:,5])
    return x
