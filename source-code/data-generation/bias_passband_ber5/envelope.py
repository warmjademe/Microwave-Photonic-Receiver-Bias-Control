"""Fit a pre-action acceptance rule on original training devices; never use a test BER to admit a state."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RAW=ROOT/'dataset/bias_passband_200_v1'
DEST=ROOT/'dataset/bias_passband_200_ber5_v1'
WORK=ROOT/'偏置控制实验结果/BER5过滤与补齐'
SPLITS=('train','validation','test')
LIMIT=.275
TEMP=(24,26,28,30)
SEED=906031
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def band(f):
    return 3 if f<=10 else 11 if f<=13 else int(f)
def group(f,w,rss):
    return f'{band(f)}/{int(w)}/{int(rss>=-91)}'
def temp_bin(t):
    return min(30,max(24,2*int(np.floor(t/2))))
def fit():
    o=pd.read_csv(RAW/'train/observations.csv')
    a=pd.read_csv(RAW/'train/actions.csv.gz')
    a['fail']=20*a.errors>a.bits
    case=a.groupby(['state_id','horizon_s']).fail.all().rename('none').reset_index()
    ref=a[a.candidate_mA==36][['state_id','horizon_s','fail']].rename(columns={'fail':'fixed'})
    z=case.merge(ref,on=['state_id','horizon_s'],validate='one_to_one').merge(o,on='state_id',validate='many_to_one')
    z['key']=[group(f,w,s) for f,w,s in zip(z.rf_GHz,z.width_GHz,z.rss_ref_dBm)]
    z['bin']=z.board_read_C.map(temp_bin)
    rules={}
    for key,s in z.groupby('key'):
        stat={}
        for t,row in s.groupby('bin'):
            stat[int(t)]=dict(windows=len(row),devices=row.device_id.nunique(),none=int(row.none.sum()),fixed=int(row.fixed.sum()))
        # A warm-end cutoff needs persistent majority infeasibility in supported bins.
        # All hotter data, including sparse bins, also contribute to the pooled criterion.
        cap=None
        for t in TEMP:
            u=stat.get(t)
            if u is None or u['windows']<30 or u['devices']<8:continue
            hotter=[v for k,v in stat.items() if k>=t]
            enough=[v for v in hotter if v['windows']>=30 and v['devices']>=8]
            if all(2*v['none']>v['windows'] for v in enough) and 2*sum(v['none'] for v in hotter)>sum(v['windows'] for v in hotter):
                cap=t;break
        routine=[t for t,v in stat.items() if v['windows']>=30 and v['devices']>=8 and 20*v['fixed']<=v['windows']]
        rules[key]=dict(upper_exclusive=cap,routine_bins=routine,evidence=stat)
    return dict(version=1,trained_on='published/train only',scatter_limit=LIMIT,rss_group_dBm=-91,
        study_example=dict(width_GHz=50,rf_GHz=[11,12,13],estimated_RF_dBm_min=-92,upper_exclusive_C=30),
        source_training_sha={p.name:digest(p) for p in (RAW/'train/observations.csv',RAW/'train/actions.csv.gz')},
        seed=SEED,rules=rules)
def classify(locked,f,w,t,rss,scatter):
    row=locked['rules'].get(group(f,w,rss),{});cap=row.get('upper_exclusive')
    if w==50 and 11<=f<=13 and rss>=-92:cap=30 if cap is None else min(cap,30)
    # A cutoff of 24 denotes the entire nominal design stratum, including quantization below 24.
    hot=cap is not None and (t>=cap or cap==24)
    wide=scatter>=locked['scatter_limit']
    if hot or wide:
        return 'temperature+scatter' if hot and wide else 'temperature' if hot else 'scatter'
    return 'routine' if temp_bin(t) in row.get('routine_bins',[]) else 'transition'
def label(o,locked):
    return np.array([classify(locked,f,w,t,s,d) for f,w,t,s,d in zip(o.rf_GHz,o.width_GHz,o.board_read_C,o.rss_ref_dBm,o.scatter)])
def lock():
    WORK.mkdir(exist_ok=True,parents=True)
    p=WORK/'rules.json';encoded=json.dumps(fit(),sort_keys=True,indent=2)+'\n'
    if p.exists():assert p.read_text()==encoded,'Refusing to overwrite a different rule.'
    else:p.write_text(encoded)
    print('FROZEN',digest(p))
if __name__=='__main__':lock()

