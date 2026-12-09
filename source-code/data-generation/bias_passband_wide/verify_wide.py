"""Independent full recount of final files and raw traces, with deterministic physical replays."""
from collections import Counter
import json
import pandas as pd
import numpy as np
from simulate_wide import *
from balance_wide import proposal
def check():
    rows=[];alltemp={};totals=Counter();summary=pd.read_csv(DEST/'summary.csv').set_index('split')
    archive=pd.read_csv(DEST/'coverage.csv')
    for s in SPLITS:
        folder=DEST/s;x=pd.read_csv(folder/'observations.csv',float_precision='round_trip');a=pd.read_csv(folder/'actions.csv.gz')
        m=pd.read_csv(folder/'sampling_index.csv.gz',float_precision='round_trip');xn=x.set_index('window_id')
        gridrows=x.merge(m,on='window_id',validate='one_to_one')
        assert a.duplicated(['window_id','candidate_mA']).sum()==0 and x.window_id.is_unique and len(a)==16*len(x)
        assert np.array_equal(np.unique(a.bits),[47760]) and (a.errors==a.err_half1+a.err_half2).all()
        best=a.groupby('window_id').errors.min();assert best.le(2388).all() and set(best.index)==set(x.window_id)
        assert set(x.horizon_s)==set(H) and set(x.rf_GHz.astype(int))==set(FREQ) and len(a)==summary.loc[s,'action_records']
        slices=archive[(archive.split==s)&(archive.source=='grid')]
        for upper,expected in ((False,set(temperature_grid(3)/2)),(True,set(temperature_grid(16)/2))):
            z=slices[(slices.rf_GHz>=11)==upper];assert set(z.target_plate_C)==expected
        for (d,w,phase) in [(cohort(s,50)[0],50,'grid'),(cohort(s,0)[0],0,'grid')]:
            p=WORK/'grid'/s/f'{d}.npz'
            with np.load(p) as raw:
                ids,cs,xs,ys,tt=raw['ids'],raw['conditions'],raw['obs'],raw['counts'],raw['times'].tolist()
                i=0;uid=int(ids[i]);seed=[SEED,1,d,uid];c=cs[i];dev,chain=state_objects(d,int(c[0]),{})
                xx,th=observe(chain,dev,c,seed);np.testing.assert_array_equal(xx,xs[i])
                y=counts(chain,c,th,seed,tt);np.testing.assert_array_equal(y,ys[i])
                for h in H:
                    wid=f'{d}-G{uid:03d}@{h}';e=y[[tt.index(t) for t in mids(h)]].sum((0,1),dtype=np.int64)
                    assert (wid in xn.index)==(e.min()<=2388)
                    if wid in xn.index:np.testing.assert_array_equal(e,a[a.window_id==wid].sort_values('candidate_mA').errors)
                rows.append(dict(split=s,source=phase,file=p.name,index=i,counts_match=True))
        files=sorted((WORK/'supplement'/s).glob('*.npz'))
        if files:
            with np.load(files[0]) as raw:
                w,f,h,lo,n=map(int,raw['job']);i=int(np.flatnonzero(raw['accepted'])[0])
                d=int(raw['devices'][i]);slot=int(raw['slot'][i]);tr=int(raw['trial'][i])
                d2,c,seed=proposal(s,w,f,h,slot,tr);assert d2==d;dev,chain=state_objects(d,f,{})
                xx,th=observe(chain,dev,c,seed);np.testing.assert_array_equal(xx,raw['obs'][i])
                y=counts(chain,c,th,seed,list(mids(h)));np.testing.assert_array_equal(y,raw['counts'][i])
                wid=f'{d}-A{w}-{f}-{h}-{slot}-{tr}@{h}';np.testing.assert_array_equal(y.sum((0,1)),a[a.window_id==wid].sort_values('candidate_mA').errors)
                rows.append(dict(split=s,source='supplement',file=files[0].name,index=i,counts_match=True))
        # Full raw-array pass: retained grid windows, failed grid windows, supplementary acceptances.
        aa=a.set_index(['window_id','candidate_mA']).sort_index();rawids=[];rawe=[];rawcounts=Counter()
        for file in sorted((WORK/'grid'/s).glob('*.npz')):
            with np.load(file) as z:
                dev_id=int(z['device']);times=z['times'].tolist();ys=z['counts'];ids=z['ids']
                for h in H:
                    cnt=ys[:,[times.index(t) for t in mids(h)]].sum(axis=(1,2),dtype=np.int64)
                    ok=np.min(cnt,axis=1)<=2388;rawcounts['grid']+=len(ok)
                    rawids.extend(f'{dev_id}-G{int(i):03d}@{h}' for i in ids[ok]);rawe.extend(cnt[ok])
        for path in files:
            with np.load(path) as z:
                w,f,h,_,_=map(int,z['job']);cnt=z['counts'].sum(axis=(1,2),dtype=np.int64);ok=np.min(cnt,axis=1)<=2388
                np.testing.assert_array_equal(ok,z['accepted']);rawcounts['supplement']+=len(ok)
                rawids.extend(f'{d}-A{w}-{f}-{h}-{sl}-{tr}@{h}' for d,sl,tr in zip(z['devices'][ok],z['slot'][ok],z['trial'][ok],strict=True));rawe.extend(cnt[ok])
        assert len(set(rawids))==len(rawids)==len(x) and set(rawids)==set(x.window_id)
        ordered=np.array(rawids).argsort();np.testing.assert_array_equal(np.asarray(rawe)[ordered].ravel(),aa.errors)
        for src,no in rawcounts.items():assert sum(archive.loc[(archive.split==s)&(archive.source==src),'offered'])==no
        totals[s]=len(x);alltemp[s]=dict(target_min=float(m.target_plate_C.min()),target_max=float(m.target_plate_C.max()),
                retained_high_band_temperatures=int(gridrows[gridrows.rf_GHz>=11].target_plate_C.nunique()),
                retained_low_band_temperatures=int(gridrows[gridrows.rf_GHz<=10].target_plate_C.nunique()))
    assert totals['train']==8*totals['test'] and totals['test']==totals['validation']
    (WORK/'verification.json').write_text(json.dumps(dict(verified_windows=totals,retained_temperature=alltemp,physical_replays=rows,
        all_candidate_errors_vs_raw=True,devices_disjoint=True,all_gridded_temperature_levels_sampled=True),indent=2))
    print(totals,alltemp,flush=True)
if __name__=='__main__':check()

