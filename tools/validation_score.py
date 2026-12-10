"""Evaluate locked decisions against the original three shared traffic batches."""
import json
from pathlib import Path
import numpy as np
import pandas as pd


def score_locked(folder, old, frame, bits_per_window, sha):
    receipt = json.loads((folder/'decision_receipt.json').read_text())
    assert receipt['freeze'] == sha(folder/'frozen.json')
    assert receipt['actions'] == sha(folder/'actions.csv')
    old_score = old/'test'
    expected = pd.read_csv(old_score/'quality_window.csv.gz')
    expected = expected[expected.method.str.startswith('baseline_')]
    assert expected.method.nunique() == 13 and len(expected) == 13*3*len(frame)
    reference_actions = expected[expected.repeat==1].pivot(index='window_id', columns='method', values='mA')
    methods = pd.read_csv(folder/'actions.csv').set_index('window_id').join(reference_actions, how='left')
    assert methods.shape == (len(frame), 17) and methods.notna().all().all()
    freeze = json.loads((folder/'frozen.json').read_text())
    scope = old/'rq5/counterfactual/windows'
    shards = sorted(scope.glob('*.npz'))
    assert len(shards) == 20
    records = []
    for path in shards:
        with np.load(path) as z:
            ids = z['ids']
            w = np.arange(len(ids))
            for name in methods:
                current = methods.loc[ids, name].to_numpy(int)
                for rep in range(3):
                    e = z['errors'][w, rep, current-25]
                    s = z['sse'][w, rep, current-25]
                    assert (e>=0).all() and np.isfinite(s).all()
                    records.append(pd.DataFrame(dict(window_id=ids, method=name, repeat=rep+1,
                                    mA=current,errors=e,sse=s,bits=bits_per_window,energy=24000)))
    raw = pd.concat(records, ignore_index=True)
    keys = ['window_id', 'method', 'repeat']
    assert not raw.duplicated(keys).any() and len(raw) == len(frame)*17*3
    measured = raw[raw.method.str.startswith('baseline_')].set_index(keys).sort_index()
    expected = expected.set_index(keys).sort_index()
    np.testing.assert_array_equal(measured.index, expected.index)
    for col in ('mA','errors','bits','energy'):
        np.testing.assert_array_equal(measured[col],expected[col])
    np.testing.assert_allclose(measured.sse,expected.sse,rtol=1e-12,atol=1e-9)
    def metrics(g):
        n=int(g.errors.sum()); b=int(g.bits.sum()); z=float(g.sse.sum()/g.energy.sum())
        return dict(errors=n,bits=b,ber_pct=100*n/b,evm_pct=100*z**.5,snr_db=-10*np.log10(z))
    result={name:{'pooled':metrics(g),'repeats':[metrics(h) for _,h in g.groupby('repeat')]}
            for name,g in raw.groupby('method')}
    ref=min(reference_actions,key=lambda k:result[k]['pooled']['errors'])
    f=frame.set_index('window_id')
    counts=raw.pivot(index=['window_id','repeat'],columns='method',values='errors')
    werr=counts.groupby(level=0).sum().loc[f.index]
    dev=werr.groupby(f.device_id).sum()
    widths=f.groupby('device_id').width_GHz.first().loc[dev.index].to_numpy()
    rng=np.random.default_rng(1279813)
    draws=np.concatenate([rng.choice(np.flatnonzero(widths==k),(10000,int((widths==k).sum())))
                          for k in sorted(set(widths))],axis=1)
    def pair(base, method):
        b=dev[base].to_numpy();m=dev[method].to_numpy()
        relative=100*(1-m[draws].sum(1)/b[draws].sum(1))
        return dict(base=base,method=method,fewer_errors=int(b.sum()-m.sum()),
                    relative_fewer_pct=100*(1-m.sum()/b.sum()),
                    ci95=np.percentile(relative,[2.5,97.5]).tolist(),
                    devices_lower_errors=int((m<b).sum()),devices_equal=int((m==b).sum()))
    pairs=[pair(b,m) for b,m in [(ref,'BOLT'),('direct_basic','response_basic'),
        ('direct_conditioned','BOLT'),('direct_basic','direct_conditioned'),('response_basic','BOLT'),
        ('direct_basic','BOLT')]]
    masks={'low_rf':f.rf_GHz<=10,'high_rf':f.rf_GHz>=11,'below25':f.board_read_C<25,
           '25to35':(f.board_read_C>=25)&(f.board_read_C<35),'above35':f.board_read_C>=35}
    masks.update({'width_'+str(v):f.width_GHz==v for v in [0,50,75,100]})
    masks.update({'hold_'+str(v):f.horizon_s==v for v in [60,120,300,600]})
    strata={}
    for name, mask in masks.items():
        sub=raw[raw.window_id.isin(f.index[mask])]
        strata[name]=dict(windows=int(mask.sum()),BOLT=metrics(sub[sub.method=='BOLT']),
                          baseline=metrics(sub[sub.method==ref]))
    delta=methods.loc[f.index,'BOLT']-methods.loc[f.index,ref]
    dif=werr[ref]-werr.BOLT
    directions={k:dict(windows=int(m.sum()),fewer_errors=int(dif[m].sum()))
                for k,m in [('up',delta>0),('same',delta==0),('down',delta<0)]}
    assert directions['same']['fewer_errors']==0
    all_groups=raw.assign(device_id=raw.window_id.map(f.device_id))
    all_groups.to_csv(folder/'quality_window.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    dev.to_csv(folder/'device_errors.csv')
    threshold=counts>bits_per_window*.05
    hit=dict(BOLT=int(threshold.BOLT.sum()),baseline=int(threshold[ref].sum()),
             rescued=int((threshold[ref]&~threshold.BOLT).sum()),new=int((~threshold[ref]&threshold.BOLT).sum()))
    out=dict(base=ref,method=result,pairs=pairs,strata=strata,directions=directions,exceed5pct=hit,
             validated_baseline_window_records=len(expected),freeze=receipt['freeze'],
             selected_group=freeze['group'],shards={p.name:sha(p) for p in shards})
    (folder/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print('SCORED',ref,result[ref],result['BOLT'],pairs,flush=True)
