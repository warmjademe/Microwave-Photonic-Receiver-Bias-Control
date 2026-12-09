"""Check every exported action against the raw counts and reproduce a complete training device."""
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np

# The inherited thermal model imports a different historical module as "generate".
spec=importlib.util.spec_from_file_location('bias_passband_generator',Path(__file__).resolve().with_name('generate.py'))
generator=importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)
ACTIONS,BATCHES,BITS=generator.ACTIONS,generator.BATCHES,generator.BITS
FEATURES,N_STATES,design,one_device=generator.FEATURES,generator.N_STATES,generator.design,generator.one_device


def read(handle):
    return list(csv.DictReader(handle))


def replay(root):
    # This preselected finite-bandwidth training device is produced by the fast path.
    dev,split,w,offset=design()[36]
    filename=Path(split)/'per_device'/f'{dev}.npz'
    original=root/filename
    digest=hashlib.sha256(original.read_bytes()).hexdigest()
    with TemporaryDirectory() as temporary:
        work=Path(temporary)
        (work/split/'per_device').mkdir(parents=True)
        one_device((dev,split,w,offset,work))
        with np.load(work/filename) as new,np.load(original) as orig:
            for field in orig.files:
                np.testing.assert_array_equal(new[field],orig[field])
    receipt=dict(device=dev,file=filename.as_posix(),sha256=digest,kernel='full reference',
                 status='all arrays identical')
    temp=root/'reference_replay.json.tmp'
    temp.write_text(json.dumps(receipt,indent=2))
    temp.replace(root/'reference_replay.json')
    return receipt


def check(root):
    units=design()
    seen_states=set()
    seen_devices=set()
    stats={}
    for split in ('train','validation','test'):
        loc=root/split
        with (loc/'observations.csv').open() as a,gzip.open(loc/'actions.csv.gz','rt') as b,(loc/'simulation_only.csv').open() as c:
            features=read(a)
            labels=csv.DictReader(b)
            truth=read(c)
            assert len(truth)==len(features)
            obs={r['state_id']:r for r in features}
            params={r['state_id']:r for r in truth}
            assert len(obs)==len(features) and obs.keys()==params.keys() and seen_states.isdisjoint(obs)
            assert not {'offset_nm','errors','ber','target_C'}&set(features[0])
            seen_states.update(obs)
            nrows=0
            ids={int(r['device_id']) for r in features}
            assert seen_devices.isdisjoint(ids)
            seen_devices.update(ids)
            expected=[u for u in units if u[1]==split]
            assert ids=={u[0] for u in expected}
            for dev,_,w,offset in expected:
                with np.load(loc/'per_device'/f'{dev}.npz') as saved:
                    err=saved['counts']
                    assert err.shape==(N_STATES,5,BATCHES,len(ACTIONS)) and err.max()<=BITS
                    assert np.all(np.isfinite(saved['observations']))
                    assert -0.04<=offset<=.04
                    for rf in range(14,17):
                        tri=saved['conditions']
                        match=(tri[:,0]==rf)&np.isin(tri[:,-1],[3,4,5])
                        assert match.sum()==3
                        x=saved['observations'][match,:5]
                        np.testing.assert_array_equal(x,np.broadcast_to(x[0],x.shape))
                        assert np.array_equal(tri[match,3],[25,40,36])
                    for ix in range(N_STATES):
                        key=f'{dev}-{ix:02d}'
                        assert int(obs[key]['width_GHz'])==w and int(saved['dev'])==dev
                        np.testing.assert_array_equal([float(obs[key][k]) for k in FEATURES],saved['observations'][ix])
                        for seconds,times in ((120,[0,1,2]),(600,[2,3,4])):
                            paired=err[ix,times].sum(axis=0)
                            for j,ma in enumerate(ACTIONS):
                                r=next(labels)
                                halves=np.split(paired[:,j],2)
                                a,b=(int(h.sum()) for h in halves)
                                assert r['state_id']==key and int(r['candidate_mA'])==ma and int(r['horizon_s'])==seconds
                                assert (int(r['err_half1']),int(r['err_half2']),int(r['errors']),int(r['bits']))==(a,b,a+b,3*BATCHES*BITS)
                                assert abs(float(r['ber'])-(a+b)/(3*BATCHES*BITS))<1e-12
                                nrows+=1
            assert next(labels,None) is None
            stats[split]=dict(devices=len(ids),states=len(obs),action_rows=nrows)
    assert stats==json.loads((root/'summary.json').read_text())
    assert len(seen_devices)==200 and len(seen_states)==7000
    path=root/'reference_replay.json'
    receipt=json.loads(path.read_text()) if path.exists() else replay(root)
    dev,split,_,_=units[36]
    filename=f'{split}/per_device/{dev}.npz'
    assert receipt['device']==dev and receipt['file']==filename and receipt['status']=='all arrays identical'
    assert hashlib.sha256((root/filename).read_bytes()).hexdigest()==receipt['sha256']
    result=dict(splits=stats,all_labels_checked=sum(v['action_rows'] for v in stats.values()),
                exact_replay_device=dev,device_splits_disjoint=True,paired_history_inputs_checked=True)
    (root/'integrity.json').write_text(json.dumps(result,indent=2))
    print(result)

if __name__=='__main__':
    root=Path(sys.argv[1])
    if '--replay-only' in sys.argv[2:]:
        print(replay(root))
    else:
        check(root)
