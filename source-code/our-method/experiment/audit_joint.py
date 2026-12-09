"""Replay the frozen joint-set choices and compare BER/EVM with the 13 unmodified baselines."""
import hashlib,json,time,os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from study import DEST,PREVIOUS_OUT,FIELDS,blocks,obs,sha
from replay_joint import OUT, full_cube
from joint_models import ART,REF
from deployed_joint import BiasController
import rq4_baseline_business_repeats as replay

Q=OUT/'locked_quality'
NAMES=('duration','bandwidth_and_duration')
Q.mkdir(exist_ok=True)

def branch(task):
    dev, rows=task
    replay.OUT=Q;replay.NUMBERED=NAMES
    replay.work((dev,rows))
    return dev

def main():
    specs=json.loads((OUT/'regime.json').read_text())['scores']
    chosen=dict(zip(NAMES,['duration_joint','bandwidth_by_duration_joint']))
    settings={k:specs[v]['parameters'] for k,v in chosen.items()}
    base=OUT/'selection_inputs'
    freeze=dict(settings=settings,role='original train fits regressors; former test serves both selection and reporting; original validation unused by this round',
                baseline=sha(base/'quality.csv'),original_model=sha(base/'freeze.json'),selection=sha(OUT/'regime.json'),
                features=list(FIELDS),forest=sha(ART/'extra16.joblib'),code=sha(Path(__file__).with_name('deployed_joint.py')))
    p=OUT/'joint_freeze.json'
    if p.exists(): assert json.loads(p.read_text())==freeze
    else:p.write_text(json.dumps(freeze,indent=2))
    f=obs('test')
    rows=f[list(FIELDS)].to_numpy(float)
    dev=f.device_id.to_numpy()
    controllers={k:BiasController(v,ART/'extra16.joblib') for k,v in settings.items()}
    bank=full_cube(f); ordered=list(blocks(f)); seq=np.arange(len(f))
    expected=pd.read_csv(OUT/'regime_actions.csv').set_index('window_id').loc[f.window_id,'common_bias_mA'].to_numpy()
    oldmask=os.sched_getaffinity(0)
    timed={};all_actions={}
    try:
        os.sched_setaffinity(0,{min(oldmask)})
        with threadpool_limits(1):
            for name,ctl in controllers.items():
                for w in (0,50,75,100):
                    for long in [False,True]:
                        idx=np.flatnonzero((rows[:,7]==w)&((rows[:,8]>120)==long))[0]
                        ctl.select(rows[idx],36*10,9)
                all_ns=[]
                for rep in range(3):
                    a=np.zeros(len(f),int)
                    for g in ordered:
                        rem=36*len(g)
                        for k,j in enumerate(g):
                            start=time.perf_counter_ns()
                            bias=ctl.select(rows[j],rem,len(g)-k-1)
                            all_ns.append(time.perf_counter_ns()-start)
                            a[j]=bias;rem-=bias
                        assert rem==0 and a[g].min()>=25 and a[g].max()<=40
                    if rep: np.testing.assert_array_equal(all_actions[name],a)
                    all_actions[name]=a
                per_batch=bank[seq,:,a-25].sum(0)
                assert per_batch.tolist()==specs[chosen[name]]['errors']
                if name=='bandwidth_and_duration':np.testing.assert_array_equal(a,expected)
                timed[name]=dict(ns_mean=float(np.mean(all_ns)),ns_p95=float(np.percentile(all_ns,95)),calls=len(all_ns))
    finally:os.sched_setaffinity(0,oldmask)
    saved=pd.DataFrame({'window_id':f.window_id,'device_id':dev,**all_actions});saved.to_csv(OUT/'final_actions.csv.gz',index=False)
    design=pd.read_csv(DEST/'test/sampling_index.csv.gz',float_precision='round_trip').set_index('window_id')
    act=saved.set_index('window_id')
    tasks=[(d,[(SimpleNamespace(**row._asdict()),SimpleNamespace(**design.loc[row.window_id].to_dict()),act.loc[row.window_id,list(NAMES)].to_numpy(int)) for row in sub.itertuples(index=False)]) for d,sub in f.groupby('device_id')]
    with ProcessPoolExecutor(14) as pool:
        for i,_ in enumerate(pool.map(branch,tasks),1):
            if i%5==0:print('quality devices',i,flush=True)
    frames=pd.concat([pd.read_csv(p) for p in sorted(Q.glob('*.csv.gz'))],ignore_index=True)
    assert len(frames)==len(f)*3*len(NAMES) and not frames.duplicated(['window_id','repeat','method']).any()
    pos=pd.Index(f.window_id).get_indexer(frames.window_id)
    np.testing.assert_array_equal(frames.errors,bank[pos,frames['repeat']-1,frames.mA-25])
    ref=pd.read_csv(base/'quality.csv').query("repeat==0 and method=='baseline_6_ThermalConditionedNetwork'").iloc[0]
    out={}
    for name,grp in frames.groupby('method'):
        e=int(grp.errors.sum());sse=grp.sse.sum();energy=grp.reference_energy.sum(); bits=int(grp.bits.sum())
        out[name]=dict(errors=e,bits=bits,ber_pct=100*e/bits,relative_pct=100*(1-e/REF),evm_pct=100*np.sqrt(sse/energy),equivalent_snr_db=-10*np.log10(sse/energy),per_batch=grp.groupby('repeat').errors.sum().tolist(),timing=timed[name])
    assert ref.errors==REF and ref.bits==len(f)*3*47760
    refactions=pd.read_csv(base/'decisions_1.csv.gz').set_index('window_id').loc[f.window_id,'baseline6_check'].to_numpy()
    for name in NAMES:
        e=bank[seq,:,all_actions[name]-25].sum(axis=1); br=bank[seq,:,refactions-25].sum(axis=1)
        per=pd.DataFrame({'device':dev,'e':e,'br':br}).groupby('device').sum()
        out[name]['devices_fewer']=int((per.e<per.br).sum())
        out[name]['devices_more']=int((per.e>per.br).sum())
    (OUT/'joint_result.json').write_text(json.dumps(dict(results=out,checks=len(frames),source_sha256=sha(p),baseline=dict(errors=int(ref.errors),bits=int(ref.bits),ber_pct=float(ref.ber_pct),evm_pct=float(ref.evm_pct),equivalent_snr_db=float(ref.snr_db))),indent=2))
    print(out,flush=True)

if __name__=='__main__':main()
