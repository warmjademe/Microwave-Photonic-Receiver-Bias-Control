"""Export all qualifying windows and record the full denominator by temperature, RF, duration and receiver type."""
import csv,json,tempfile,shutil
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
from simulate_wide import *
from balance_wide import read_grid
def stream():
    for d,s,w,ids,design,xs,raws,times in read_grid():
        for i,c,x,raw in zip(ids,design,xs,raws,strict=True):
            state=f'{d}-G{int(i):03d}'
            for h in H:yield s,w,d,state,c,x,h,halves(raw,times,h),'grid'
    jobs=json.loads((WORK/'supplement_jobs.json').read_text())
    mark=stamp()+':'+digest(HERE/'balance_wide.py')+':'+digest(WORK/'allocation.csv')
    for s,w,f,h,lo,n in jobs:
        path=WORK/'supplement'/s/f'w{w}-f{f}-h{h}-n{lo}.npz'
        with np.load(path) as z:
            assert str(z['stamp'])==mark and int(z['accepted'].sum())==n
            slots=z['slot'][z['accepted']];np.testing.assert_array_equal(slots,np.arange(lo,lo+n))
            for d,slot,tr,c,x,raw,yes in zip(z['devices'],z['slot'],z['trial'],z['conditions'],z['obs'],z['counts'],z['accepted'],strict=True):
                assert DEVICE[d][:2]==(s,w)
                obs=raw.sum(axis=0,dtype=np.int64).reshape(2,2,16).sum(axis=1)
                assert yes==(20*obs.sum(0).min()<=BITS)
                state=f'{d}-A{w}-{f}-{h}-{slot}-{tr}'
                yield s,w,int(d),state,c,x,h,obs,'supplement'
def publish():
    if DEST.exists():raise FileExistsError(DEST)
    stats=defaultdict(Counter);data={s:[] for s in SPLITS};counts={s:[] for s in SPLITS}
    meta={s:[] for s in SPLITS}
    for s,w,d,st,c,x,h,half,phase in stream():
        f=int(c[0]);temp=float(c[1]);p=float(c[5]);wid=f'{st}@{h}'
        assert temp*2 in temperature_grid(f) and p*2 in power_grid(f)
        assert np.isfinite(x).all() and np.array_equal(x[[0,3]],[f,c[4]])
        assert half.shape==(2,16) and np.issubdtype(half.dtype,np.integer) and half.min()>=0 and half.max()<=BITS//2
        y=half.sum(0);legal=int((y*20<=BITS).sum());key=(s,w,f,temp,h,phase)
        stat=stats[key];stat['offered']+=1
        if not legal:stat['rejected']+=1;continue
        stat['retained']+=1;stat['all_pass']+=int(legal==16);stat['mixed']+=int(legal<16);stat['one_option']+=int(legal==1)
        data[s].append([wid,st,d,w,h,*x]);counts[s].append(half)
        meta[s].append([wid,temp,c[2],p,int(c[3]),phase])
    records=[dict(split=s,width_GHz=w,rf_GHz=f,target_plate_C=t,horizon_s=h,source=phase,
             **{k:z[k] for k in ('offered','retained','rejected','all_pass','mixed','one_option')}) for (s,w,f,t,h,phase),z in sorted(stats.items())]
    coverage=pd.DataFrame(records);required=pd.read_csv(WORK/'allocation.csv')
    use=coverage.groupby(['split','width_GHz','rf_GHz','horizon_s']).retained.sum().sort_index()
    expected=required.rename(columns={'width':'width_GHz','rf':'rf_GHz','h':'horizon_s'}).set_index(['split','width_GHz','rf_GHz','horizon_s']).target.sort_index()
    np.testing.assert_array_equal(use.index,expected.index);np.testing.assert_array_equal(use,expected)
    check=use.unstack('split');assert (check.train==8*check.test).all() and (check.validation==check.test).all()
    assert len(data['train'])*16>=460800
    with tempfile.TemporaryDirectory(prefix='.wide-staging-',dir=DEST.parent) as td:
        root=Path(td)/'release';root.mkdir();report=[]
        cohorts=[];windows=set()
        for s in SPLITS:
            base=root/s;base.mkdir()
            x=pd.DataFrame(data[s],columns=['window_id','state_id','device_id','width_GHz','horizon_s',*g.FEATURES])
            ids=x.window_id.to_numpy();n=len(ids);half=np.stack(counts[s]);err=half.sum(1);passes=err*20<=BITS
            assert x.window_id.is_unique and windows.isdisjoint(ids) and passes.any(1).all()
            windows.update(ids);ds=set(x.device_id);cohorts.append(ds)
            assert ds=={d for d,(ss,_,_) in DEVICE.items() if ss==s}
            a=pd.DataFrame(dict(window_id=np.repeat(ids,16),state_id=np.repeat(x.state_id.to_numpy(),16),
                  horizon_s=np.repeat(x.horizon_s.to_numpy(),16),candidate_mA=np.tile(ACTION,n),err_half1=half[:,0].ravel(),
                  err_half2=half[:,1].ravel(),errors=err.ravel(),bits=BITS,ber=err.ravel()/BITS))
            x.to_csv(base/'observations.csv',index=False);a.to_csv(base/'actions.csv.gz',index=False)
            md=pd.DataFrame(meta[s],columns=['window_id','target_plate_C','start_plate_C','injected_dBm','previous_mA','source'])
            md.to_csv(base/'sampling_index.csv.gz',index=False)
            # Reopen to check integer equality and the 16 actual options of every serialized sample.
            aa=pd.read_csv(base/'actions.csv.gz')
            np.testing.assert_array_equal(aa.errors,err.ravel())
            assert np.array_equal(aa.candidate_mA.to_numpy().reshape(n,16),np.broadcast_to(ACTION,(n,16)))
            assert (aa.err_half1+aa.err_half2==aa.errors).all() and (aa.bits==BITS).all() and (aa.window_id.to_numpy().reshape(n,16)==ids[:,None]).all()
            assert np.allclose(aa.errors/aa.bits,aa.ber,atol=1e-14,rtol=0)
            report.append(dict(split=s,devices=len(ds),states=x.state_id.nunique(),windows=n,action_records=len(a),
                infeasible=int((~passes.any(1)).sum()),all_currents_pass=int(passes.all(1).sum()),
                mixed=int((~passes.all(1)).sum()),only_one_feasible=int((passes.sum(1)==1).sum()),
                failed_actions=int((~passes).sum()),min_target_C=md.target_plate_C.min(),max_target_C=md.target_plate_C.max(),
                finite_devices=len(set(x.loc[x.width_GHz>0,'device_id'])),finite_windows=int((x.width_GHz>0).sum())))
        assert not any(cohorts[i]&cohorts[j] for i in range(3) for j in range(i))
        coverage.to_csv(root/'coverage.csv',index=False)
        sizes=pd.DataFrame(report);sizes.to_csv(root/'summary.csv',index=False)
        shutil.copy2(WORK/'allocation.csv',root/'allocation.csv')
        shutil.copy2(HERE/'design_zh.md',root/'README.md')
        if (WORK/'spacing_check.csv').is_file():shutil.copy2(WORK/'spacing_check.csv',root/'spacing_check.csv')
        (root/'source_identity.json').write_text(json.dumps({p.name:digest(p) for p in [*HERE.glob('*.py'),GEN/'generate.py',GEN/'production_kernel.py',HERE.parent/'bias_passband_ber5/replenish.py']},indent=2))
        (root/'SHA256SUMS').write_text(''.join(f'{digest(p)}  {p.relative_to(root)}\n' for p in sorted(root.rglob('*')) if p.is_file()))
        root.rename(DEST);print(sizes.to_string(index=False),flush=True)
if __name__=='__main__':publish()

