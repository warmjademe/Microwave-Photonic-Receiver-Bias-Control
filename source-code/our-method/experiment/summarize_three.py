"""Audit paired traffic, current budgets, and per-device differences for the frozen evaluation."""
import json
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare
from final_three import TARGET, BITS, obs, blocks, sha, PREVIOUS_OUT
def run():
    f=obs('test').set_index('window_id'); a=pd.read_csv(TARGET/'actions.csv.gz').set_index('window_id').loc[f.index]
    shards=sorted((TARGET/'windows').glob('*.npz'));assert len(shards)==20
    raw=[]
    for path in shards:
        with np.load(path) as z:
            ids=z['ids']; ar=a.loc[ids].to_numpy(int)-25
            for j in range(3):
                for k,name in enumerate(a):
                    x=np.arange(len(ids));e=z['errors'][x,j,ar[:,k]];s=z['sse'][x,j,ar[:,k]]
                    assert (e>=0).all() and np.isfinite(s).all()
                    raw.append(pd.DataFrame(dict(window_id=ids,method=name,repeat=j+1,mA=ar[:,k]+25,errors=e,sse=s,bits=BITS,energy=24000)))
    raw=pd.concat(raw,ignore_index=True)
    assert len(raw)==len(f)*3*17 and not raw.duplicated(['window_id','method','repeat']).any()
    raw.to_csv(TARGET/'quality_window.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    methods=list(a); main='BOLT'; bench=sorted([m for m in methods if m.startswith('baseline_')],key=lambda m:int(m.split('_')[1]))
    def metrics(g):
        e=int(g.errors.sum());b=int(g.bits.sum());v=g.sse.sum()/g.energy.sum()
        return dict(errors=e,bits=b,ber=100*e/b,evm=100*np.sqrt(v),snr=-10*np.log10(v))
    res={m:{'all':metrics(g),'runs':[metrics(v) for _,v in g.groupby('repeat')]} for m,g in raw.groupby('method')}
    ref=min(bench,key=lambda m:res[m]['all']['errors'])
    assert ref==bench[5]
    e=raw.pivot(index=['window_id','repeat'],columns='method',values='errors')
    werr=e.groupby(level=0).sum().loc[f.index];d=werr.groupby(f.device_id).sum()
    w=f.groupby('device_id').width_GHz.first().loc[d.index]
    rng=np.random.default_rng(1279813)
    ix=np.concatenate([rng.choice(np.flatnonzero(w.to_numpy()==k),(10000,int((w==k).sum()))) for k in sorted(set(w))],axis=1)
    def pair(b,m):
        before=d[b].to_numpy();after=d[m].to_numpy();gain=100*(1-after[ix].sum(1)/before[ix].sum(1))
        rel=100*(1-after.sum()/before.sum())
        return dict(gain=rel,interval=np.percentile(gain,[2.5,97.5]).tolist(),wins=int((after<before).sum()),diff=int(before.sum()-after.sum()))
    keys=[('direct_basic','response_basic'),('direct_conditioned',main),('direct_basic','direct_conditioned'),('response_basic',main),('direct_basic',main),(ref,main)]
    pairs=[pair(b,m) for b,m in keys]
    groups={}
    for k,mask in [('low',f.rf_GHz<=10),('high',f.rf_GHz>=11),('cool',f.board_read_C<25),('mid',(f.board_read_C>=25)&(f.board_read_C<35)),('warm',f.board_read_C>=35)]+[(f'w{i}',f.width_GHz==i) for i in [0,50,75,100]]+[(f'h{i}',f.horizon_s==i) for i in [60,120,300,600]]:
        g=raw[raw.window_id.isin(f.index[mask])]
        groups[k]=dict(n=int(mask.sum()),our=metrics(g[g.method==main]),ref=metrics(g[g.method==ref]))
    masks={v:(a[main]-a[ref]).apply(fun) for v,fun in [('up',lambda v:v>0),('down',lambda v:v<0),('equal',lambda v:v==0)]}
    alloc={k:[int(mask.sum()),int((werr[ref]-werr[main])[mask].sum())] for k,mask in masks.items()}
    assert alloc['equal'][1]==0
    missed=e[main]>0.05*BITS; bm=e[ref]>0.05*BITS
    hits=[int(missed.sum()),int(bm.sum()),int((bm&~missed).sum()),int((missed&~bm).sum())]
    n=f.groupby('device_id').size().loc[d.index]
    point=((d[ref]-d[main])*100/(3*BITS*n)).rename('pp').to_frame().assign(width=w).reset_index().sort_values(['width','device_id'])
    point.to_csv(TARGET/'device_difference.csv',index=False)
    time=pd.read_csv(TARGET/'time.csv.gz').set_index('window_id').loc[f.index]/1e6
    timing=dict(mean=time.to_numpy().mean(),runs=time.mean().tolist(),sd=time.mean().std(),p50=np.percentile(time,50),p95=np.percentile(time,95),within=int((time.to_numpy()<=1).sum()))
    folder=PREVIOUS_OUT/'baselines_first/rq4_cpu_three_runs'
    btime=pd.read_csv(folder/'device_by_run.csv').groupby(['device','method'])[['windows','sum_ms']].sum()
    table=(btime.sum_ms/btime.windows).unstack();table[main]=time.mean(axis=1).groupby(f.device_id).mean()
    assert table.shape==(20,14) and table.notna().all().all()
    fc=friedmanchisquare(*table.T.to_numpy());timing.update(chi2=fc.statistic,p=fc.pvalue,W=fc.statistic/(20*13))
    out=dict(methods=res,bench=bench,ref=ref,pairs=pairs,groups=groups,alloc=alloc,threshold=hits,timing=timing,points=point.pp.tolist(),bench_time=pd.read_csv(folder/'rq4_cpu_baselines_three_runs.csv').set_index('method').to_dict('index'),protocol_sha=sha(TARGET/'protocol.json'))
    (TARGET/'summary.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
    print('rank / BER',sorted([(m,res[m]['all']['ber']) for m in bench+[main]],key=lambda x:x[1])[:3],pairs[-1],timing,flush=True)
if __name__=='__main__':run()
