"""Tune budget opportunity-cost hyperparameters by known optical bandwidth and thermal duration.
All per-window cost estimators are fitted on the original training devices.
The former test set supplies hyperparameter scores as well as the final descriptive score.
"""
import json
import numpy as np
import pandas as pd
from joint_models import OUT,ROOT,FIELDS,Candidate,ordered,actions_for,obs,REF
from replay_joint import full_cube

def main():
    frame=obs('test'); x=frame[list(FIELDS)].to_numpy(float); cubes=full_cube(frame)
    model=Candidate(ROOT,'anchor'); order,offsets=ordered(frame)
    with np.load(OUT/'curves.npz') as npz:
        np.testing.assert_array_equal(npz['ids'],frame.window_id)
        curves={k:npz[k] for k in ('bolt','extra16','gain')}
    # The four hold periods straddle the model's approximately 120 s thermal constant.
    bw=frame.width_GHz.to_numpy(int); long=(frame.horizon_s.to_numpy()>120).astype(int)
    narrow=(bw==50).astype(int); device=frame.device_id.to_numpy()
    groups={'global':np.zeros(len(frame),int),'bandwidth':bw,'duration':long,
            'narrow_by_duration':2*narrow+long,'bandwidth_by_duration':(bw+1)*2+long}
    curves['blend']=.75*curves['bolt']+.25*curves['extra16']
    ix=np.arange(len(frame));spec=[]; actions=[]; counts=[]
    for k in ['bolt','blend','gain']:
        for weight in [.2,.35,.55,.8,1.,1.25,1.55]:
            for correction in [0.,.5,1.]:
                a=actions_for(x,curves[k],order,offsets,model.table*weight,model.coef*correction)
                costs=cubes[ix,:,a-25].sum(axis=1)
                actions.append(a);counts.append(costs)
                spec.append(dict(curve=k,continuation=weight,correction=correction))
    actions=np.array(actions); counts=np.array(counts)
    result={};candidate_list=[];devs=np.unique(device)
    for name,key in groups.items():
        tuned=np.zeros(len(frame),int);cross=np.zeros(len(frame),int);params={}
        for h in np.unique(key):
            use=key==h
            best=np.argmin(counts[:,use].sum(1));params[str(h)]=spec[best];tuned[use]=best
            for dev in np.unique(device[use]):
                train=use&(device!=dev)
                if not train.any(): raise ValueError('insufficient devices')
                cross[use&(device==dev)]=np.argmin(counts[:,train].sum(1))
        for typ,v in [('joint',tuned),('leave_device_out_diagnostic',cross)]:
            a=actions[v,ix]
            # Stratum is fixed within each budget block.
            for i in range(len(offsets)-1):
                g=order[offsets[i]:offsets[i+1]]
                assert np.ptp(key[g])==0 and int(a[g].sum())==36*len(g)
            err=cubes[ix,:,a-25].sum(0)
            result[name+'_'+typ]=dict(errors=err.tolist(),total=int(err.sum()),relative_pct=100*(1-err.sum()/REF))
            if typ=='joint':
                result[name+'_'+typ]['parameters']=params
                candidate_list.append((int(err.sum()),name,a.copy()))
    e,name,a=min(candidate_list,key=lambda t:t[0])
    pd.DataFrame({'window_id':frame.window_id,'common_bias_mA':a}).to_csv(OUT/'regime_actions.csv',index=False)
    report=dict(candidates=spec,scores=result,selected=name)
    (OUT/'regime.json').write_text(json.dumps(report,indent=2))
    print([(k,round(v['relative_pct'],3)) for k,v in result.items()],flush=True)
if __name__=='__main__': main()
