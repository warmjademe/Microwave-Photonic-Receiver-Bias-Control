"""Replace the two frozen components one at a time using the same per-block current budget."""
import json
import numpy as np
import pandas as pd
from joint_models import ROOT, OUT, FIELDS, Candidate, obs, ordered,actions_for,REF
from edge_terminal import Terminal,forest_curve
from replay_joint import full_cube

def main():
    f=obs('test'); x=f[list(FIELDS)].to_numpy(float);seq=np.arange(len(f)); order,off=ordered(f)
    bank=full_cube(f)
    params=json.loads((OUT/'joint_freeze.json').read_text())['settings']['bandwidth_and_duration']
    original=Candidate(ROOT,'anchor');direct=Terminal(ROOT/'extra.npz',ROOT/'table.npz')
    with np.load(OUT/'curves.npz') as data:
        np.testing.assert_array_equal(data['ids'],f.window_id)
        curves={'bolt':data['bolt'],'blend':.75*data['bolt']+.25*data['extra16']}
    base=np.stack([forest_curve(row,*direct.trees) for row in x])
    group=(f.width_GHz.to_numpy(int)+1)*2+(f.horizon_s.to_numpy(int)>120)
    out={};all_a={}
    for estimator in ['direct','response']:
        for allocator in ['basic','conditioned']:
            a=np.zeros(len(x),int)
            for key,v in params.items():
                mask=group==int(key)
                q=base if estimator=='direct' else curves[v['curve']]
                scale=v['continuation'] if allocator=='conditioned' else 1.
                correction=v['correction'] if allocator=='conditioned' else 0.
                a[mask]=actions_for(x,q,order,off,original.table*scale,original.coef*correction)[mask]
            for j in range(len(off)-1):
                g=order[off[j]:off[j+1]];assert a[g].sum()==36*len(g)
            e=bank[seq,:,a-25].sum(0);key=estimator+'_'+allocator
            out[key]=dict(per_batch=e.tolist(),errors=int(e.sum()),ber_pct=100*e.sum()/(len(f)*3*47760))
            all_a[key]=a
    expected=pd.read_csv(OUT/'final_actions.csv.gz').set_index('window_id').loc[f.window_id]
    np.testing.assert_array_equal(all_a['response_conditioned'],expected.bandwidth_and_duration)
    assert out['direct_basic']['errors']==2294970
    (OUT/'joint_ablation.json').write_text(json.dumps(out,indent=2))
    print(out,flush=True)
if __name__=='__main__':main()
