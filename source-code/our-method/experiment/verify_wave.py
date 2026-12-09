from final_three import *
from study import ACTION
f=obs('test'); design=pd.read_csv(DEST/'test/sampling_index.csv.gz',float_precision='round_trip').set_index('window_id')
checks=0
for width,frame in f.groupby('width_GHz'):
    row=next(frame.itertuples(index=False));d=int(row.device_id)
    with np.load(TARGET/'windows'/f'{d}.npz') as z:
        e=z['errors'][np.where(z['ids']==row.window_id)[0][0]];target=z['sse'][np.where(z['ids']==row.window_id)[0][0]]; ma=np.flatnonzero(e[0]>=0)
    cond,seed=state_info(row,design.loc[row.window_id]);dev,chain=state_objects(d,int(row.rf_GHz),{})
    tt,_=g.prepare(dev,cond[2],cond[1],cond[3],cond[4]);total=np.zeros_like(e);sse=np.zeros_like(target)
    for sec in mids(int(row.horizon_s)):
        snap,_,_=g.state_after(chain,cond[1],tt,ACTION,sec)
        for j,ns in enumerate(SEEDS):
            for b in range(g.BATCHES):
                bank=g.pilot.make_bank(chain.plant,[*seed,ns,sec,b],10);bits=bank[0][0];wave=snap.waveform(cond[5],bank)
                total[j]+=g.pilot.demo.errors(chain.plant.sc,wave,bits)
                ref=np.stack([chain.plant.sc.bits_to_symbols(v) for v in bits])
                for i in ma:sse[j,i]+=measure(chain.plant.sc,wave[i],bits,ref)[0]
    np.testing.assert_array_equal(e[:,ma],total[:,ma])
    np.testing.assert_allclose(target[:,ma],sse[:,ma],rtol=1e-12)
    checks+=len(ma)*3
print('Four optical widths, cross-checked BER/EVM on all executed currents and payloads:',checks)
