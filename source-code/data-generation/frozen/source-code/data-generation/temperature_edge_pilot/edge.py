"""One-mechanism screen; run in a sibling directory of chirp_filter_pilot."""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'chirp_filter_pilot'))
from native_phase import source_responses
from chirp_screen import C, OPTICS, BASE, BITS, Chain, R, SLOPE, advance, config, pilot, snapshot, write_csv
from dataclasses import replace

CURRENTS=np.array([32,36,40])
TEMPS=range(25,32)
POWERS=(-95,-89)
OFFSETS=(-.04,0.,.04)


def load_csv(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def state_after(chain,plate,temps,ma,sec):
    tau=chain.device['tau_laser_s']
    jt,ft,wt=temps
    junction=advance(jt,plate,0.,SLOPE*(ma[:,None]-25),sec,tau)
    fiber=advance(ft,plate,0.,0.,sec,chain.device['tau_fiber_s'])
    wdm=advance(wt,plate,0.,0.,sec,120.)
    if chain.width:
        s=source_responses(chain,junction,fiber,wdm,ma)['source_full']
    else:
        # An all-pass intensity detector has identical carrier/sideband weights.
        s=snapshot(chain,junction,fiber,wdm,ma,replace(BASE,wdm_nm_per_K=OPTICS))
    return s,junction,wdm


def observe(chain,resp,bank,dbm):
    w=resp.waveform(dbm,bank)[0]
    sym=R.recover(chain.plant.sc,w)
    z=sym/np.sqrt(np.mean(abs(sym)**2))
    points=R.QPSK_POINTS
    spread=np.mean(np.min(abs(z[...,None]-points),axis=-1))/np.sqrt(2)
    watts=25*np.mean(np.sum(abs(w)**2,axis=-1))
    return 10*np.log10(watts),spread,np.mean((abs(z)**2-1)**2)


def run(task):
    dev,temperatures,powers,batches=task
    spec,d,_=config(dev)
    offset=OFFSETS[(dev-(7100 if dev<7200 else 7200))%3]
    chains=[Chain(d,spec,16,width,np.full(64,offset)) for width in [50,0]]
    records,observed,physics=[],[],[]
    for temp in temperatures:
        def prepare(tau,rise=0.):
            at_target=advance(25+rise,25,(temp-25)/300,rise,300,tau)
            return advance(at_target,temp,0,rise,120,tau)
        temps=prepare(d['tau_laser_s'],11*SLOPE),prepare(d['tau_fiber_s']),prepare(120)
        sensor=d['sensors']['laser_plate']
        rng=np.random.default_rng(np.random.SeedSequence([90011,dev]))
        read=sensor['lsb_k']*np.rint((prepare(sensor['lag_s'])+sensor['bias_k']+
                             rng.normal(scale=sensor['noise_sd_k']))/sensor['lsb_k'])
        for optic,chain in zip(('finite','flat'),chains):
            common=dict(dev=dev,temp=temp,optic=optic,offset_nm=offset)
            pre,_,_=state_after(chain,temp,temps,np.array([36]),0)
            for p in powers:
                features=[observe(chain,pre,pilot.make_bank(chain.plant,[90012,dev,rep],5),p) for rep in range(4)]
                power,scatter,modulus=np.mean(features,axis=0)
                observed.append(dict(**common,dbm=p,plate_read=read,power=power,scatter=scatter,modulus=modulus))
            counts=np.zeros((len(powers),batches,3),dtype=int)
            for t in (100,300,500):
                state,junction,wdm=state_after(chain,temp,temps,CURRENTS,t)
                if optic=='finite':
                    centers=C/(C/chain.centers+OPTICS*1e-9*(wdm-chain.plant.rx.t_ref))
                    for i,ma in enumerate(CURRENTS):
                        _,_,(_,ms,*_)=chain.plant.response(junction[i],prepare(d['tau_fiber_s']),ma)
                        nu=np.array([m['equilibrium']['optical_frequency_hz'] for m in ms])
                        detuning=(nu-centers)*1e-9
                        physics.append(dict(**common,t=t,current=ma,junction=float(junction[i].mean()),
                                    center_offset_GHz=float(np.mean(detuning)),incident_mW=1000*state.incident_W[i]))
                for b in range(batches):
                    bank=pilot.make_bank(chain.plant,[90013,dev,t,b],10)
                    for pi,p in enumerate(powers):
                        wave=state.waveform(p,bank)
                        counts[pi,b]+=pilot.demo.errors(chain.plant.sc,wave,bank[0][0])
            for pi,p in enumerate(powers):
                for b in range(batches):
                    for i,ma in enumerate(CURRENTS):
                        records.append(dict(**common,dbm=p,batch=b,current=ma,errors=counts[pi,b,i],bits=3*BITS))
    return records,observed,physics


def pack(path):
    from collections import defaultdict
    result=defaultdict(lambda:None)
    for r in load_csv(path/'counts.csv'):
        key=(int(r['dev']),int(r['temp']),int(r['dbm']),r['optic'])
        if result[key] is None:
            result[key]=np.zeros((8 if key[0]<7200 else 24,3),int)
        result[key][int(r['batch']),list(CURRENTS).index(int(r['current']))]=int(r['errors'])
    return result


def advantage(counts,i,j):
    diff=counts[:,j]-counts[:,i]
    pp=100*diff.mean()/(3*BITS)
    return np.all(diff.reshape(2,-1).sum(axis=1)>0) and pp>=.1


def clear(counts,i):
    return all(advantage(counts,i,j) for j in range(3) if i!=j)


def select(out):
    groups=pack(out)
    results=[]
    for t in list(TEMPS)[1:]:
        for p in POWERS:
            pairs=[(groups[d,25,p,'finite'],groups[d,t,p,'finite']) for d in range(7100,7106)]
            margin=min(np.mean([np.mean(a[:,0]-a[:,2]) for a,b in pairs]),
                       np.mean([np.mean(b[:,2]-b[:,0]) for a,b in pairs]))*100/(3*BITS)
            results.append(dict(warm=t,dbm=p,matches=sum(int(clear(a,2) and clear(b,0)) for a,b in pairs),
                   warm32=sum(int(clear(b,0)) for a,b in pairs),cool40=sum(int(clear(a,2)) for a,b in pairs),
                   direction_only=sum(int(advantage(a,2,0) and advantage(b,0,2)) for a,b in pairs),margin_pp=margin))
    best=max(results,key=lambda r:(r['matches'],r['margin_pp'],-r['warm'],-r['dbm']))
    write_csv(out/'screen.csv',results)
    (out/'selected.json').write_text(json.dumps(best,indent=2))
    return best


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--confirm',type=Path)
    args=parser.parse_args()
    if args.confirm:
        s=json.loads(args.confirm.read_text())
        tasks=[(d,[25,s['warm']],[s['dbm']],24) for d in range(7200,7209)]
    else:
        tasks=[(d,list(TEMPS),POWERS,8) for d in range(7100,7106)]
    args.out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=3) as pool:
        outputs=list(pool.map(run,tasks))
    for index,name in enumerate(['counts','observations','optics']):
        write_csv(args.out/(name+'.csv'),[r for part in outputs for r in part[index]])
    if not args.confirm:
        print(select(args.out),flush=True)
    print(len(outputs),'devices complete')
