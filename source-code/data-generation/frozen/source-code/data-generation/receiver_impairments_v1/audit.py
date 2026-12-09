import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np
from impairments import HERE, Settings, snapshot, wu_response, rin_scale, ImpairedTrajectory, Trajectory, R
sys.path.insert(0,str(HERE.parents[1]/'thermal-order-validation'))
from sweep import config, heat, Chain, pilot, BITS
from dataset import DESIGN

BASE=Settings()
WDM=replace(BASE,wdm_nm_per_K=.065)
RIN=replace(BASE,colored_rin_fraction=.5)
BOTH=replace(WDM,colored_rin_fraction=.5)
CASES={
    'original':BASE, 'filter_drift':WDM, 'rin_shape':RIN,'both':BOTH,
    'alternative_fixed':replace(BOTH,extra_optical_loss_db=25,detector='wu_fixed'),
    'alternative_loaded':replace(BOTH,extra_optical_loss_db=25,detector='wu_loaded'),
    'alternative_loaded_high_k':replace(BOTH,extra_optical_loss_db=25,detector='wu_loaded',wu_k=.9)
}
CURRENTS=[25,32,40]

def direct_power(chain,junction,temp,ma,cfg):
    _,_,(routes,models,_,_,_) = chain.plant.response(junction,temp,ma)
    optical = np.array([model['equilibrium']['optical_dc_w'] for model in models])
    nu = np.array([r['optical_frequency_hz'] for r in routes])
    centers = 299792458./(299792458./chain.centers+cfg.wdm_nm_per_K*1e-9*(temp-chain.plant.rx.t_ref))
    field = pilot.demo.field(nu-centers,chain.width or None)
    return np.sum(optical*field**2)*10**(-(R.FIXED_LOSS_DB+cfg.extra_optical_loss_db)/10)

def one_device(dev):
    spec,device,_ = config(dev)
    rows=[]
    load_error=[]
    for f in [6,16]:
        chain=Chain(device,spec,f,50,np.zeros(64))
        banks=[pilot.make_bank(chain.plant,[dev,80911,f,rep],10) for rep in range(3)]
        for t in [25,27]:
            junction=heat(t,device['tau_laser_s'],25,600,CURRENTS)
            for name,cfg in CASES.items():
                state=snapshot(chain,junction,t,t,CURRENTS,cfg)
                if name in ('original','both','alternative_loaded'):
                    p=np.array([direct_power(chain,j,t,i,cfg) for j,i in zip(junction,CURRENTS)])
                    np.testing.assert_allclose(state.incident_W,p,rtol=2e-8,atol=1e-14)
                    load_error.extend(abs(state.incident_W-p)/p)
                for batch,bank in enumerate(banks):
                    wave=state.waveform(-95,bank)
                    errors=pilot.demo.errors(chain.plant.sc,wave,bank[0][0])
                    if name=='original':
                        np.testing.assert_array_equal(wave,chain.measured(junction,t,CURRENTS,-95,bank))
                    for ma,p,i,e in zip(CURRENTS,state.incident_W,state.dc_signal_A,errors):
                        rows.append(dict(dev=dev,rf_GHz=f,board_C=t,case=name,current_mA=ma,batch=batch,
                                     input_W=p,signal_dc_A=i,errors=int(e),bits=BITS))
    return rows,max(load_error)

def checks():
    dev=next(d for d,v in DESIGN.items() if v['split']=='train' and v['width_GHz']==50)
    a,b,c=Trajectory(dev,0),ImpairedTrajectory(dev,0,BASE),ImpairedTrajectory(dev,0,BOTH)
    history=[]
    for i in range(4):
        _,expected=a.score(i,CURRENTS)
        _,seen=b.score(i,CURRENTS)
        np.testing.assert_array_equal(expected,seen)
        np.testing.assert_allclose(a.observe(i),b.observe(i),rtol=1e-13)
        assert np.isfinite(c.observe(i)).all()
        _,counts=c.score(i,CURRENTS)
        assert np.all((counts>=0)&(counts<=BITS))
        action=int(a.behavior[i])
        for env in [a,b,c]:
            env.commit(i,action)
        np.testing.assert_array_equal(a.junction,b.junction)
        history.append([float(c.plate[i+1]),c.wdm_C])
    assert any(abs(t-h)>.001 for t,h in history)
    power=np.array([1e-5,1e-3])
    r,s,bw,pole=wu_response(power,np.array([0.,16e9,25e9]))
    np.testing.assert_allclose(r,[4.60,1.67])
    np.testing.assert_allclose(bw,[16e9,25e9])
    np.testing.assert_allclose(abs(pole[[0,1],[1,2]])**2,.5)
    x=1e-4
    dp=x*1e-6
    rr,ss,_,_=wu_response(np.array([x-dp,x,x+dp]),[0.])
    np.testing.assert_allclose(((x+dp)*rr[2]-(x-dp)*rr[0])/(2*dp),ss[1],rtol=2e-9)
    rejected=0
    for p,f in [(1e-6,16e9),(.02,16e9),(.0001,55e9)]:
        try:
            wu_response([p],np.array([f]))
        except ValueError:
            rejected+=1
    assert rejected==3
    jac=np.array([[[-1.,-4.],[5.,-1.]]])
    scale=rin_scale(jac,np.array([0.,1e9,20e9]),.5)
    np.testing.assert_allclose(scale[:,0],1.)
    np.testing.assert_allclose(rin_scale(jac,np.array([1e9,20e9]),0.),1.)
    assert np.all(scale>=np.sqrt(.5)) and np.ptp(scale)>0
    return dict(trajectory_steps=4,off_per_window_matches=36,reference_response_points=2,
                out_of_range_checks=rejected,illustrative_filter_states_C=history)

if __name__=='__main__':
    output=Path(sys.argv[1])
    output.mkdir(exist_ok=False)
    checks_done=checks()
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(one_device,range(5000,5004)))
    rows=[r for part,_ in results for r in part]
    assert len(rows)==4*2*2*len(CASES)*3*3
    with (output/'raw.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary={}
    for name in CASES:
        group=[r for r in rows if r['case']==name]
        summary[name]=dict(mean_ber_pct=100*sum(r['errors'] for r in group)/sum(r['bits'] for r in group),
                         min_incident_mW=min(r['input_W'] for r in group)*1000,
                         max_incident_mW=max(r['input_W'] for r in group)*1000)
    checks_done.update(source_sha256={p:hashlib.sha256((HERE/p).read_bytes()).hexdigest()
                          for p in ['audit.py','impairments.py','protocol.md']},
                     max_relative_disagreement_direct_power=max(err for _,err in results),
                     reference_diode_outside_without_attenuator=sum(r['case']=='both' and r['batch']==0 and
                         not 1e-5<=r['input_W']<=1e-3 for r in rows),
                     total_workpoints=48,rows=len(rows),summary=summary)
    (output/'audit.json').write_text(json.dumps(checks_done,indent=2))
    print(json.dumps(checks_done,indent=2))
