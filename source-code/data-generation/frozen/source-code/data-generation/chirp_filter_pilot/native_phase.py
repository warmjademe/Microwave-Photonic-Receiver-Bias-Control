from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import json
import sys
import numpy as np
import chirp_screen as sc
from chirp_screen import C, BASE, OPTICS, R, Chain, config, phase_filter, pilot, snapshot, write_csv

def linear_phase(jac, phase_n, s_scaled, freq, h):
    # N/1e18, S/1e15, phase in radians; nanosecond time coordinate.
    eye=np.eye(3)
    a=np.zeros((*jac.shape[:-2],3,3))
    a[...,:2,:2]=jac
    a[...,2,0]=phase_n
    a*=h
    a2=a@a
    a3=a2@a
    mat=eye+a+a2/2+a3/6+(a3@a)/24
    # Unit carrier-state forcing. Only phase/photon and carrier/photon ratios enter the filter.
    b0=(eye+a+a2/2+a3/4)[..., :, 0]/6
    bm=(4*eye+2*a+a2/2)[..., :, 0]/6
    b1=eye[:,0]/6
    z=np.exp(2j*np.pi*freq*h*1e-9)
    force=b0[...,None]+bm[...,None]*np.exp(1j*np.pi*freq*h*1e-9)+b1[:,None]*z
    d00=z-mat[...,0,0,None]
    d11=z-mat[...,1,1,None]
    m01=mat[...,0,1,None]
    m10=mat[...,1,0,None]
    det=d00*d11-m01*m10
    n=(d11*force[...,0,:]+m01*force[...,1,:])/det
    s=(m10*force[...,0,:]+d00*force[...,1,:])/det
    phi=(mat[...,2,0,None]*n+mat[...,2,1,None]*s+force[...,2,:])/(z-1)
    return 2*s_scaled[...,None]*phi/s, s


def source_responses(c,junction,fiber,wdm,ma):
    compare=sc_source(c,junction,fiber,wdm,ma)
    base=compare['native']
    p=c.plant
    u=c.phy
    nu=c.nu0-c.nu0**2/C*c.device['dlambda_nm_per_k']*1e-9*(junction-p.rx.t_ref)
    centers=C/(C/c.centers+OPTICS*1e-9*(wdm-p.rx.t_ref))
    d0=(nu-centers)[...,None]
    f=p.freq
    h0=pilot.demo.field(d0,c.width)
    native=h0*(pilot.demo.field(d0+f,c.width)+pilot.demo.field(d0-f,c.width))/2
    v,eps,beta,nt,gamma,tp,alpha=[u[k] for k in ['active_volume_cm3','gain_compression_cm3',
        'spontaneous_emission_factor','transparency_density_cm_neg3','mode_confinement_factor',
        'photon_lifetime_s','linewidth_enhancement_factor']]
    g=u['differential_gain_cm2']*u['group_velocity_cm_s']
    tn=u['carrier_lifetime_s']*np.exp(-(junction-p.rx.t_ref)/c.device['t0_k'])
    eta=u['quantum_efficiency']*np.exp(-(junction-p.rx.t_ref)/c.device['t1_k'])
    loss=10**(-R.FIXED_LOSS_DB/10)
    gain=R.DEMODULATOR_GAIN*R.APD_GAIN*R.RESPONSIVITY_A_PER_W
    dc=np.abs(base.rin[:,:,:1])/native[:,:,:1]/(gain*loss*np.sqrt(pilot.RIN_PSD*p.rx.cfg.df_hz))
    s=dc[...,0]*(2*gamma*tp)/(v*eta*6.62607015e-34*nu)
    dn=g*s/(1+eps*s)
    n=(dn*nt+s/(gamma*tp))/(dn+beta/tn)
    ds=g*(n-nt)/(1+eps*s)**2
    jac=np.empty((*s.shape,2,2))
    jac[...,0,0],jac[...,0,1]=(-1/tn-dn)*1e-9,-ds*1e-12
    jac[...,1,0],jac[...,1,1]=(gamma*dn+gamma*beta/tn)*1e-6,(gamma*ds-1/tp)*1e-9
    q,_=linear_phase(jac,alpha*gamma*g*5e8,s/1e15,f,c.dt)
    shift=alpha/(4*np.pi)*(gamma*g*(n-nt)-1/tp)
    result={'native':base,'literature':compare['chirp']}
    for name,pull,disp in [('source_ac',0,0),('source_full',1,0),('source_disp',1,12)]:
        off=d0+pull*shift[...,None]
        def field(x):
            return phase_filter(x,c.width,disp,(C/centers)[:,None])
        carrier=field(off)
        up=field(off+f)*carrier.conj()
        down=carrier*field(off-f).conj()
        pure=(up+down)/2
        mod=pure+.5j*q*(up-down)
        inc=loss*np.sum(dc[...,0]*abs(carrier[...,0])**2,axis=1)
        m=R.APD_GAIN
        excess=R.IONIZATION_RATIO*m+(1-R.IONIZATION_RATIO)*(2-1/m)
        shot=2*R.ELECTRON_CHARGE_C*m*m*excess
        sigma=R.DEMODULATOR_GAIN*np.sqrt(p.rx.cfg.df_hz*(R.THERMAL_PSD_A2_HZ+
                  shot*(inc*R.RESPONSIVITY_A_PER_W+R.DARK_CURRENT_A)))[:,None]
        result[name]=replace(base,k=base.k*mod/native,rin=base.rin*pure/native,sigma=sigma,
                            incident_W=inc,dc_signal_A=m*R.RESPONSIVITY_A_PER_W*inc)
    return result

sc_source=sc.responses

def run(dev):
    with patch.object(sc,'responses',source_responses):
        return sc.run(dev)

def verify():
    spec,dev,_=config(6100);c=Chain(dev,spec,16,50,np.zeros(64))
    checks=[]
    for i in (25,40):
        j=np.full((1,64),27.)
        _,_,(rs,ms,*_)=c.plant.response(j[0],27,i)
        full=source_responses(c,j,27.,27.,[i])['source_full']
        centers=C/(C/c.centers+OPTICS*1e-9*(27-c.plant.rx.t_ref))
        real_dc=np.array([m['equilibrium']['optical_dc_w'] for m in ms])
        nu=np.array([m['equilibrium']['optical_frequency_hz'] for m in ms])
        power=np.sum(real_dc*pilot.demo.field(nu-centers,c.width)**2)*10**(-R.FIXED_LOSS_DB/10)
        np.testing.assert_allclose(full.incident_W,power,rtol=3e-12)
        r,m=rs[0],ms[0];p=r['physical'];eq=m['equilibrium']
        g=p['differential_gain_cm2']*p['group_velocity_cm_s']
        gamma=p['mode_confinement_factor'];alpha=p['linewidth_enhancement_factor']
        ref_phi=alpha*gamma*g*5e8
        freq=np.array([16e9])
        q,sresponse=linear_phase(m['current_jacobian'],ref_phi,np.asarray(m['state_bias'][1]),freq,c.dt)
        idx=int(np.argmin(abs(c.plant.freq-freq[0])))
        np.testing.assert_allclose(c.plant.freq[idx],freq[0])
        np.testing.assert_allclose(sresponse*c.dt*m['current_input'][0],m['response'][idx,1],rtol=1e-11)
        # Reference uses explicit time-domain RK4 of the unlinearized three ODEs at their true DC operating point.
        V=p['active_volume_cm3'];nt=p['transparency_density_cm_neg3'];eps=p['gain_compression_cm3']
        tn=p['carrier_lifetime_s'];tp=p['photon_lifetime_s'];beta=p['spontaneous_emission_factor']
        h=c.dt
        def rhs(y,t):
            n,s=y[:2]*np.array([1e18,1e15])
            current=i*.001+1e-7*np.cos(2*np.pi*freq[0]*1e-9*t)
            stim=g*(n-nt)*s/(1+eps*s)
            return np.array([(current/(1.602176634e-19*V)-n/tn-stim)*1e-27,
                      (gamma*stim-s/tp+gamma*beta*n/tn)*1e-24,
                      alpha/2*(gamma*g*(n-nt)-1/tp)*1e-9])
        y=np.r_[m['state_bias'],0.]
        values=[]
        nsteps=2048
        for k in range(nsteps):
            t=k*h
            a=rhs(y,t); b=rhs(y+h*a/2,t+h/2); e=rhs(y+h*b/2,t+h/2); z=rhs(y+h*e,t+h)
            y=y+h*(a+2*b+2*e+z)/6
            values.append(y.copy())
        trace=np.array(values[-1024:])
        t=(np.arange(nsteps-1024,nsteps)+1)*h
        fit=np.column_stack([np.ones(len(t)),t-t.mean(),np.cos(2*np.pi*16*t),np.sin(2*np.pi*16*t)])
        pars=np.linalg.lstsq(fit,trace,rcond=None)[0]
        amps=pars[2]-1j*pars[3]
        direct=2*m['state_bias'][1]*amps[2]/amps[1]
        err=float(abs(direct-q[0])/abs(q[0]))
        assert err<.001,err
        checks.append(dict(ma=i,branch0_16GHz_relative_error=err,dc_reconstruction_relative_error=float(abs(power-full.incident_W[0])/power)))
    return dict(alpha_range=[float(c.phy['linewidth_enhancement_factor'].min()),float(c.phy['linewidth_enhancement_factor'].max())],
                checks=checks)

if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
    check=verify()
    (out/'verified.json').write_text(json.dumps(check,indent=2));print(check,flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        parts=list(pool.map(run,range(6100,6112)))
    rows=[r for a,_ in parts for r in a];obs=[r for _,b in parts for r in b]
    assert len(rows)==28800 and len(obs)==480
    write_csv(out/'counts.csv',rows);write_csv(out/'observations.csv',obs)
