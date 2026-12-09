"""Evaluate just the finite-bandwidth source_full response used by the dataset."""
from dataclasses import replace
import numpy as np
from edge import BASE,C,OPTICS,R,pilot,snapshot
from native_phase import linear_phase


def source_full(chain,junction,fiber,wdm,ma):
    base=snapshot(chain,junction,fiber,wdm,ma,replace(BASE,wdm_nm_per_K=OPTICS))
    plant=chain.plant
    phy=chain.phy
    nu=chain.nu0-chain.nu0**2/C*chain.device['dlambda_nm_per_k']*1e-9*(junction-plant.rx.t_ref)
    centers=C/(C/chain.centers+OPTICS*1e-9*(wdm-plant.rx.t_ref))
    d0=(nu-centers)[...,None]
    f=plant.freq
    field=pilot.demo.field
    native=field(d0,chain.width)*(field(d0+f,chain.width)+field(d0-f,chain.width))/2
    v,eps,beta,nt,gamma,tp,alpha=[phy[k] for k in ('active_volume_cm3','gain_compression_cm3',
        'spontaneous_emission_factor','transparency_density_cm_neg3','mode_confinement_factor',
        'photon_lifetime_s','linewidth_enhancement_factor')]
    g=phy['differential_gain_cm2']*phy['group_velocity_cm_s']
    tn=phy['carrier_lifetime_s']*np.exp(-(junction-plant.rx.t_ref)/chain.device['t0_k'])
    eta=phy['quantum_efficiency']*np.exp(-(junction-plant.rx.t_ref)/chain.device['t1_k'])
    loss=10**(-R.FIXED_LOSS_DB/10)
    gain=R.DEMODULATOR_GAIN*R.APD_GAIN*R.RESPONSIVITY_A_PER_W
    dc=np.abs(base.rin[:,:,:1])/native[:,:,:1]/(gain*loss*np.sqrt(pilot.RIN_PSD*plant.rx.cfg.df_hz))
    s=dc[...,0]*(2*gamma*tp)/(v*eta*6.62607015e-34*nu)
    dn=g*s/(1+eps*s)
    n=(dn*nt+s/(gamma*tp))/(dn+beta/tn)
    ds=g*(n-nt)/(1+eps*s)**2
    jac=np.empty((*s.shape,2,2))
    jac[...,0,0],jac[...,0,1]=(-1/tn-dn)*1e-9,-ds*1e-12
    jac[...,1,0],jac[...,1,1]=(gamma*dn+gamma*beta/tn)*1e-6,(gamma*ds-1/tp)*1e-9
    q,_=linear_phase(jac,alpha*gamma*g*5e8,s/1e15,f,chain.dt)
    shift=alpha/(4*np.pi)*(gamma*g*(n-nt)-1/tp)
    off=d0+shift[...,None]
    carrier=field(off,chain.width).astype(np.complex128)
    up=field(off+f,chain.width).astype(np.complex128)*carrier.conj()
    down=carrier*field(off-f,chain.width).astype(np.complex128).conj()
    pure=(up+down)/2
    modulation=pure+.5j*q*(up-down)
    inc=loss*np.sum(dc[...,0]*abs(carrier[...,0])**2,axis=1)
    m=R.APD_GAIN
    excess=R.IONIZATION_RATIO*m+(1-R.IONIZATION_RATIO)*(2-1/m)
    shot=2*R.ELECTRON_CHARGE_C*m*m*excess
    sigma=R.DEMODULATOR_GAIN*np.sqrt(plant.rx.cfg.df_hz*(R.THERMAL_PSD_A2_HZ+
             shot*(inc*R.RESPONSIVITY_A_PER_W+R.DARK_CURRENT_A)))[:,None]
    return {'source_full':replace(base,k=base.k*modulation/native,rin=base.rin*pure/native,
                              sigma=sigma,incident_W=inc,dc_signal_A=m*R.RESPONSIVITY_A_PER_W*inc)}
