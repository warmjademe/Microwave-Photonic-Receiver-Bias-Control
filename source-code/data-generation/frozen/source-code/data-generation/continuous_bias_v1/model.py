"""Batch the original small-signal RK4 receiver for independent candidate currents."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
sys.path.insert(0,str(SRC/'joint-bias-screen'))
import generate as pilot

R = pilot.R
ACTIONS = np.arange(25,41)
SEED = 20261208
SLOPE = pilot.demo.THERMAL_RESISTANCE*pilot.demo.HEAT_PER_AMP*.001

def advance(initial,plate,rate,target_heat,seconds,tau):
    """Exact first-order response to P(t)=plate+rate*t plus constant self-heating."""
    q = -np.expm1(-seconds/tau)
    return initial + (plate+target_heat-initial)*q + rate*(seconds-tau*q)

class Chain:
    def __init__(self,device,spec,freq,width,offset_nm):
        self.plant = R.Plant(device,spec,freq)
        self.device = device
        p = self.plant
        self.phy = {k:np.array([r['physical'][k] for r in p.base]) for k in p.base[0]['physical']}
        self.mod = np.array([r['modulation_peak_current_a'] for r in p.base])
        self.nu0 = np.array([r['optical_frequency_hz'] for r in p.base])
        self.centers = 299792458./(299792458./self.nu0+1e-9*offset_nm)
        self.width = width*1e9
        dt = 1e9/(2*p.rx.cfg.sample_rate_hz)
        self.dt = dt
        self.z = np.exp(2j*np.pi*p.freq*dt*1e-9)
        self.half = np.exp(1j*np.pi*p.freq*dt*1e-9)

    def kernels(self,junction,fiber,currents):
        """Return RF kernel, APD standard deviation and each independent laser's RIN kernel."""
        p = self.plant
        u = self.phy
        d = np.asarray(junction)-p.rx.t_ref
        tn = u['carrier_lifetime_s']*np.exp(-d/self.device['t0_k'])
        eta = u['quantum_efficiency']*np.exp(-d/self.device['t1_k'])
        nu = self.nu0-self.nu0**2/299792458.*(self.device['dlambda_nm_per_k']*1e-9)*d
        if np.min(np.diff(np.sort(nu,axis=1),axis=1))<=3.1*np.max(np.abs(p.freq)):
            raise ValueError('Inter-carrier beats approach the receive band.')
        v,eps,beta,nt = (u[k] for k in ('active_volume_cm3','gain_compression_cm3',
            'spontaneous_emission_factor','transparency_density_cm_neg3'))
        g = u['group_velocity_cm_s']*u['differential_gain_cm2']
        gamma,tp = u['mode_confinement_factor'],u['photon_lifetime_s']
        q = 1.602176634e-19
        current = np.asarray(currents)[:,None]*.001
        if np.any(current<=q*v*(nt+1/(gamma*g*tp))/tn):
            raise ValueError('Laser below threshold.')
        low,high = np.zeros_like(tn),np.full_like(tn,1.e18)
        for _ in range(64):
            s = (low+high)/2
            a = g*s/(1+eps*s)
            n = (a*nt+s/(gamma*tp))/(a+beta/tn)
            above = q*v*(n/tn+a*(n-nt))>current
            low,high = np.where(above,low,s),np.where(above,s,high)
        dc = v*eta*6.62607015e-34*nu*s/(2*gamma*tp)
        dn,ds = g*s/(1+eps*s),g*(n-nt)/(1+eps*s)**2
        j = np.empty((*d.shape,2,2))
        j[...,0,0],j[...,0,1] = -1/tn-dn,-ds*1e-3
        j[...,1,0],j[...,1,1] = (gamma*dn+gamma*beta/tn)*1e3,gamma*ds-1/tp
        h = self.dt
        z = self.z
        j *= 1e-9*h
        eye = np.eye(2)
        j2 = j@j
        j3 = j2@j
        matrix = eye+j+j2/2+j3/6+(j3@j)/24
        gain = h/(q*v)*1e-27/6
        b0 = (eye+j+j2/2+j3/4)[...,0]*gain[:,None]
        bm = (4*eye+2*j+j2/2)[...,0]*gain[:,None]
        b1 = eye[:,0]*gain[:,None]
        f0 = b0[...,0,None]+bm[...,0,None]*self.half+b1[...,0,None]*z
        f1 = b0[...,1,None]+bm[...,1,None]*self.half+b1[...,1,None]*z
        d00 = z-matrix[...,0,0,None]
        det = d00*(z-matrix[...,1,1,None])-matrix[...,0,1,None]*matrix[...,1,0,None]
        response = (matrix[...,1,0,None]*f0+d00*f1)/det
        fd = fiber-p.rx.t_ref
        delay = p.codes/51.2e9*(1+p.rx.kappa*fd)+p.rx.fixed_delay_s()*p.rx.kappa*fd
        weight = 10**(-R.FIXED_LOSS_DB/10)*np.exp(-2j*np.pi*delay[:,None]*p.freq)
        detune = (nu-self.centers)[...,None]
        field = pilot.demo.field
        if self.width:
            carrier = field(detune,self.width)
            trans = carrier*(field(detune+p.freq,self.width)+field(detune-p.freq,self.width))/2
            optical_dc = np.sum(dc*carrier[...,0]**2,axis=1)
        else:
            trans = 1.
            optical_dc = dc.sum(axis=1)
        optical_dc *= 10**(-R.FIXED_LOSS_DB/10)
        factor = R.DEMODULATOR_GAIN*R.APD_GAIN*R.RESPONSIVITY_A_PER_W
        w = factor*weight*trans
        k = w*response*((dc/(s/1e15))*self.mod)[...,None]
        rin = w*dc[...,None]*np.sqrt(pilot.RIN_PSD*p.rx.cfg.df_hz)
        m = R.APD_GAIN
        excess = R.IONIZATION_RATIO*m+(1-R.IONIZATION_RATIO)*(2-1/m)
        shot = 2*R.ELECTRON_CHARGE_C*m*m*excess
        sigma = R.DEMODULATOR_GAIN*np.sqrt(p.rx.cfg.df_hz*(
            R.THERMAL_PSD_A2_HZ+shot*(R.RESPONSIVITY_A_PER_W*optical_dc+R.DARK_CURRENT_A)))
        return k,sigma,rin

    def measured(self,junction,fiber,currents,power,bank):
        k,s,r = self.kernels(junction,fiber,currents)
        native,amplified,light = bank
        wave = self.plant.waveforms(k,s,power,amplified)[0]
        wave += np.einsum('abk,fbk->afk',r,light,optimize=False)
        return wave
