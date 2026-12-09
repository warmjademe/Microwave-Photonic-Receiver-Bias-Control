"""Virtual sensors. Test controllers receive only scalar monitor readings for requested commands."""
import sys
import numpy as np
from pathlib import Path
SOURCE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str((SOURCE/'data-generation/bias_passband_dataset').resolve()))
from generate_fast import generator as g,source_full,edge

def reference_power(dev):
    edge.source_responses=source_full
    spec,d,_=g.config(dev)
    chain=g.Chain(d,spec,3,0,np.zeros(64))
    _,_,_,_,ma,_,_=next(g.scenarios(dev))
    temps,_=g.prepare(d,25.,25.,36,36)
    response,_,_=g.state_after(chain,25.,temps,np.array([35,36,37]),0)
    p=response.incident_W
    return p[1],(np.log(p[2])-np.log(p[0]))/2.

class PowerMeter:
    def __init__(self,plant,snapshot,dbm,rng,n=1000):
        signal=500*np.sqrt(.001*10**(dbm/10))*np.sum(snapshot.k*plant.channel[None,:,:],axis=1)
        excess=290/plant.rx.cfg.temperature_k*(10**(g.pilot.NF/10)-1)
        var=500**2*plant.noise_power*(1+excess)*np.sum(abs(snapshot.k)**2,axis=1)
        var+=np.abs(snapshot.sigma)**2+np.sum(abs(snapshot.rin)**2,axis=1)
        assert np.isfinite(var).all() and (var>0).all()
        self.signal=signal
        self.std=np.sqrt(var)
        sc=plant.sc
        bits=rng.integers(0,2,(n,398),dtype=np.int8)
        groups=bits.reshape(n,-1,2)
        steps=np.array([0,1,3,2])[2*groups[:,:,0]+groups[:,:,1]]
        ix=np.column_stack([np.zeros(n,int),steps.cumsum(1)])%4
        symbols=g.R.QPSK_POINTS[ix]
        coeff=np.fft.fft(symbols,axis=1)[:,sc.k%200]*sc.p
        self.coeff=coeff/np.linalg.norm(coeff,axis=1,keepdims=True)
        np.testing.assert_allclose(self.coeff[0],sc.coefficients(sc.bits_to_symbols(bits[0])),atol=2e-13)
        # Given a command, independent antenna, LNA, APD and RIN terms sum to one complex Gaussian per bin.
        self.noise=g.R.cn(rng,self.coeff.shape)
    def meter(self):
        history=[]
        def read(ma):
            i=len(history);a=ma-25
            wave=self.signal[a]*self.coeff[i]+self.std[a]*self.noise[i]
            value=-10*np.log10(25*np.vdot(wave,wave).real)
            history.append((ma,value))
            return value
        return read,history
