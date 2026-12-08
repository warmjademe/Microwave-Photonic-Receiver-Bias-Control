"""Fit bounded, condition-specific readout weights from device-held-out training forecasts."""
import numpy as np
class AdaptiveCorrection:
    def __init__(self,x,p,c,y):
        self.gain={}
        # Estimate a correction on relative costs near a decision boundary. The
        # curves and waveform residuals are forecasts on held-out training devices.
        cols=np.arange(16)
        numerator=np.zeros(len(x))
        denominator=np.zeros(len(x))
        for price in [0.,.025,.075,.15,.30]:
            cost=p+price*cols
            w=np.exp(-np.minimum((cost-cost.min(1,keepdims=True))/.40,40))
            w/=w.sum(1,keepdims=True)
            z=c-(w*c).sum(1,keepdims=True)
            err=y-p;err-= (w*err).sum(1,keepdims=True)
            # Prevent a small set of high-error records from setting every regime's weight.
            den=(w*z*z).sum(1)
            norm=np.maximum(den,.01)
            numerator+=(w*z*err).sum(1)/norm
            denominator+=den/norm
        numerator/=5;denominator/=5
        global_gain=np.clip(numerator.sum()/(denominator.sum()+1e-9),0,1)
        for bw,h in np.unique(x[:,[7,8]],axis=0):
            m=(x[:,7]==bw)&(x[:,8]==h)
            self.gain[bw,h]=float(np.clip((numerator[m].sum()+24*global_gain)/(denominator[m].sum()+24),0,1))
    def __call__(self,x,residual):
        return np.array([self.gain[b,h] for b,h in x[:,[7,8]]])[:,None]*residual
