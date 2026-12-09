"""First-order laser bias feedforward in LTC5100 constant-current mode, second-order register zero."""
import numpy as np
from common import ACTIONS

def fit(x,costs):
    t=x[:,1]-25.
    target=ACTIONS[costs.argmin(axis=1)]
    base,slope=np.polynomial.polynomial.polyfit(t,target,1)
    # Signed 8-bit register; one first-order coefficient LSB is 2^-13 per degree.
    tc1=np.clip(np.rint(slope/base*8192),-128,127)
    def predict(v):
        return np.clip(np.rint(base*(1.+tc1*(v[:,1]-25.)/8192.)),25,40).astype(int)
    return predict
