import numpy as np
from common import ACTIONS

def fit(x,costs):
    t=x[:,1]-25.
    target=ACTIONS[costs.argmin(axis=1)]
    base,slope=np.polynomial.polynomial.polyfit(t,target,1)
    tc1=np.clip(np.rint(slope/base*8192),-128,127)
    def predict(v):
        return np.clip(np.rint(base*(1.+tc1*(v[:,1]-25.)/8192.)),25,40).astype(int)
    return predict
