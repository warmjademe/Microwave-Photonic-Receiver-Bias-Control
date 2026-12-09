"""MAX24002: temperature_uncal upper seven bits address a 128-entry bias lookup table."""
import numpy as np
from common import ACTIONS

def address(t):
    # Factory calibration anchor maps 25 C to ADC midscale. Typical reporting resolution 0.85 C/LSB.
    raw=np.clip(np.rint((t-25.)/.85)+128,0,255).astype(int)
    return raw >> 1

def fit(x,costs):
    idx=address(x[:,1]); occupied=np.unique(idx)
    codes=np.array([ACTIONS[costs[idx==v].mean(axis=0).argmin()] for v in occupied])
    table=codes[np.abs(np.arange(128)[:,None]-occupied).argmin(1)]
    return lambda v: table[address(v[:,1])]
