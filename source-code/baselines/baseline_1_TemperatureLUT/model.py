import numpy as np
from common import ACTIONS

def address(t):
    raw=np.clip(np.rint((t-25.)/.85)+128,0,255).astype(int)
    return raw >> 1

def fit(x,costs):
    idx=address(x[:,1]); occupied=np.unique(idx)
    codes=np.array([ACTIONS[costs[idx==v].mean(axis=0).argmin()] for v in occupied])
    table=codes[np.abs(np.arange(128)[:,None]-occupied).argmin(1)]
    return lambda v: table[address(v[:,1])]
