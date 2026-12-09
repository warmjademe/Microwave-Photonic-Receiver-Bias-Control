"""Mak et al. 5 full coordinate sweeps followed by at most 30 Nelder-Mead iterations."""
import numpy as np
from scipy.optimize import minimize
from common import ACTIONS

def select(current,read_loss):
    for _ in range(5):
        values=[read_loss(int(i)) for i in ACTIONS]
        current=int(ACTIONS[np.argmin(values)])
    def scalar(v):
        return read_loss(int(np.clip(np.rint(v[0]),25,40)))
    opt=minimize(scalar,[float(current)],method='Nelder-Mead',options={'maxiter':30})
    return int(np.clip(np.rint(opt.x[0]),25,40))
