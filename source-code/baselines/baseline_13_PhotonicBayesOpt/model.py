"""Gao, Zhang & Boning (JLT 2022), SimpleBO interface adaptation for laser bias."""
import contextlib
import os
import numpy as np
from .upstream.SimpleBO.simplebo import bayes_opt

NAME='baseline_13_PhotonicBayesOpt'
def select(measure_watts):
    """Return the best measured command and the full ordered interrogation record."""
    calls=[]
    def objective(x):
        command=int(np.clip(np.rint(x[0]),25,40))
        watts=float(measure_watts(command))
        if not np.isfinite(watts) or watts<=0:
            raise ValueError('Power meter must return positive finite watts')
        calls.append((float(x[0]),command,watts))
        return -watts
    # The upstream demonstration seeds legacy NumPy's global random generator.
    # Keep this stream separate from the physical receiver's Generator.
    previous=np.random.get_state()
    try:
        np.random.seed(0)
        with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):
            x,loss=bayes_opt(objective,1,100,40,np.array([[25.,40.]]),['LCB1',.3],store=False,verbose=False)
    finally:
        np.random.set_state(previous)
    chosen=int(np.clip(np.rint(x[0]),25,40))
    assert len(calls)==100
    best=max(calls,key=lambda row:row[2])
    assert best[1]==chosen and -loss==best[2]
    return chosen,np.array(calls)
