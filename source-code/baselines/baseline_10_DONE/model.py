"""Bliek et al. JLT, OBFN column of Table II. Quantized current actuator in [0,1]."""
from collections import deque
import numpy as np
from scipy.linalg import solve

def select(current,read_loss,rng):
    axis=np.arange(16)/15.
    features=np.cos(axis[:,None]*rng.normal(0,1.,3000)+rng.uniform(0,2*np.pi,3000))
    gram=features@features.T
    # Dual ridge regression on repeated rows equals the original 3000-feature ridge problem.
    window=deque()
    count=np.zeros(16,int);total=np.zeros(16)
    a=int(current)-25
    for _ in range(1000):
        y=read_loss(a+25)
        window.append((a,y));count[a]+=1;total[a]+=y
        if len(window)>60:
            i,old=window.popleft();count[i]-=1;total[i]-=old
        active=np.flatnonzero(count)
        system=gram[np.ix_(active,active)]+np.diag(.1/count[active])
        coef=solve(system,total[active]/count[active],assume_a='pos',check_finite=False)
        # All legal 1D commands can be enumerated exactly.
        best=int((gram[:,active]@coef).argmin())
        next_x=np.clip(axis[best]+rng.normal(0,.05),0,1)
        a=int(np.rint(15*next_x))
    return 25+best
