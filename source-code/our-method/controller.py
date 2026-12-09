"""Frozen two-component controller. Inputs are available before issuing the command."""
from pathlib import Path
import numpy as np
from kernels import allocate, anchor_curve, forest_curve, pick, pred
from protocol import ROOT

def arrays(folder, name, keys):
    with np.load(folder/name, allow_pickle=False) as data:
        return tuple(data[k] for k in keys.split())

class Controller:
    def __init__(self, folder=ROOT/"models"):
        folder=Path(folder)
        self.grid,self.floor=arrays(folder,"boost_physics.npz","grid floor")
        self.budget=arrays(folder,"table.npz","table w1 b1 w2 b2")
        self.response=arrays(folder,"boost_weights.npz","roots children split threshold values base mode")
        self.response=(*self.response[:5], float(self.response[5]),int(self.response[6]))
        with np.load(folder/"response_trees.npz") as z:
            trees=[tuple(z[f"tree_{i}_{j}"] for j in range(5))+(float(z[f"tree_{i}_5"]),) for i in range(3)]
            self.anchor=(*trees,bool(z["use_anchor"]))
            self.weight=float(z["mix"])
        self.coef=arrays(folder,"poly_price.npz","coef")[0].astype(float)
        self.zero=np.zeros_like(self.coef)
        self.direct_coef=arrays(folder,"ablation_linear.npz","coef")[0].astype(float)
        self.direct=arrays(folder,"extra.npz","offsets children split threshold intercept coefficient mu sigma")

    def select(self,row,left,remaining,physical=True,corrected=True):
        if physical:
            a=pred(row,self.grid,self.floor,*self.response)
            b=anchor_curve(row,self.grid,self.floor/(10**.2),*self.anchor)
            curve=self.weight*b+(1-self.weight)*a
            coef=self.coef if corrected else self.zero
        else:
            curve=forest_curve(row,*self.direct)
            if not corrected:
                return pick(row,curve,left,remaining,*self.budget)
            coef=self.direct_coef
        return allocate(row,curve,left,remaining,self.budget[0],coef,False)
