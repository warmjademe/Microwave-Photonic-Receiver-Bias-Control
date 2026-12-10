"""Online current selection using a frozen response curve and block-budget rule."""
import numpy as np
import joblib
from joint_models import ROOT, Candidate, allocate, pred, anchor_curve, public_features

class BiasController:
    def __init__(self,specs,forest_path):
        self.specs=specs
        self.bolt=Candidate(ROOT,'anchor')
        self.forest=joblib.load(forest_path) if any(p['curve']=='blend' for p in specs.values()) else None
        if self.forest is not None: self.forest.n_jobs=1
        self.budget={key:(self.bolt.table*v['continuation'], self.bolt.coef*v['correction'])
                     for key,v in specs.items()}
        self.duration_only=len(specs)==2

    def select(self,row,remaining,following):
        width,h=int(row[7]),row[8]
        key=str(int(h>120) if self.duration_only else 2*(width+1)+int(h>120))
        m=self.bolt
        q=.5*pred(row,m.grid,m.floor,*m.model)+.5*anchor_curve(row,m.grid,m.floor/m.amplifier,*m.anchor)
        kind=self.specs[key]['curve']
        if kind=='blend':
            q=.75*q+.25*self.forest.predict(public_features(row[None,:]))[0]
        elif kind!='bolt':
            raise ValueError(kind)
        table,coef=self.budget[key]
        return allocate(row,q,following,remaining,table,coef,False)
