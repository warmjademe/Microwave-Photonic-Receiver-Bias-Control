"""Load the portable numerical models used by the frozen online selector."""
import os
from pathlib import Path
import numpy as np
from kernels import allocate, anchor_curve, pred
from protocol import ROOT as PROJECT

ROOT = Path(os.environ.get("BOLT_MODELS", PROJECT / "models"))

def arrays(folder, name, keys):
    with np.load(folder / name, allow_pickle=False) as data:
        return tuple(data[k] for k in keys.split())

class Candidate:
    def __init__(self, folder, mode):
        if mode != "anchor":
            raise ValueError(mode)
        self.grid, self.floor = arrays(folder, "boost_physics.npz", "grid floor")
        self.table, = arrays(folder, "table.npz", "table")
        self.coef, = arrays(folder, "poly_price.npz", "coef")
        self.coef = self.coef.astype(np.float64)
        model = arrays(folder, "boost_weights.npz", "roots children split threshold values base mode")
        self.model = (*model[:5], float(model[5]), int(model[6]))
        with np.load(folder / "response_trees.npz", allow_pickle=False) as data:
            trees = [tuple(data[f"tree_{i}_{j}"] for j in range(5)) + (float(data[f"tree_{i}_5"]),)
                     for i in range(3)]
            self.anchor = (*trees, bool(data["use_anchor"]))
            assert float(data["mix"]) == 0.5
        self.amplifier = 10 ** 0.2

def public_features(x):
    f, temperature, slope, current, rss, combined, scatter, width, hold = x.T
    power = 10 * np.log10(1000 * combined)
    return np.column_stack([
        x[:, :5], power, np.log(scatter), width, hold, -np.expm1(-hold / 120),
        power-rss, 20*np.log10(f), (temperature-25)/np.maximum(0.5,width/50),
        power-rss-20*np.log10(current-12), -np.log(scatter), np.log(hold),
    ])
