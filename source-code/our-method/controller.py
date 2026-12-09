"""Run BOLT and its factorial ablations with the frozen regime parameters."""
import json
import numpy as np
from deployed_joint import BiasController
from joint_models import ROOT, arrays, public_features
from kernels import allocate, anchor_curve, forest_curve, pred

class Controller:
    def __init__(self):
        spec = json.loads((ROOT / "joint_freeze.json").read_text())["settings"]["bandwidth_and_duration"]
        self.online = BiasController(spec, ROOT / "extra16.joblib")
        self.direct = arrays(ROOT, "extra.npz", "offsets children split threshold intercept coefficient mu sigma")
        self.zero = np.zeros_like(self.online.bolt.coef)

    def select(self, row, left, remaining, physical=True, corrected=True):
        if physical and corrected:
            return self.online.select(row, remaining, left)
        model = self.online.bolt
        key = str(2 * (1 + int(row[7])) + int(row[8] > 120))
        if physical:
            curve = .5 * pred(row, model.grid, model.floor, *model.model)
            curve += .5 * anchor_curve(row, model.grid, model.floor/model.amplifier, *model.anchor)
            if self.online.specs[key]["curve"] == "blend":
                curve = .75 * curve + .25 * self.online.forest.predict(public_features(row[None, :]))[0]
        else:
            curve = forest_curve(row, *self.direct)
        table, coef = self.online.budget[key] if corrected else (model.table, self.zero)
        return allocate(row, curve, left, remaining, table, coef, False)
