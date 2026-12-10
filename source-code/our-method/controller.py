"""Run BOLT and its factorial ablations with the frozen regime parameters."""
import json
import numpy as np
import joblib
from deployed_joint import BiasController
from joint_models import ROOT, arrays, public_features
from protocol import ROOT as PROJECT
from kernels import allocate, anchor_curve, forest_curve, pred

class Controller:
    def __init__(self, historical=False, freeze_path=None, gain_path=None):
        if historical:
            spec = json.loads((ROOT / "historical/joint_freeze.json").read_text())["settings"]["bandwidth_and_duration"]
            self.group="bandwidth_by_duration"
            self.fallback=None
        else:
            from pathlib import Path
            path=Path(freeze_path) if freeze_path else PROJECT/"results/validation_protocol/frozen.json"
            freeze=json.loads(path.read_text())
            self.group,self.fallback,spec=freeze["group"],freeze["fallback"],freeze["settings"]
        self.online = BiasController(spec, ROOT / "extra16.joblib")
        possible=list(spec.values())+([self.fallback] if self.fallback else [])
        kinds={item["curve"] for item in possible}
        if "blend" in kinds and self.online.forest is None:
            self.online.forest=joblib.load(ROOT/"extra16.joblib")
            self.online.forest.n_jobs=1
        if "gain" in kinds:
            self.gain=joblib.load(gain_path or path.with_name("gain.joblib"))
            self.basis=np.polynomial.legendre.legvander(np.linspace(-1.,1.,16),6)[:,1:]
        self.direct = arrays(ROOT, "extra.npz", "offsets children split threshold intercept coefficient mu sigma")
        self.zero = np.zeros_like(self.online.bolt.coef)

    def select(self, row, left, remaining, physical=True, corrected=True):
        model = self.online.bolt
        width,duration=int(row[7]),int(row[8]>120)
        key=str({"global":0,"bandwidth":width,"duration":duration,
                 "narrow_by_duration":2*int(width==50)+duration,
                 "bandwidth_by_duration":2*(width+1)+duration}[self.group])
        spec=self.online.specs.get(key,self.fallback)
        if spec is None:
            raise ValueError(f"Missing frozen rule for {key}")
        if physical and corrected and self.group in {"bandwidth_by_duration","duration"} and key in self.online.budget and spec["curve"] in {"blend","bolt"}:
            return self.online.select(row,remaining,left)
        if physical:
            if spec["curve"]=="gain":
                features=public_features(row[None,:])
                curve=np.array([m.predict(features)[0] for m in self.gain])@self.basis.T
                curve-=curve[11]
            else:
                curve = .5 * pred(row, model.grid, model.floor, *model.model)
                curve += .5 * anchor_curve(row, model.grid, model.floor/model.amplifier, *model.anchor)
                if spec["curve"] == "blend":
                    curve = .75 * curve + .25 * self.online.forest.predict(public_features(row[None, :]))[0]
        else:
            curve = forest_curve(row, *self.direct)
        if corrected and key in self.online.budget:
            table,coef=self.online.budget[key]
        elif corrected:
            table,coef=model.table*spec["continuation"],model.coef*spec["correction"]
        else:
            table,coef=model.table,self.zero
        return allocate(row, curve, left, remaining, table, coef, False)
